"""Krea SVE tensor port. Adapted from HARUKI's MIT-0 node; see UPSTREAM.md."""
from dataclasses import dataclass
import math

import torch

VERSION = "0.2.0-dev.7"
TITLE = "Krea Seed Variance Enhancer"
PREFIX = "Krea SVE"
WINDOWS = ("Beginning", "Ending", "All")
SEED_MODES = ("Follow image seed", "Fixed", "Random per image")
KEYS = ("enabled", "randomize_percent", "auto_strength_factor", "strength", "window",
        "switch_percent", "seed_mode", "seed", "protect_from", "protect_percent",
        "log", "distribution", "granularity",
        "fade_enabled", "fade_start", "fade_end", "fade_remaining", "stabilization",
        "layer_enabled", "layer_shallow", "layer_middle", "layer_deep")
REFINEMENT_KEYS = KEYS[13:18]
LAYER_KEYS = KEYS[18:]
LAYER_PRESETS = {"Neutral": (1.0, 1.0, 1.0), "Shallow emphasis": (1.25, 1.0, 1.0),
                 "Middle emphasis": (1.0, 1.25, 1.0), "Deep emphasis": (1.0, 1.0, 1.25)}
DEFAULTS = dict(zip(KEYS, (False, 50.0, 1.0, 20.0, "Beginning", 25.0,
                          "Follow image seed", "0", "beginning", 0.0, True, "uniform", "values",
                          False, 40.0, 90.0, 25.0, 0.0, False, 1.0, 1.0, 1.0)))
LABELS = dict(zip(KEYS, (PREFIX, PREFIX+" percent", PREFIX+" auto strength", PREFIX+" manual strength",
                        PREFIX+" window", PREFIX+" switch percent", PREFIX+" seed mode", PREFIX+" seed",
                        PREFIX+" protect from", PREFIX+" protect percent", PREFIX+" log",
                        PREFIX+" distribution", PREFIX+" granularity",
                        PREFIX+" fade enabled", PREFIX+" fade start", PREFIX+" fade end",
                        PREFIX+" fade remaining", PREFIX+" stabilization",
                        PREFIX+" layer balance", PREFIX+" layer shallow", PREFIX+" layer middle", PREFIX+" layer deep")))


def as_bool(value):
    return value is True or str(value).strip().lower() in ("true", "1")


def validate_options(values):
    out = dict(DEFAULTS, **values)
    for key in ("enabled", "log", "fade_enabled", "layer_enabled"):
        out[key] = as_bool(out[key])
    for key, low, high in (("randomize_percent", 1, 100), ("auto_strength_factor", 0, 100),
                           ("strength", -4294967295, 4294967295), ("switch_percent", 1, 99),
                           ("protect_percent", 0, 99), ("fade_start", 0, 100), ("fade_end", 0, 100),
                           ("fade_remaining", 0, 100), ("stabilization", 0, 100),
                           ("layer_shallow", 0, 2), ("layer_middle", 0, 2), ("layer_deep", 0, 2)):
        number = float(out[key])
        if not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
        out[key] = number
    if out["fade_enabled"] and out["fade_start"] >= out["fade_end"]:
        raise ValueError("Fade end must be later than Fade start")
    if out["layer_enabled"] and not any(out[k] for k in LAYER_KEYS[1:]):
        raise ValueError("At least one encoder layer group must be above 0")
    for key, choices in (("window", WINDOWS), ("seed_mode", SEED_MODES),
                         ("protect_from", ("beginning", "end")),
                         ("distribution", ("uniform", "gaussian")), ("granularity", ("values", "tokens"))):
        if out[key] not in choices:
            raise ValueError(f"Invalid {key}: {out[key]}")
    seed = str(out["seed"]).strip()
    if not seed.isascii() or not seed.isdecimal() or not 0 <= int(seed) < (1 << 64):
        raise ValueError("Variation seed must be a whole number from 0 to 18446744073709551615")
    out["seed"] = str(int(seed))  # Text preserves all 64 bits through the browser/PNG.
    return out


def restore_field(key, params):
    value = params.get(LABELS[key], DEFAULTS[key])
    if key in ("enabled", "log", "fade_enabled", "layer_enabled"):
        return as_bool(value)
    if key == "seed_mode" and value == "Random per image":
        return "Fixed"  # PNG replay uses the recorded seed, not a fresh random seed.
    if key == "seed":
        return str(value)
    return value


# Shared function identities also work with Forge's combined paste-field lists.
RESTORERS = {key: (lambda params, key=key: restore_field(key, params)) for key in KEYS}


def layer_balance_active(options):
    gains = [options[key] for key in LAYER_KEYS[1:]]
    # Equal positive gains cancel under RMS normalization. Avoid rounding even
    # when enabled: neutral must use the original conditioning/noise path.
    return options["layer_enabled"] and len(set(gains)) > 1


@torch.inference_mode()
def balance_encoder_layers(embedding, options, keep_rows=()):
    """Rebalance Krea's 12 tapped outputs without editing encoder/model weights.

    Groups correspond to Qwen3-VL layers 2/5/8/11, 14/17/20/23, 26/29/32/35.
    Preserve each token's overall RMS across layers/features, not each layer's
    RMS (which would cancel the effect). Null/protected tokens stay untouched.
    This is a clean-conditioning adjustment, independent of noise timing.
    """
    if not layer_balance_active(options):
        return embedding
    if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 3
            or embedding.shape[1] != 12 or not embedding.is_floating_point()
            or not embedding.numel() or not torch.isfinite(embedding).all()):
        raise ValueError("Expected finite [tokens, 12, features] encoder conditioning")
    gains = torch.tensor([options[k] for k in LAYER_KEYS[1:]], device=embedding.device,
                         dtype=torch.float32).repeat_interleave(4).view(1, 12, 1)
    x = embedding.float()
    weighted = x * gains
    original_power = x.square().sum(dim=(1, 2), keepdim=True)
    weighted_power = weighted.square().sum(dim=(1, 2), keepdim=True)
    balanced = weighted * (original_power / weighted_power.clamp_min(1e-30)).sqrt()
    allowed = (embedding.abs() >= 1e-6).any(dim=(1, 2))
    indices = torch.nonzero(allowed).flatten()
    real_tokens = int(indices[-1]) + 1 if indices.numel() else 0
    protected = int(real_tokens * options["protect_percent"] / 100)
    if protected:
        if options["protect_from"] == "beginning":
            allowed[:protected] = False
        else:
            allowed[real_tokens-protected:] = False
    if keep_rows:
        allowed[list(keep_rows)] = False
    allowed = allowed.view(-1, 1, 1) & (weighted_power > 1e-30)
    result = torch.where(allowed, balanced, x).to(embedding.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("Encoder layer balance overflow: use gains closer to 1")
    return result


@dataclass(frozen=True)
class Diagnostics:
    seed: int
    tokens: int
    total_tokens: int
    std: float
    strength: float
    selected_percent: float
    l2_percent: float

    def text(self):
        return (f"seed {self.seed} | tokens {self.tokens}/{self.total_tokens} | "
                f"embedding std {self.std:.5g} | effective strength {self.strength:.5g} | "
                f"selected {self.selected_percent:.1f}% | L2 noise {self.l2_percent:.2f}%")


@torch.inference_mode()
def conditioning_noise(embedding, options, seed, keep_rows=()):
    """Return additive noise, not an in-place edit. Input is [B, tokens, features].

    Math/RNG match the pinned upstream node. A device-local generator avoids
    even temporarily touching the sampler's global CPU/CUDA random streams.
    """
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 3 or not embedding.is_floating_point():
        raise ValueError("Expected floating [batch, tokens, features] conditioning")
    if not embedding.numel() or not torch.isfinite(embedding).all():
        raise ValueError("Empty or non-finite conditioning")
    emb = embedding.contiguous()
    seed = int(seed) % (1 << 64)
    nonnull = (emb.abs() >= 1e-6).any(dim=-1).any(dim=0)
    indices = torch.nonzero(nonnull).flatten()
    real_tokens = int(indices[-1]) + 1 if indices.numel() else 0
    real = emb[:, :real_tokens].float()
    measured_std = real.std().item() if real.numel() > 1 else 0.0
    scale = measured_std * options["auto_strength_factor"] if options["auto_strength_factor"] > 0 else options["strength"]
    reset_mask_seed = True
    # Retain upstream's legacy manual-strength encoding.
    if options["auto_strength_factor"] <= 0 and int(scale / 1000000000) == 1:
        scale -= 1000000000
        reset_mask_seed = False
    generator = torch.Generator(device=emb.device).manual_seed(seed)
    if options["distribution"] == "gaussian":
        noise = torch.randn(emb.shape, device=emb.device, dtype=emb.dtype, generator=generator) * (scale / math.sqrt(3))
    else:
        noise = torch.rand(emb.shape, device=emb.device, dtype=emb.dtype, generator=generator) * 2 * scale - scale
    if reset_mask_seed:
        generator.manual_seed((seed + 1) % (1 << 64))
    shape = (*emb.shape[:2], 1) if options["granularity"] == "tokens" else emb.shape
    probabilities = torch.ones(shape, device=emb.device, dtype=emb.dtype) * (options["randomize_percent"] / 100)
    selected = torch.bernoulli(probabilities, generator=generator).bool().expand_as(emb)
    allowed = nonnull.clone()
    protected = int(real_tokens * options["protect_percent"] / 100)
    if protected:
        if options["protect_from"] == "beginning":
            allowed[:protected] = False
        else:
            allowed[real_tokens-protected:] = False
    if keep_rows:
        allowed[list(keep_rows)] = False
    selected = selected & allowed.view(1, -1, 1)
    noise = noise * selected
    if not torch.isfinite(noise).all():
        raise ValueError("Noise overflow: reduce strength")
    base_norm = real.norm().item()
    l2 = noise[:, :real_tokens].float().norm().item() / base_norm * 100 if base_norm else 0.0
    fraction = selected[:, :real_tokens].float().mean().item() * 100 if real_tokens else 0.0
    return noise, Diagnostics(seed, real_tokens, emb.shape[1], measured_std, scale, fraction, l2)


def window_active(window, sigma, switch_sigma):
    """Comfy-style diffusion progress, independent of model-evaluation counts.

    Use only one branch at the exact boundary (the clean branch for Beginning).
    Comfy's two overlapping conditioning entries can average at that boundary.
    """
    if window == "All":
        return True
    return float(sigma) > switch_sigma if window == "Beginning" else float(sigma) <= switch_sigma


def fading_weight(options, sigma, percent_to_sigma):
    """Smoothly reduce amplitude in model denoising progress, not call counts.

    Invert the model's monotonic percent_to_sigma mapping so shifted schedules
    have the same progress semantics as the existing Beginning/Ending window.
    No RNG, tensor operations or sampler state is involved.
    """
    if not options.get("fade_enabled", False) or options["fade_remaining"] == 100:
        return 1.0
    start, end = options["fade_start"] / 100, options["fade_end"] / 100
    if not start < end:
        raise ValueError("Fade end must be later than Fade start")
    floor = options["fade_remaining"] / 100
    high_sigma, low_sigma = float(percent_to_sigma(start)), float(percent_to_sigma(end))
    if not all(math.isfinite(x) for x in (sigma, high_sigma, low_sigma)) or high_sigma <= low_sigma:
        raise ValueError("Unsupported sigma mapping for fading")
    if sigma >= high_sigma:
        return 1.0
    if sigma <= low_sigma:
        return floor
    lo, hi = start, end
    for _ in range(24):
        mid = (lo + hi) / 2
        if float(percent_to_sigma(mid)) > sigma:
            lo = mid
        else:
            hi = mid
    t = ((lo + hi) / 2 - start) / (end - start)
    smooth = t * t * (3 - 2 * t)
    return 1.0 - (1.0 - floor) * smooth


class ConditioningStabilizer:
    """Optional CADS-inspired moment matching, restricted to affected entries.

    Each token/layer is normalized independently, keeping distinct Krea encoder
    layers, padding, protected tokens and unselected values separate. Statistics
    are cached in fp32. At each fade amplitude the resulting mean/variance are
    evaluated analytically, avoiding repeated full reductions while sampling.
    Only this extension's delta is returned; other callbacks' edits survive.
    """
    @torch.inference_mode()
    def __init__(self, clean, noise):
        if clean.shape != noise.shape or clean.ndim != 3:
            raise ValueError("Expected matching [tokens, layers, features] tensors")
        self.clean, self.noise = clean, noise
        self.mask = noise.ne(0)  # Preserve every entry the original noise left untouched.
        self.count = self.mask.sum(-1, keepdim=True)
        count = self.count.clamp_min(1)
        x, n = clean.float(), noise.float()
        self.mean_x = (x * self.mask).sum(-1, keepdim=True) / count
        self.mean_n = n.sum(-1, keepdim=True) / count
        xc, nc = (x - self.mean_x) * self.mask, (n - self.mean_n) * self.mask
        self.var_x = xc.square().sum(-1, keepdim=True) / count
        self.var_n = nc.square().sum(-1, keepdim=True) / count
        self.cov = (xc * nc).sum(-1, keepdim=True) / count

    @torch.inference_mode()
    def delta(self, weight, percent):
        if weight == 0:
            return torch.zeros_like(self.noise)
        if percent == 0:
            return self.noise if weight == 1 else self.noise * weight
        x, raw = self.clean.float(), self.noise.float() * weight
        variance = (self.var_x + 2 * weight * self.cov + weight**2 * self.var_n).clamp_min(0)
        ratio = (self.var_x / variance.clamp_min(1e-12)).sqrt()
        normalized = (x + raw - self.mean_x - weight * self.mean_n) * ratio + self.mean_x
        # With a collapsed distribution, clean is the finite, deterministic fallback.
        normalized = torch.where((self.count >= 2) & (variance > 1e-12), normalized, x)
        corrected = raw + (percent / 100) * (normalized - x - raw)
        result = torch.where(self.mask, corrected, 0).to(self.noise.dtype)
        if not torch.isfinite(result).all():
            raise ValueError("Stabilized noise overflow: reduce strength")
        return result


def selected_entry(schedule, step):
    # Match Forge prompt_parser's schedule selection, including its fallback.
    return next((entry for entry in schedule if step <= entry.end_at_step), schedule[0])


def stack_noise(rows, target, dtype=None):
    """Do not perturb synthetic padding Forge adds to unequal-length prompts."""
    if target.ndim != 4 or len(rows) != target.shape[0]:
        raise ValueError("Krea conditioning layout changed; expected [batch, tokens, layers, features]")
    result = torch.zeros_like(target, dtype=dtype or target.dtype)
    for i, row in enumerate(rows):
        if row.ndim != 3 or row.shape[1:] != target.shape[2:] or row.shape[0] > target.shape[1]:
            raise ValueError("Krea conditioning shape changed during sampling")
        result[i, :row.shape[0]] = row.to(device=target.device, dtype=result.dtype)
    return result
