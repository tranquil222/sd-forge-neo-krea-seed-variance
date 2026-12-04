# Upstream and port notes

Unofficial Forge Neo adaptation of [HARUKI / KreaSeedVarianceEnhancer](https://github.com/harukimix/KreaSeedVarianceEnhancer).

- Pinned commit: `1515d23a5b399a44ccd97482e1105a43937268ae`.
- Upstream code version: `k2-1.2.0 (base: SVE 2.2)`.
- Original SeedVarianceEnhancer: [ChangeTheConstants](https://github.com/ChangeTheConstants/SeedVarianceEnhancer), v2.2.
- License: MIT No Attribution (MIT-0). See LICENSE for the upstream notice and terms. The Forge adaptation uses the same terms.

Preserved: measured fp32 embedding standard deviation; auto/manual strength;
power-matched uniform/Gaussian noise; independent selection seed; value/token
selection; protected prefix/suffix; null-token protection; deterministic noise;
legacy manual-strength seed-reset encoding; positive conditioning only.

Forge adaptations:

- Flatten `[tokens, 12, 2560]` into `[1, tokens, 30720]` while generating noise,
  then restore the twelve-layer layout. Encoder layers are not prompt tokens.
- Local device generators instead of saving/resetting global Torch RNG state.
- Per-image seeds and per-branch prompt schedules; never discard branches.
- Noise is computed once per distinct scheduled embedding and seed, then reused.
  Clean cached embeddings are never edited. Forge-added batch padding gets zero noise.
- Use the model predictor's `percent_to_sigma()` to match upstream diffusion-progress
  timing. This is NOT a fixed percentage of outer steps or model evaluations.
  At the exact boundary this port selects one branch (clean for Beginning, noisy
  for Ending); upstream's overlapping conditioning ranges may average both there.
- Per-image PNG settings and actual seeds, a manual diagnostics viewer, and console
  diagnostics. Random-mode PNGs restore Fixed mode for replay.
- Empty/all-padding statistics are finite instead of NaN. Non-finite/unsupported
  conditioning is skipped with an explicit message and PNG status.
- First release supports Krea 2 txt2img main passes only, not Hires/refiners/img2img.
  No monkey patches, install-time dependencies, downloads, or model-weight changes.

This does not promise pixel-identical ComfyUI output: text encoding, samplers,
padding, devices/dtypes, and exact-boundary behavior can differ. Upstream was tuned
for Krea 2 Turbo, not specifically RAW + a partial-strength Turbo LoRA.

## Optional refinements (introduced in 0.2.0-dev.2)

Independently implemented smooth noise-amplitude fading and affected-value moment
normalization, inspired by [CADS](https://arxiv.org/abs/2310.17347), section 3.1.
No CADS extension source was copied. This is not an exact CADS implementation:
the original seeded noise stays fixed, clean conditioning is not attenuated,
fading uses smoothstep with a configurable nonzero floor, and moment matching
is per affected token/layer rather than a global conditioning vector. Protection
and unselected entries are preserved. Original defaults and calculations are
unchanged when these options are off. New PNG fields are additive.

## Optional encoder layer balance (introduced in 0.2.0-dev.3)

Independently implemented three-group weighting of Krea's twelve tapped Qwen3-VL
outputs, with per-token RMS preservation across all layers/features. Grouping
matches Forge's taps: 2/5/8/11, 14/17/20/23, 26/29/32/35. The approach was informed by
[Krea2 Conditioning](https://github.com/huwhitememes/comfyui-krea2-conditioning)
and [Rebalance Pack](https://github.com/nova452/Rebalance-Pack). Their code was not
copied, and behavior is not claimed to match their nodes exactly.

Applied to clean conditioning before this extension's noise/stabilization, for the
whole main pass, independently of noise timing. Original cached conditioning,
negative conditioning, protected/null tokens, and padding are preserved. Off or
equal positive gains retain the original path exactly. No model, encoder, or LoRA
weights are edited. PNG fields are additive; old images restore neutral/off.

## Independent layer panel (introduced in 0.2.0-dev.4)

The separate Krea Encoder Layer Balance panel shares the same tensor path. It can
operate without variance noise and has independent prompt protection. When enabled,
its gains replace the embedded panel's gains; they are never applied twice.

## User-facing names (0.2.0-dev.5)

Standard variation is the UI name for the former Original behavior mode. The
underlying recipe and generation math are unchanged. Legacy recipe names remain
available internally for integrations; PNG replay uses saved control values.

## Start–stop noise range (0.2.0-dev.6)

The user-facing timing controls are a dual-handle range with read-only Start/Stop
percentages. A single `noise_range` string (`start:stop`) is appended after the prior
28 generation inputs. The old timing controls remain hidden in their original
positions, preserving their labels, IDs, defaults, and API argument order.
An empty range delegates to the saved Beginning/Ending/All values. Old queued jobs
receive that empty value through the separate Neo Queue schema adapter.

Each boundary uses the same model `percent_to_sigma()` mapping as the upstream
timing. Start is inclusive and Stop is exclusive; 0 and 100 leave the respective
schedule endpoints unconstrained. Thus 0:25 matches Beginning/25, 25:100 matches
Ending/25, and 0:100 matches All exactly, including sampler substeps. Noise
generation/RNG, fading, stabilization, and layer-balance math are unchanged.

The range is stored in `Krea SVE noise range` PNG metadata. Restoring a PNG without
that field clears any current custom range and uses its saved legacy timing.
The UI uses two native HTML range inputs and a single Gradio Textbox bridge; it
does not install a Gradio component package or add runtime dependencies.
