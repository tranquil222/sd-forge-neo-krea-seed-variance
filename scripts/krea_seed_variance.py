"""Standalone Forge Neo adapter; no model/LoRA or Forge source patching."""
from pathlib import Path
from types import SimpleNamespace
from html import escape
import secrets
import sys
import threading

import gradio as gr
import torch
from modules import scripts, script_callbacks
from modules.infotext_utils import PasteField

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from krea_sve_core import (VERSION, TITLE, PREFIX, KEYS, DEFAULTS, LABELS, RESTORERS, REFINEMENT_KEYS,
                           LAYER_KEYS, LAYER_PRESETS, layer_balance_active, balance_encoder_layers,
                           WINDOWS, SEED_MODES, as_bool, validate_options, conditioning_noise,
                           window_active, selected_entry, stack_noise, fading_weight, ConditioningStabilizer)
from krea_sve_presets import (CUSTOM, MODE_CHOICES, INTENSITY_CHOICES, PRESET_KEYS, MODE_KEYS, INTENSITY_KEYS,
                              MODE_DESCRIPTIONS,
                              mode_values, intensity_values, matching_mode, matching_intensity,
                              matching_preset, settings_description)
import krea_layer_panel as standalone
import krea_sve_keep as keep
from krea_sve_timing import (RANGE_KEY, RANGE_LABEL, RANGE_DEFAULT, RANGE_HTML, normalize_range,
                             active_noise_range, noise_window_active, restore_range, range_state)

ATTR = "_krea_sve_state"


def is_krea(model):
    return type(model).__name__ == "Krea2" and type(model).__module__ == "backend.diffusion_engine.krea"


RESET_KEYS = tuple(key for key in KEYS if key not in ("enabled", "seed_mode", "seed", "log"))
_LOCK = threading.Lock()
_LAST = "No Krea SVE generation in this session. Enable the panel, then generate."


def diagnostics_text():
    with _LOCK:
        return _LAST


def apply_mode(name):
    values = mode_values(name)
    return [values[key] if values is not None else gr.skip() for key in MODE_KEYS]


def apply_intensity(name):
    values = intensity_values(name)
    return [values[key] if values is not None else gr.skip() for key in INTENSITY_KEYS]


def apply_mode_with_range(name):
    # Mode selection resets timing; intensity selection never touches the range.
    return apply_mode(name) + [RANGE_DEFAULT if mode_values(name) is not None else gr.skip()]


def reset_effect_settings():
    return [DEFAULTS[key] for key in RESET_KEYS] + [RANGE_DEFAULT]


def identify_presets(*values):
    options = dict(zip(PRESET_KEYS, values))
    if len(values) > len(PRESET_KEYS):
        options[RANGE_KEY] = values[len(PRESET_KEYS)]
    return matching_mode(options), matching_intensity(options), settings_status(options)


def stable_summary(text, reserve):
    """Reserve responsive text space without Gradio Markdown's pending height.

    Only our simple bold/newline formatting is supported; all text is escaped.
    The invisible sizing text wraps with the panel width and is hidden from
    assistive technology. The live text cannot resize controls while dragging.
    """
    def formatted(value):
        parts = escape(value).split("**")
        return "".join(f"<strong>{part}</strong>" if i % 2 else part
                       for i, part in enumerate(parts)).replace("\n", "<br>")
    return ('<div style="position:relative;line-height:1.5">'
            '<div aria-hidden="true" style="visibility:hidden;pointer-events:none">'
            + formatted(reserve) + '</div>'
            '<div role="status" style="position:absolute;inset:0;overflow:auto">'
            + formatted(text) + '</div></div>')


def settings_status(options):
    reserve = (max(MODE_DESCRIPTIONS.values(), key=len)
               + " Higher intensity can reduce prompt adherence.  \n"
               "**100× auto strength · 100% tokens · 0–100% progress**")
    return stable_summary(settings_description(options), reserve)


def refinement_description(enabled, start, end, remaining, stabilization, window, switch=25, noise_range=""):
    if as_bool(enabled):
        fade = (f"Smooth fade: {start:g}–{end:g}% progress → {remaining:g}% variation remaining."
                if start < end else "**Fade end must be later than Fade start.**")
        try:
            bounds = active_noise_range(dict(window=window, switch_percent=switch, noise_range=noise_range))
            if bounds != (0, 100):
                fade += " Fading only applies inside Noise active range."
            if start < end and (end <= bounds[0] or start >= bounds[1]):
                fade += " The fade transition is outside that range."
        except (TypeError, ValueError):
            pass  # The main range summary reports validation errors.
    else:
        fade = "Fading off."
    return fade + (f" Conditioning stabilization: {stabilization:g}%." if stabilization else " Stabilization off.")


def refinement_status(*values):
    reserve = refinement_description(True, 99, 100, 100, 100, "Beginning")
    return stable_summary(refinement_description(*values), reserve)


def apply_layer_preset(name):
    return list(LAYER_PRESETS[name]) if name in LAYER_PRESETS else [gr.skip() for _ in range(3)]


def layer_description(enabled, shallow, middle, deep):
    gains = (shallow, middle, deep)
    if not as_bool(enabled):
        return "Layer balance off. Your existing conditioning is unchanged."
    if not any(gains):
        return "**At least one encoder layer group must be above 0.**"
    if shallow == middle == deep:
        return "Neutral balance: equal gains leave conditioning unchanged."
    return (f"Shallow {shallow:g} · Middle {middle:g} · Deep {deep:g}. "
            "Token RMS preserved. Applies throughout the main pass; noise fading does not fade layer balance.")


def identify_layer_preset(enabled, shallow, middle, deep):
    gains = (shallow, middle, deep)
    name = next((name for name, values in LAYER_PRESETS.items() if values == gains), CUSTOM)
    return name, layer_status(enabled, *gains)


def layer_status(enabled, shallow, middle, deep):
    # Do not duplicate the changing slider numbers in a reflowing Markdown
    # paragraph. Keep a small, fixed-height status slot, including validation.
    if not as_bool(enabled):
        text = "Layer balance off."
    elif not any((shallow, middle, deep)):
        text = "At least one group must have a gain above 0."
    elif shallow == middle == deep:
        text = "Neutral balance: no change."
    else:
        text = "Layer balance active."
    return ('<div role="status" style="height:2.8em;line-height:1.4em;'
            'color:var(--body-text-color-subdued);overflow:auto">' + text + '</div>')


def report(text, log=False):
    global _LAST
    with _LOCK:
        _LAST = text
    if log:
        print("[Krea SVE] " + text, flush=True)


def skip(p, state, reason):
    state.active = False
    state.schedules = []
    state.options = None
    effect_status(p, state, "Skipped: " + reason)
    report("Skipped: " + reason, True)
    try:
        gr.Warning((TITLE if state.noise_enabled else standalone.TITLE) + " skipped: " + reason)
    except Exception:
        pass


def effect_status(p, state, message):
    if state.noise_enabled:
        p.extra_generation_params[PREFIX+" status"] = message
    if state.standalone_enabled:
        p.extra_generation_params[standalone.PREFIX+" status"] = message


def image_index(p, index, all_seeds):
    # Forge uses batch-local seeds while saving, and all_seeds for result replay.
    return index + p.iteration * p.batch_size if all_seeds is getattr(p, "seeds", None) else index


def metadata_seed(p, index=0, all_seeds=None, **kwargs):
    state = getattr(p, ATTR)
    return str(state.seeds[image_index(p, index, all_seeds)])


def legacy_sve_enabled(p):
    # This is set by the existing enhancer after XYZ and per-batch overrides.
    return as_bool(p.extra_generation_params.get("SVE Enable", False))


@torch.inference_mode()
def on_cfg(params):
    denoiser = params.denoiser
    p = getattr(denoiser, "p", None)
    state = getattr(p, ATTR, None)
    if state is None or not state.active or getattr(p, "is_hr_pass", False):
        return
    try:
        if getattr(denoiser, "_refiner_pass", False):
            skip(p, state, "Refiner pass is not supported")
            return
        if legacy_sve_enabled(p):
            skip(p, state, "Turn off Forge's separate Seed Variance Enhancer panel; the two do not stack")
            return
        weight = 0
        # All batch members share one timestep in Forge. No counters inferred
        # from sampling_step or denoiser.step: RES samplers evaluate substeps.
        if state.noise_enabled:
            predictor = p.sd_model.forge_objects.unet.model.predictor
            sigma = params.sigma.flatten()[0].item()
            active_window = noise_window_active(state.options, sigma, predictor.percent_to_sigma)
            weight = fading_weight(state.options, sigma, predictor.percent_to_sigma) if active_window else 0
        if weight == 0 and not state.balance_active:
            return
        entries = [selected_entry(schedule, denoiser.step) for schedule in state.schedules]
        if not state.noise_enabled:
            rows = [entry.balance_delta for entry in entries]
        elif state.options["stabilization"]:
            rows = [entry.stabilizer.delta(weight, state.options["stabilization"]) for entry in entries]
        else:
            rows = [entry.cond if weight == 1 else entry.cond * weight for entry in entries]
        if state.balance_active:
            if state.noise_enabled:
                rows = [entry.balance_delta + row.float() for entry, row in zip(entries, rows)]
            delta = stack_noise(rows, params.text_cond, dtype=torch.float32)
            params.text_cond = (params.text_cond.float() + delta).to(params.text_cond.dtype)
        else:
            delta = stack_noise(rows, params.text_cond)
            params.text_cond = params.text_cond + delta
        state.calls += 1
        effect_status(p, state, "Applied (main pass)")
    except Exception as exc:
        skip(p, state, str(exc))


class KreaSeedVariance(scripts.Script):
    sorting_priority = 1130

    def title(self):
        return TITLE

    def show(self, is_img2img):
        return False if is_img2img else scripts.AlwaysVisible

    def ui(self, is_img2img):
        controls = {}
        def args(key, label, info=None):
            return dict(value=DEFAULTS[key], label=label, info=info, elem_id="krea_sve_txt2img_"+key)
        with gr.Accordion(TITLE, open=False, elem_id="krea_sve_txt2img_panel"):
            controls["enabled"] = gr.Checkbox(**args("enabled", "Enable Krea Seed Variance Enhancer"))
            gr.Markdown("Seed-based prompt variation for **Krea 2 RAW and Turbo**. "
                        "Main txt2img pass only; Hires is unchanged.")
            with gr.Row():
                mode = gr.Dropdown(MODE_CHOICES, value=CUSTOM, label="Mode", filterable=False,
                    info="How and when variation is applied. Keeps intensity unchanged.",
                    elem_id="krea_sve_txt2img_mode")
                intensity = gr.Dropdown(INTENSITY_CHOICES, value=CUSTOM, label="Intensity", filterable=False,
                    info="Strength and coverage. Keeps mode unchanged. + adds 50% auto strength.",
                    elem_id="krea_sve_txt2img_intensity")
            mode.do_not_save_to_config = intensity.do_not_save_to_config = True
            description = gr.HTML(settings_status(DEFAULTS), elem_id="krea_sve_txt2img_preset_description")
            with gr.Row():
                reset_effects = gr.Button("Reset effect settings", size="sm", scale=0, min_width=160,
                                         elem_id="krea_sve_txt2img_reset")
                gr.Markdown("Restores Standard + Medium and turns off this panel's optional effects. "
                            "Keeps Enable, seeds and logging.")
            reset_effects.do_not_save_to_config = True
            gr.Markdown("Use `<keep>phrase</keep>` anywhere in the positive prompt to protect it from variation without moving it. "
                        "You can mark more than one phrase.")
            gr.Markdown("Use one enhancer at a time: disable Forge's separate **Seed Variance Enhancer** panel. "
                        "Model and LoRA weights stay unchanged; prompt details and identity can still vary.")
            with gr.Row():
                controls["auto_strength_factor"] = gr.Slider(0, 100, step=0.05, **args("auto_strength_factor", "Auto strength factor",
                    "Higher values add stronger variation. 0 uses Manual strength under Advanced."))
                controls["randomize_percent"] = gr.Slider(1, 100, step=1, **args("randomize_percent", "Randomize (%)",
                    "Percentage of features or tokens selected for noise. Higher values affect more of the prompt conditioning."))
            # Keep legacy generation inputs at their original positions for PNG/API/queue replay.
            with gr.Row(visible=False):
                controls["window"] = gr.Dropdown(WINDOWS, **args("window", "Apply noise during",
                    "Beginning: early only. Ending: late only. All: throughout sampling."))
                controls["switch_percent"] = gr.Slider(1, 99, step=1, **args("switch_percent", "Switch at (% denoising progress)",
                    "Denoising progress, not counted steps. Ignored when Apply noise during is All."))
            gr.HTML(RANGE_HTML, elem_id="krea_sve_txt2img_range_ui")
            # CSS-hidden, not visible=False: the input must exist for the atomic JS bridge.
            controls[RANGE_KEY] = gr.Textbox(value=RANGE_DEFAULT, label="Noise active range", interactive=True,
                elem_id="krea_sve_txt2img_noise_range", elem_classes=["krea-range-bridge"])
            timing_state = gr.HTML(range_state(DEFAULTS["window"], DEFAULTS["switch_percent"], RANGE_DEFAULT),
                elem_id="krea_sve_txt2img_range_state", elem_classes=["krea-range-bridge"])
            timing_inputs = [controls["window"], controls["switch_percent"], controls[RANGE_KEY]]
            gr.on([control.change for control in timing_inputs], range_state, timing_inputs, timing_state,
                  queue=False, show_progress="hidden", trigger_mode="always_last")
            gr.context.Context.root_block.load(range_state, timing_inputs, timing_state,
                                              queue=False, show_progress="hidden")
            with gr.Row():
                controls["seed_mode"] = gr.Dropdown([("Random" if mode == "Random per image" else mode, mode) for mode in SEED_MODES], **args("seed_mode", "Variation seed mode",
                    "Follow image seed uses the image seed. Random varies even with a fixed image seed."))
                controls["seed"] = gr.Textbox(**args("seed", "Fixed variation seed",
                    "Used only in Fixed mode, independently of the image seed. Saved in PNG metadata."))
            with gr.Accordion("Fading & conditioning stabilization", open=False):
                gr.Markdown("Both are off by default. Changing Mode or Intensity keeps these settings.")
                refinement = gr.HTML(refinement_status(*(DEFAULTS[key] for key in REFINEMENT_KEYS), DEFAULTS["window"]),
                                     elem_id="krea_sve_txt2img_refinement_summary")
                controls["fade_enabled"] = gr.Checkbox(**args("fade_enabled", "Enable smooth fading",
                    "Gradually reduces variation within the selected noise window."))
                with gr.Group(visible=False) as fade_group:
                    with gr.Row():
                        controls["fade_start"] = gr.Slider(0, 100, step=1, **args("fade_start", "Fade starts at (% progress)"))
                        controls["fade_end"] = gr.Slider(0, 100, step=1, **args("fade_end", "Fade ends at (% progress)"))
                    controls["fade_remaining"] = gr.Slider(0, 100, step=1, **args("fade_remaining", "Variation remaining after fade (%)",
                        "Percentage of the selected noise amplitude: 0 = clean conditioning; 100 = no reduction."))
                    gr.Markdown("Smooth transition in model sigma-based denoising progress, not counted steps. "
                                "Noise active range still limits when noise is active. Sigma Rescale can affect this timing.")
                controls["stabilization"] = gr.Slider(0, 100, step=5, **args("stabilization", "Conditioning stabilization (%)",
                    "0 = off. Blends toward the original mean and scale within affected token/layer values. "
                    "May reduce variation; not a guaranteed artifact fix. This is not Sigma Rescale."))
                controls["fade_enabled"].change(lambda value: gr.update(visible=as_bool(value)),
                    [controls["fade_enabled"]], fade_group, queue=False, show_progress="hidden")
                refinement_inputs = [controls[key] for key in REFINEMENT_KEYS] + timing_inputs
                gr.on([control.change for control in refinement_inputs], refinement_status, refinement_inputs,
                      refinement, queue=False, show_progress="hidden", trigger_mode="always_last")
                gr.context.Context.root_block.load(refinement_status, refinement_inputs, refinement,
                                                  queue=False, show_progress="hidden")
                gr.context.Context.root_block.load(lambda value: gr.update(visible=as_bool(value)),
                    [controls["fade_enabled"]], fade_group, queue=False, show_progress="hidden")
            with gr.Accordion("Encoder layer balance", open=False):
                gr.Markdown("Optional balance of Krea's encoder outputs. Off by default. "
                            "For use without Seed Variance, open the separate **Krea Encoder Layer Balance** panel. "
                            "That panel's settings take priority when enabled.")
                controls["layer_enabled"] = gr.Checkbox(**args("layer_enabled", "Enable encoder layer balance"))
                layer_summary = gr.HTML(layer_status(False, 1, 1, 1),
                                       elem_id="krea_sve_txt2img_layer_summary")
                with gr.Group(visible=False) as layer_group:
                    layer_preset = gr.Dropdown(list(LAYER_PRESETS) + [CUSTOM], value="Neutral", filterable=False,
                        label="Layer balance preset", info="Changes only the three gains below. Start with a small emphasis.",
                        elem_id="krea_sve_txt2img_layer_preset")
                    layer_preset.do_not_save_to_config = True
                    with gr.Row():
                        controls["layer_shallow"] = gr.Slider(0, 2, step=.05, min_width=220, **args("layer_shallow", "Shallow layers",
                            "Encoder layers 2, 5, 8, 11."))
                        controls["layer_middle"] = gr.Slider(0, 2, step=.05, min_width=220, **args("layer_middle", "Middle layers",
                            "Encoder layers 14, 17, 20, 23."))
                        controls["layer_deep"] = gr.Slider(0, 2, step=.05, min_width=220, **args("layer_deep", "Deep layers",
                            "Encoder layers 26, 29, 32, 35."))
                    gr.Markdown("Equal gains are neutral. Overall token strength is preserved. "
                                "Prompt protection also applies to layer balance. Noise timing and fading do not turn it off. "
                                "Encoder layers are not sampling steps or dedicated face/texture controls.")
                layer_inputs = [controls[key] for key in LAYER_KEYS]
                layer_preset.input(apply_layer_preset, [layer_preset], [controls[key] for key in LAYER_KEYS[1:]],
                                   queue=False, show_progress="hidden")
                for control in layer_inputs:
                    control.change(identify_layer_preset, layer_inputs, [layer_preset, layer_summary],
                                   queue=False, show_progress="hidden")
                controls["layer_enabled"].change(lambda value: gr.update(visible=as_bool(value)),
                    [controls["layer_enabled"]], layer_group, queue=False, show_progress="hidden")
                gr.context.Context.root_block.load(identify_layer_preset, layer_inputs, [layer_preset, layer_summary],
                                                  queue=False, show_progress="hidden")
                gr.context.Context.root_block.load(lambda value: gr.update(visible=as_bool(value)),
                    [controls["layer_enabled"]], layer_group, queue=False, show_progress="hidden")
            with gr.Accordion("Advanced", open=False):
                with gr.Row():
                    controls["distribution"] = gr.Dropdown(["uniform", "gaussian"], **args("distribution", "Noise distribution",
                        "Gaussian and uniform are matched for expected noise power."))
                    controls["granularity"] = gr.Dropdown(["values", "tokens"], **args("granularity", "Noise selection",
                        "Values: individual features. Tokens: whole encoded token vectors, not necessarily whole words."))
                controls["strength"] = gr.Number(**args("strength", "Manual strength",
                    "Default: 20. Used only when Auto strength factor is 0. Set both strengths to 0 for layer balance without noise."))
                with gr.Row():
                    controls["protect_from"] = gr.Dropdown(["beginning", "end"], **args("protect_from", "Protect prompt from"))
                    controls["protect_percent"] = gr.Slider(0, 99, step=1, **args("protect_percent", "Protect prompt (%)",
                        "Protects this proportion of encoded tokens, not particular subjects or LoRAs."))
                controls["log"] = gr.Checkbox(**args("log", "Print diagnostics to console"))
            with gr.Accordion("Diagnostics / credits", open=False):
                diagnostics = gr.Textbox(value=diagnostics_text, label="Last generation diagnostics", lines=5, interactive=False)
                gr.Button("Refresh diagnostics", size="sm").click(diagnostics_text, [], diagnostics, queue=False)
                gr.Markdown("Unofficial Forge Neo adaptation of [HARUKI's KreaSeedVarianceEnhancer]"
                            "(https://github.com/harukimix/KreaSeedVarianceEnhancer), based on "
                            "ChangeTheConstants' SeedVarianceEnhancer. MIT-0. "
                            "Supports Krea 2 RAW and Turbo, including RAW with a Turbo LoRA. "
                            "Positive conditioning only; img2img and refiners are not supported. "
                            "Starting settings come from a Turbo-focused node; adjust intensity for your model. "
                            "PNG Info → Send to txt2img restores these controls. Random-mode PNGs restore a fixed seed for replay.")
        # A separate top-level panel with its own enable switch and saved values.
        # It shares the conditioning callback so layer gains are applied once.
        with gr.Accordion(standalone.TITLE, open=False, elem_id="krea_layer_balance_txt2img_panel"):
            def layer_args(key, label, info=None):
                return dict(value=standalone.DEFAULT_VALUES[key], label=label, info=info,
                            elem_id="krea_layer_balance_txt2img_"+key.removeprefix("standalone_"))
            controls["standalone_enabled"] = gr.Checkbox(**layer_args("standalone_enabled", "Enable encoder layer balance"))
            gr.Markdown("Works with Seed Variance **off**, without adding noise. Krea 2 RAW and Turbo; main txt2img pass only. "
                        "Changes encoder-output balance, not model or LoRA weights. "
                        "When enabled, these layer settings replace the layer balance inside Seed Variance; they do not stack.")
            standalone_summary = gr.HTML(layer_status(False, 1, 1, 1),
                                         elem_id="krea_layer_balance_txt2img_summary")
            with gr.Row():
                standalone_preset = gr.Dropdown(list(LAYER_PRESETS)+[CUSTOM], value="Neutral", filterable=False,
                    label="Layer balance preset", elem_id="krea_layer_balance_txt2img_preset")
                standalone_reset = gr.Button("Reset to neutral", scale=0, min_width=145,
                                              elem_id="krea_layer_balance_txt2img_reset")
            standalone_preset.do_not_save_to_config = standalone_reset.do_not_save_to_config = True
            with gr.Row():
                for key, label, info in (("standalone_shallow", "Shallow layers", "Encoder layers 2, 5, 8, 11."),
                                         ("standalone_middle", "Middle layers", "Encoder layers 14, 17, 20, 23."),
                                         ("standalone_deep", "Deep layers", "Encoder layers 26, 29, 32, 35.")):
                    controls[key] = gr.Slider(0, 2, step=.05, min_width=220, **layer_args(key, label, info))
            gr.Markdown("Equal gains are neutral. Overall token strength is preserved. "
                        "Applies throughout the main pass, independently of variance timing and fading. "
                        "Reset restores 1 / 1 / 1 and no protection; it keeps Enable as chosen.")
            with gr.Accordion("Prompt protection", open=False):
                with gr.Row():
                    controls["standalone_protect_from"] = gr.Dropdown(["beginning", "end"],
                        **layer_args("standalone_protect_from", "Protect prompt from"))
                    controls["standalone_protect_percent"] = gr.Slider(0, 99, step=1,
                        **layer_args("standalone_protect_percent", "Protect prompt (%)",
                            "Leaves this proportion of encoded tokens unchanged by layer balance. Variance noise keeps its own protection settings."))
            standalone_inputs = [controls[key] for key in standalone.KEYS[:4]]
            standalone_preset.input(apply_layer_preset, [standalone_preset], standalone_inputs[1:],
                                    queue=False, show_progress="hidden")
            standalone_reset.click(lambda: [standalone.DEFAULT_VALUES[key] for key in standalone.KEYS[1:]], [],
                [controls[key] for key in standalone.KEYS[1:]], queue=False, show_progress="hidden")
            for control in standalone_inputs:
                control.change(identify_layer_preset, standalone_inputs, [standalone_preset, standalone_summary],
                               queue=False, show_progress="hidden")
            gr.context.Context.root_block.load(identify_layer_preset, standalone_inputs,
                [standalone_preset, standalone_summary], queue=False, show_progress="hidden")
        effect_controls = [controls[key] for key in PRESET_KEYS] + [controls[RANGE_KEY]]
        reset_effects.click(reset_effect_settings, [], [controls[key] for key in RESET_KEYS] + [controls[RANGE_KEY]],
                            queue=False, show_progress="hidden")
        # Only a user's selection applies a recipe. Programmatic changes from
        # PNG restore, startup or matching must never reapply/overwrite values.
        mode.input(apply_mode_with_range, [mode], [controls[key] for key in MODE_KEYS] + [controls[RANGE_KEY]],
                   queue=False, show_progress="hidden")
        intensity.input(apply_intensity, [intensity], [controls[key] for key in INTENSITY_KEYS],
                        queue=False, show_progress="hidden")
        gr.on([control.change for control in effect_controls], identify_presets, effect_controls,
              [mode, intensity, description], queue=False, show_progress="hidden", trigger_mode="always_last")
        gr.context.Context.root_block.load(identify_presets, effect_controls, [mode, intensity, description],
                                          queue=False, show_progress="hidden")
        self.infotext_fields = ([PasteField(controls[key], RESTORERS[key]) for key in KEYS]
                               + [PasteField(controls[key], standalone.RESTORERS[key]) for key in standalone.KEYS]
                               + [PasteField(controls[RANGE_KEY], restore_range)])
        self.paste_field_names = list(LABELS.values()) + list(standalone.LABELS.values()) + [RANGE_LABEL]
        return [controls[key] for key in KEYS+standalone.KEYS+(RANGE_KEY,)]

    def process(self, p, *values):
        state = SimpleNamespace(active=False, options=None, schedules=[], seeds=[], calls=0, balance_active=False,
                                noise_enabled=False, standalone_enabled=False, layer_options=None, keep_prompts=None)
        setattr(p, ATTR, state)
        for key in list(p.extra_generation_params):
            if any(key == prefix or key.startswith(prefix+" ") for prefix in (PREFIX, standalone.PREFIX)):
                p.extra_generation_params.pop(key)
        supplied = dict(DEFAULTS, **dict(zip(KEYS, values[:len(KEYS)])))
        standalone_values = standalone.DEFAULT_VALUES | dict(zip(standalone.KEYS, values[len(KEYS):]))
        range_index = len(KEYS) + len(standalone.KEYS)
        range_value = values[range_index] if len(values) > range_index else RANGE_DEFAULT
        state.noise_enabled = as_bool(supplied["enabled"])
        state.standalone_enabled = as_bool(standalone_values["standalone_enabled"])
        if not state.noise_enabled and not state.standalone_enabled:
            return
        try:
            if state.standalone_enabled:
                state.layer_options = standalone.layer_options(standalone_values)
            if state.noise_enabled:
                normalized_range = normalize_range(range_value)
                if normalized_range:
                    supplied[RANGE_KEY] = normalized_range
                # An overridden embedded 0/0/0 balance must not block the
                # independently valid standalone panel. Preserve it for replay.
                state.options = validate_options(dict(supplied, layer_enabled=False) if state.standalone_enabled else supplied)
                state.options["layer_enabled"] = as_bool(supplied["layer_enabled"])
            else:
                state.options = dict(state.layer_options)
            if not state.standalone_enabled:
                state.layer_options = state.options
            state.balance_active = layer_balance_active(state.layer_options)
            if state.standalone_enabled:
                saved = standalone.normalized_values(state.layer_options)
                p.extra_generation_params.update({standalone.LABELS[key]: saved[key] for key in standalone.KEYS})
                p.extra_generation_params[standalone.PREFIX+" version"] = VERSION
                p.extra_generation_params[standalone.PREFIX+" status"] = "Not applied" if state.balance_active else "Neutral; no change"
            if not state.noise_enabled:
                p.extra_generation_params[PREFIX] = False
                return
            mode = state.options["seed_mode"]
            state.seeds = [int(seed) % (1 << 64) if mode == "Follow image seed" else
                           secrets.randbits(64) if mode == "Random per image" else int(state.options["seed"])
                           for seed in p.all_seeds]
            p.extra_generation_params.update({LABELS[key]: state.options[key] for key in KEYS})
            start, stop = active_noise_range(state.options)
            p.extra_generation_params[RANGE_LABEL] = f"{start}:{stop}"
            p.extra_generation_params[PREFIX+" version"] = VERSION
            p.extra_generation_params[PREFIX+" preset"] = matching_preset(state.options)
            p.extra_generation_params[PREFIX+" mode"] = matching_mode(state.options)
            p.extra_generation_params[PREFIX+" intensity"] = matching_intensity(state.options)
            p.extra_generation_params[LABELS["seed"]] = metadata_seed
            p.extra_generation_params[PREFIX+" timing"] = "sigma progress"
            p.extra_generation_params[PREFIX+" status"] = "Not applied"
        except Exception as exc:
            skip(p, state, str(exc))

    def process_batch(self, p, *values, **kwargs):
        state = getattr(p, ATTR, None)
        if state is None:
            return
        state.keep_prompts = None
        if not is_krea(p.sd_model) or getattr(p, "init_images", None) is not None:
            return
        # These are the batch-local prompts after LoRA parsing, before encoding.
        # Keep all_prompts/all_hr_prompts intact for PNG metadata and replay.
        for name in ("prompts", "hr_prompts"):
            prompts = getattr(p, name, None)
            if not prompts or not any(keep.TAGS.search(prompt) for prompt in prompts):
                continue
            if name == "prompts" and (state.noise_enabled or state.balance_active):
                state.keep_prompts = list(prompts)
            prompts[:] = [keep.TAGS.sub("", prompt) for prompt in prompts]

    @torch.inference_mode()
    def process_before_every_sampling(self, p, *values, **kwargs):
        state = getattr(p, ATTR, None)
        if state is None:
            return
        state.active, state.schedules = False, []
        if state.options is None or getattr(p, "is_hr_pass", False):
            return
        if not state.noise_enabled and not state.balance_active:
            return
        state.calls = 0
        try:
            if not is_krea(p.sd_model):
                raise ValueError("This port supports Krea 2 models only")
            if legacy_sve_enabled(p):
                raise ValueError("Turn off Forge's separate Seed Variance Enhancer panel; the two do not stack")
            if getattr(p, "refiner_checkpoint_info", None) is not None:
                raise ValueError("Disable the refiner for Krea SVE")
            cond = kwargs["c"]
            offset = p.iteration * p.batch_size
            # Other scripts may finalize seeds/batch counts after process().
            # Follow the actual sampling batch, not an early UI snapshot.
            seeds = [0] * len(cond.batch)
            if state.noise_enabled:
                if len(p.seeds) != len(cond.batch):
                    raise ValueError("Prompt/seed batch sizes do not match")
                mode = state.options["seed_mode"]
                for i, image_seed in enumerate(p.seeds):
                    index = offset+i
                    if index >= len(state.seeds):
                        if index != len(state.seeds):
                            raise ValueError("Non-contiguous image batch")
                        state.seeds.append(secrets.randbits(64) if mode == "Random per image" else int(state.options["seed"]))
                    if mode == "Follow image seed":
                        state.seeds[index] = int(image_seed) % (1 << 64)
                seeds = state.seeds[offset:offset+len(cond.batch)]
                if len(seeds) != len(cond.batch):
                    raise ValueError("Prompt/seed batch sizes do not match")
            prepared, lines = [], []
            # Deduplicate repeated scheduled tensors without editing cached conds.
            cache = {}
            keep_rows = {}
            if state.keep_prompts is not None:
                keep_rows = keep.batch_rows(p.sd_model.text_processing_engine_qwen, state.keep_prompts,
                                            p.prompts, cond.batch, p.firstpass_steps)
            for image, (branches, seed) in enumerate(zip(cond.batch, seeds)):
                for branch_index, branch in enumerate(branches):
                    schedule = []
                    for version_index, entry in enumerate(branch.schedules):
                        emb = entry.cond
                        if not isinstance(emb, torch.Tensor) or emb.ndim != 3 or emb.shape[-2:] != (12, 2560):
                            raise ValueError("Expected Krea 2 [tokens, 12, 2560] conditioning")
                        rows = keep_rows.get((image, branch_index, version_index), ())
                        key = (id(emb), seed, rows)
                        if key not in cache:
                            balanced = balance_encoder_layers(emb, state.layer_options, rows)
                            noise = stabilizer = None
                            if state.noise_enabled:
                                delta, diag = conditioning_noise(balanced.reshape(1, emb.shape[0], -1), state.options, seed, rows)
                                noise = delta.reshape_as(emb)
                                stabilizer = ConditioningStabilizer(balanced, noise) if state.options["stabilization"] else None
                                lines.append(f"Image {offset+image+1}: " + diag.text())
                            balance_delta = balanced.float() - emb.float() if state.balance_active else None
                            cache[key] = (noise, stabilizer, balance_delta)
                        schedule.append(SimpleNamespace(end_at_step=entry.end_at_step,
                                                        cond=cache[key][0], stabilizer=cache[key][1],
                                                        balance_delta=cache[key][2]))
                    if not schedule:
                        raise ValueError("Empty prompt schedule")
                    prepared.append(schedule)
            state.schedules, state.active = prepared, bool(prepared)
            if state.noise_enabled:
                lines.append(refinement_description(*(state.options[key] for key in REFINEMENT_KEYS),
                    state.options["window"], state.options["switch_percent"], state.options.get(RANGE_KEY, RANGE_DEFAULT)))
            lines.append(layer_description(*(state.layer_options[key] for key in LAYER_KEYS)))
            if state.standalone_enabled:
                lines.append("Layer balance source: standalone panel; embedded layer balance is not applied.")
            state.summary = "\n".join(lines)
            # PNG replay must not leave an already-checked legacy SVE enabled.
            # The conflict check above happens first; this changes metadata only.
            p.extra_generation_params["SVE Enable"] = False
            effect_status(p, state, "Prepared; no active evaluations yet")
            report(state.summary + ("\nNoise active range: %g–%g%%; sigma-based denoising progress." % active_noise_range(state.options)
                                    if state.noise_enabled else "\nNo variance noise; main pass only."), state.options["log"])
        except Exception as exc:
            skip(p, state, str(exc))

    def post_sample(self, p, ps, *values):
        state = getattr(p, ATTR, None)
        if state is not None and state.options is not None and hasattr(state, "summary"):
            report(state.summary + f"\nApplied to {state.calls} model evaluations (not counted steps). Main pass only.", state.options["log"])
            if state.calls == 0:
                effect_status(p, state, "No evaluations in selected window" if state.noise_enabled else "No main-pass evaluations")
            state.active, state.schedules = False, []

    def postprocess(self, p, processed, *values):
        state = getattr(p, ATTR, None)
        if state is not None:
            state.active, state.schedules = False, []


script_callbacks.on_cfg_denoiser(on_cfg)
