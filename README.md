# Krea Seed Variance Enhancer for Forge Neo

Add more variety to **Krea 2 RAW and Turbo** generations by introducing controlled,
seed-based noise into the model's interpretation of your prompt. Choose how much
variation to add and when it applies during generation.

An unofficial Forge Neo adaptation of
[HARUKI's KreaSeedVarianceEnhancer](https://github.com/harukimix/KreaSeedVarianceEnhancer),
itself based on ChangeTheConstants' SeedVarianceEnhancer. This version adds Forge
integration, independent mode/intensity controls, fading, conditioning
stabilization, and encoder layer balance. Model and LoRA weights are not changed.

**Current build on `main`: 0.2.0-dev.7.** Wrap any phrase in the positive
prompt with `<keep>…</keep>` to exclude it from variation without changing word
order. For example: `A rainy street, <keep>a lamp in the upper left</keep>`.
This protects prompt tokens, not pixels or exact lettering.

## Compatibility

| Setup | Support |
| --- | --- |
| Krea 2 RAW or Turbo in Forge Neo | Main txt2img pass, positive prompt conditioning only |
| Krea 2 RAW with a Turbo LoRA | Supported; the LoRA's files and weight settings are unchanged |
| Hires | This extension leaves the Hires pass unchanged |
| img2img, refiners, other model families | Not supported |
| Forge's separate Seed Variance Enhancer | Disable it while using this extension; the two do not stack |

The starting settings come from a Turbo-focused node. RAW may need different
intensity settings. This is a variation tool, not a dedicated pose control or a
guarantee of better quality, preserved identity, or improved texture.

## Install

In **Extensions → Install from URL**, enter:

```text
https://github.com/tranquil222/sd-forge-neo-krea-seed-variance
```

Restart Forge completely after installation or an update. A page refresh is not
enough. No additional packages or model downloads are needed. If replacing a
manually installed copy, keep only one copy of the extension active.

## Quick start

1. Load a Krea 2 model and open **Krea Seed Variance Enhancer** under txt2img.
2. Disable Forge's separate **Seed Variance Enhancer** panel, if enabled.
3. Enable this extension. Start with **Standard variation + Medium**.
4. Use **Follow image seed** for normal seed-to-seed variation. To explore variations
   while keeping the image seed fixed, use **Random**, or select **Fixed**
   and change the **Fixed variation seed**.
5. Adjust one setting at a time. Try **Continuous variation** to keep variation
   active throughout sampling; reduce intensity if prompt details drift too far.

The extension starts disabled. Fading, stabilization, and layer balance are also
off by default.

## Mode and intensity

**Mode** controls timing, noise method, and prompt protection. **Intensity** controls
strength and coverage. Changing either keeps the other unchanged. Manual edits
show **Custom / current settings** on the affected dropdown; Custom does not disable
the effect. Neither dropdown changes Enable, seeds, logging, or optional effects.

| Mode | Behavior |
| --- | --- |
| Standard variation | Uniform noise on individual features before 25% denoising progress, then clean conditioning. The default mode. |
| Continuous variation | Gaussian noise on whole token vectors throughout sampling. |
| Early exploration | Gaussian noise on whole token vectors before 40% progress, then clean conditioning. |
| Late variation | Gaussian noise on individual features after 65% progress. |
| Protect prompt opening | Continuous whole-token variation, leaving the first 40% of encoded tokens unchanged. |

Feature-level noise affects individual numbers in the prompt embedding. Token-level
noise affects complete encoded token vectors. Tokens are not necessarily whole
words, and token protection does not isolate a particular subject or LoRA.

To protect specific words in any mode, wrap them in `<keep>…</keep>` in the
positive prompt. For example:

`A rainy street at night, <keep>street lamp with fog and rain on the top left of the image</keep>`

Krea reads the same words in the same order, without the tags. Only that
occurrence is protected; you can mark multiple phrases. Tokens overlapping a
marked phrase are excluded from variance noise, stabilization, and this plugin’s
layer balance, in addition to any percentage protected at the beginning or end.
This does not lock the placement or appearance of an object in the image.
Tags stay in PNG prompt metadata for replay. With the panel off, Krea txt2img
still reads the clean text; Hires also sees clean text without variance.

| Intensity | Auto strength | Randomize |
| --- | --- | --- |
| Light | 0.5 | 30% |
| Light+ | 0.75 | 30% |
| Medium | 1 | 50% |
| Medium+ | 1.5 | 50% |
| Heavy | 2 | 65% |
| Heavy+ | 3 | 65% |

Each **+** raises auto strength by 50% without changing coverage. Every mode supports
every intensity. Higher intensity can increase variation, prompt/identity drift,
and artifacts; these are starting settings, not quality guarantees.

## Fine-tuning

| Control | Meaning |
| --- | --- |
| Auto strength factor | Noise scale is the measured embedding standard deviation multiplied by this factor. 0 uses Manual strength under Advanced. |
| Randomize (%) | Percentage of features or tokens selected for noise. |
| Noise active range | Start and stop percentages of model sigma-based denoising progress, not counted sampler steps. Noise is off outside the range. |
| Noise distribution | Uniform or Gaussian, matched for expected noise power. |
| Noise selection | Individual feature values or whole encoded token vectors. |
| Protect prompt | Leave a prefix or suffix of encoded tokens unchanged. |

### Noise active range

Drag either handle; **Start** and **Stop** show read-only percentages. For example,
**20–60%** adds noise only during that part of denoising. Start must be below Stop.
Arrow keys move a focused handle by 1%; Page Up/Down by 10%; Home/End move toward
the limits without crossing the other handle. There are no editable number fields.

- **0–25%** is the default early window.
- **65–100%** adds noise late.
- **0–100%** keeps noise active throughout sampling.

Start is inclusive; Stop is exclusive unless it is 100%. These percentages use
the model's sigma-based denoising progress, not counted steps or substeps.
Sigma Rescale can change which evaluations fall inside the range. Choosing a Mode
loads its range; changing Intensity keeps the range. Manual range edits show Custom
mode unless all mode settings match a preset.

After noise stops, clean conditioning returns, but earlier changes to the image
are not undone. The range does not lock composition or disable encoder layer balance.

### Reset effect settings

Resets this panel to **Standard variation + Medium**: auto strength 1, randomize
50%, noise range 0–25%, uniform/value noise, no prompt protection, and manual
strength 20. Manual strength is ignored while auto strength is above 0.

Fading, stabilization, and embedded layer balance are turned off and their values
reset. Enable, variation seed mode/seed, and logging are kept. The separate
**Krea Encoder Layer Balance** panel, other extensions, and saved queue jobs are
not changed.

## Fading and conditioning stabilization

These optional controls are off by default. Changing Mode or Intensity does not
reset them.

**Smooth fading** gradually reduces noise amplitude within the selected noise
window. Defaults are 40 → 90% denoising progress, leaving 25% of the noise amplitude.
The remaining percentage refers to amplitude, not token count. 0 returns to clean
conditioning; 100 makes no reduction. Fade start must be earlier than fade end.

Fading does not override **Noise active range**. To fade over the full run, set
the noise range to **0–100%**. With the default 0–25% range, the 40 → 90% fade is
outside the active window and has no effect. Progress is sigma-based, not counted
steps; nonmonotonic schedules can revisit an earlier fade strength.

**Conditioning stabilization (%)** blends noisy embeddings toward their original
mean and standard deviation within affected token/layer values. 0 is off; 100 fully
normalizes those values, subject to tensor precision. It may reduce variation.
This changes text conditioning, **not sampler sigmas**, and is not Sigma Rescale.
It is not a guaranteed artifact fix.

Protected/null tokens, unselected values, negative conditioning, and synthetic
batch padding remain untouched. With both options off, the previous noise math
and random-number behavior are preserved. See [UPSTREAM.md](UPSTREAM.md) for the
design references and implementation differences.

## Encoder layer balance

The separate **Krea Encoder Layer Balance** panel works with Seed Variance **off**
and adds no noise. It adjusts the relative influence of three groups of Krea's
encoder outputs, with its own enable switch, presets, and prompt protection.

| Group | Encoder layers |
| --- | --- |
| Shallow | 2, 5, 8, 11 |
| Middle | 14, 17, 20, 23 |
| Deep | 26, 29, 32, 35 |

These are encoder layers, not sampling steps or dedicated face/texture controls.
The presets are Neutral, Shallow emphasis, Middle emphasis, and Deep emphasis.
Each emphasis raises one group to 1.25 and leaves the others at 1.

- Neutral is **1 / 1 / 1**. Equal positive gains are also neutral; each token's
  overall RMS is preserved. At least one group must remain above 0.
- **Reset to neutral** restores 1 / 1 / 1 and zero protection, keeping Enable unchanged.
- Balance acts throughout the main pass, independently of noise timing and fading.
- If both panels are enabled, the separate panel supplies the layer settings once;
  the embedded gains are not applied again. Noise keeps its own prompt protection.

The **Encoder layer balance** section inside Seed Variance remains available for
existing workflows. It requires the main enhancer to be enabled, shares that
panel's prompt protection, and applies before noise and stabilization. With layer
balance active, "clean conditioning" means layer-balanced conditioning.

Neither panel changes model, encoder, or LoRA weights. Compare small adjustments
at fixed image and variation seeds; this remains an experimental effect.

## Restoring images and queued jobs

When PNG metadata saving is enabled, each image stores the actual controls,
variation seed, version, and application/skip status. Use the original PNG with
**PNG Info → Send to txt2img**, or IIB's normal **Send to txt2img**. Sending only
the prompt does not restore extension settings.

- Random-per-image PNGs restore **Fixed** mode with the recorded variation seed.
- Old PNGs without extension settings disable it. Missing optional fields restore
  off/neutral defaults, not whatever happens to be displayed in the UI.
- Mode/intensity/preset names are reference labels; replay uses actual saved values.
  Previous **Original behavior** images retain their settings and display
  **Standard variation**. Retired Chaos/Chaos+ values restore unchanged as Custom.
- The separate layer panel has its own saved controls. Older images restore it off.
- Older Beginning/Ending/All timing settings display as equivalent start–stop
  ranges and keep their original evaluation boundaries. New custom ranges are
  saved in **Krea SVE noise range** as `start:stop`; use a range-capable version
  of the extension to restore them. The old timing fields remain for compatibility.
- Queues that capture extension controls can save these settings. Whether older
  queued jobs migrate depends on your queue extension. No queue is required.

For reproduction, also match the model, LoRAs and weights, image seed, sampler,
scheduler, steps, CFG, and other extensions. Settings alone cannot restore missing
dependencies or guarantee identical output across hosts.

## Diagnostics

Open **Diagnostics / credits → Refresh diagnostics** after generation. The console
can report the same information: measured embedding scale, actual perturbation,
active model evaluations, and reasons for skipping the effect. Model evaluations
are not the displayed sampler step count.

## Credits and development

The adaptation uses the upstream **MIT-0** license. Attribution, pinned source,
and technical differences are recorded in [UPSTREAM.md](UPSTREAM.md) and
[LICENSE](LICENSE). See [CIVITAI.md](docs/CIVITAI.md) for sharing image settings.

CPU tests use Forge's Python, without loading models:

```powershell
..\..\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The frontend bridge has dependency-free DOM-contract tests:

```text
node --test tests/test_range_ui.cjs
```

For a checkout outside Forge, set `FORGE_ROOT` to the Forge directory for real PNG
formatter/parser checks. Set `KREA_SVE_UPSTREAM` to the pinned upstream Python file
for numerical parity checks. Full-model visual results remain setup-dependent.
