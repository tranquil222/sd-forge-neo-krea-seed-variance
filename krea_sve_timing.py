"""Noise-range timing and UI bridge; legacy timing remains valid for replay."""
from html import escape
import math

RANGE_KEY = "noise_range"
RANGE_LABEL = "Krea SVE noise range"
RANGE_DEFAULT = ""  # Empty means use the saved legacy window/switch, not UI defaults.


def parse_range(value):
    """A single atomic 'start:stop' value, in model denoising-progress percent."""
    try:
        start, stop = (float(part) for part in str(value).split(":"))
    except (TypeError, ValueError):
        raise ValueError("Noise range must contain Start:Stop percentages") from None
    if not all(math.isfinite(v) for v in (start, stop)) or not 0 <= start < stop <= 100:
        raise ValueError("Noise range must satisfy 0 <= Start < Stop <= 100")
    return start, stop


def normalize_range(value):
    if value is None or value == "":
        return RANGE_DEFAULT
    start, stop = parse_range(value)
    return f"{start}:{stop}"


def active_noise_range(options):
    value = options.get(RANGE_KEY, RANGE_DEFAULT)
    if value not in (None, ""):
        return parse_range(value)
    window = options.get("window", "Beginning")
    switch = float(options.get("switch_percent", 25))
    if window == "All":
        return 0., 100.
    return (0., switch) if window == "Beginning" else (switch, 100.)


def noise_window_active(options, sigma, percent_to_sigma):
    """Start inclusive, Stop exclusive; 0/100 do not clip schedule endpoints.

    Thus 0:25 matches Beginning/25 exactly, 25:100 matches Ending/25,
    and 0:100 matches All, including boundary/substep evaluations.
    """
    start, stop = active_noise_range(options)
    sigma = float(sigma)
    return ((start == 0 or sigma <= float(percent_to_sigma(start / 100))) and
            (stop == 100 or sigma > float(percent_to_sigma(stop / 100))))


def restore_range(params):
    # Missing metadata must clear a previously selected custom range.
    return params.get(RANGE_LABEL, RANGE_DEFAULT)


def range_state(window, switch, value):
    """Hidden server state updates the existing handles, never replaces them."""
    error = ""
    try:
        start, stop = active_noise_range(dict(window=window, switch_percent=switch, noise_range=value))
    except (TypeError, ValueError) as exc:
        start, stop, error = 0., 25., str(exc)
    return (f'<span data-krea-noise-state data-start="{start}" data-stop="{stop}" '
            f'data-value="{escape(str(value or ""), quote=True)}" '
            f'data-error="{escape(error, quote=True)}"></span>')


RANGE_HTML = '''
<div class="krea-noise-range" data-krea-noise-range role="group" aria-labelledby="krea-noise-range-label">
  <div class="krea-range-heading">
    <span id="krea-noise-range-label">Noise active range</span>
    <div class="krea-range-readouts">
      <span>Start <span data-range-readout="start">0%</span></span>
      <span aria-hidden="true">—</span>
      <span>Stop <span data-range-readout="stop">25%</span></span>
    </div>
  </div>
  <div class="krea-range-help" id="krea-noise-range-help">Denoising progress, not counted steps. Noise is off outside this range.</div>
  <div class="krea-range-track">
    <div class="krea-range-rail"><div class="krea-range-fill"></div></div>
    <input data-range-handle="start" type="range" min="0" max="100" step="any" value="0" aria-label="Noise start percent" aria-describedby="krea-noise-range-help">
    <input data-range-handle="stop" type="range" min="0" max="100" step="any" value="25" aria-label="Noise stop percent" aria-describedby="krea-noise-range-help">
  </div>
  <div class="krea-range-scale" aria-hidden="true"><span>0%</span><span>100%</span></div>
  <div class="krea-range-error" role="status" aria-live="polite"></div>
</div>
'''
