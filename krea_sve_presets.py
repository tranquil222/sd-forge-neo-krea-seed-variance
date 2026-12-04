"""UI recipes only: generation/PNG/queue values remain the existing controls."""
from krea_sve_core import DEFAULTS
from krea_sve_timing import active_noise_range

CUSTOM = "Custom / current settings"
# Never include enabled, either seed control, or logging in a recipe.
PRESET_KEYS = ("auto_strength_factor", "randomize_percent", "window", "switch_percent",
               "distribution", "granularity", "protect_from", "protect_percent", "strength")


def _recipe(description, **changes):
    values = {key: DEFAULTS[key] for key in PRESET_KEYS}
    values.update(window="All", distribution="gaussian", granularity="tokens")
    values.update(changes)
    return dict(description=description, values=values)


PRESETS = {
    "Light": _recipe("Gentle whole-token variation throughout sampling.",
                     auto_strength_factor=0.5, randomize_percent=30.0),
    "Light+": _recipe("A stronger Light setting, with the same 30% whole-token selection throughout sampling.",
                      auto_strength_factor=0.75, randomize_percent=30.0),
    "Medium": _recipe("Balanced starting point: whole-token variation throughout sampling.",
                      auto_strength_factor=1.0, randomize_percent=50.0),
    "Medium+": _recipe("Medium with auto strength raised to 1.5; keeps the same 50% whole-token selection throughout sampling.",
                       auto_strength_factor=1.5, randomize_percent=50.0),
    "Heavy": _recipe("Stronger whole-token variation throughout sampling; more prompt and identity drift is possible.",
                     auto_strength_factor=2.0, randomize_percent=65.0),
    "Heavy+": _recipe("Higher-strength Heavy variation, with the same 65% token selection. Prompt and identity drift can increase.",
                      auto_strength_factor=3.0, randomize_percent=65.0),
    "Chaos": _recipe("Experimental, high-strength variation throughout sampling. Expect prompt drift and possible artifacts.",
                     auto_strength_factor=4.0, randomize_percent=80.0),
    "Chaos+": _recipe("Very high-strength experimental variation. Keeps Chaos's 80% token selection; artifacts and major prompt drift are possible.",
                      auto_strength_factor=6.0, randomize_percent=80.0),
    "Early exploration": _recipe("Noisy conditioning early, then the clean prompt returns. The final image may settle back toward the usual composition.",
                                 window="Beginning", switch_percent=40.0),
    "Late variation": _recipe("Leaves early conditioning unchanged, then adds light feature-level noise late. Not a composition lock or a guaranteed texture improvement.",
                              auto_strength_factor=0.5, randomize_percent=30.0,
                              window="Ending", switch_percent=65.0, granularity="values"),
    "Protect prompt opening": _recipe("Medium variation while leaving the first 40% of encoded prompt tokens untouched. This does not isolate or protect a particular LoRA.",
                                      protect_from="beginning", protect_percent=40.0),
    "Original defaults": dict(description="The original node's starting recipe: uniform, value-level noise early, then clean conditioning.",
                              values={key: DEFAULTS[key] for key in PRESET_KEYS}),
}
CHOICES = (CUSTOM, *PRESETS)


def preset_values(name):
    """Return a fresh mapping; Custom/unknown labels never change controls."""
    recipe = PRESETS.get(name)
    return dict(recipe["values"]) if recipe is not None else None


def matching_preset(values):
    match = _matching_axis(values, {name: recipe["values"] for name, recipe in PRESETS.items()})
    if match != CUSTOM:
        return match
    mode, intensity = matching_mode(values), matching_intensity(values)
    return f"{mode} / {intensity}" if CUSTOM not in (mode, intensity) else CUSTOM


def preset_description(name):
    recipe = PRESETS.get(name)
    if recipe is None:
        return "Custom settings. Choose a preset to fill the effect controls, or adjust them below."
    values = recipe["values"]
    window = "all sampling" if values["window"] == "All" else (
        f"before {values['switch_percent']:g}% progress" if values["window"] == "Beginning" else
        f"after {values['switch_percent']:g}% progress")
    return (recipe["description"] + f"  \n**{values['auto_strength_factor']:g}× auto strength · "
            f"{values['randomize_percent']:g}% {values['granularity']} · {window}**")


# Keep the original recipes above intact for old PNG labels and integrations,
# including retired Chaos recipes. They are not the selectable UI catalog.
# The UI axes own disjoint controls: changing either cannot reset the other.
MODE_KEYS = ("window", "switch_percent", "distribution", "granularity", "protect_from", "protect_percent")
INTENSITY_KEYS = ("auto_strength_factor", "randomize_percent", "strength")
MODES = {
    name: {key: PRESETS[legacy]["values"][key] for key in MODE_KEYS}
    for name, legacy in (
        ("Continuous variation", "Medium"), ("Early exploration", "Early exploration"),
        ("Late variation", "Late variation"), ("Protect prompt opening", "Protect prompt opening"),
        ("Standard variation", "Original defaults"),
    )
}
MODE_DESCRIPTIONS = {
    "Continuous variation": "Adds whole-token variation throughout sampling.",
    "Early exploration": "Adds whole-token variation early, then restores clean conditioning.",
    "Late variation": "Leaves early conditioning unchanged, then adds variation to individual features later.",
    "Protect prompt opening": "Adds continuous whole-token variation, leaving the first 40% of encoded tokens unchanged.",
    "Standard variation": "Adds uniform noise to individual features early, then restores clean conditioning.",
}
INTENSITIES = {
    name: {key: PRESETS[name]["values"][key] for key in INTENSITY_KEYS}
    for name in ("Light", "Light+", "Medium", "Medium+", "Heavy", "Heavy+")
}
MODE_CHOICES = (CUSTOM, *MODES)
INTENSITY_CHOICES = (CUSTOM, *INTENSITIES)


def mode_values(name):
    # Accept the previous helper name without exposing development terminology.
    if name == "Original behavior":
        name = "Standard variation"
    return dict(MODES[name]) if name in MODES else None


def intensity_values(name):
    return dict(INTENSITIES[name]) if name in INTENSITIES else None


def combined_values(mode, intensity):
    pattern, level = mode_values(mode), intensity_values(intensity)
    return pattern | level if pattern is not None and level is not None else None


def _matching_axis(values, recipes):
    for name, recipe in recipes.items():
        if "window" in recipe:
            try:
                if not all(abs(a - b) < 1e-9 for a, b in zip(active_noise_range(values), active_noise_range(recipe))):
                    continue
            except (TypeError, ValueError):
                continue
        for key, expected in recipe.items():
            if key in ("window", "switch_percent"):
                continue  # Match effective timing, including an explicit range.
            actual = values.get(key)
            if isinstance(expected, (int, float)):
                try:
                    same = abs(float(actual) - expected) < 1e-9
                except (TypeError, ValueError):
                    same = False
            else:
                same = actual == expected
            if not same:
                break
        else:
            return name
    return CUSTOM


def matching_mode(values):
    return _matching_axis(values, MODES)


def matching_intensity(values):
    return _matching_axis(values, INTENSITIES)


def settings_description(values):
    mode, intensity = matching_mode(values), matching_intensity(values)
    explanation = MODE_DESCRIPTIONS.get(mode, "Custom timing, noise method or token protection.")
    if intensity in ("Heavy", "Heavy+"):
        explanation += " Higher intensity can reduce prompt adherence."
    elif intensity in ("Chaos", "Chaos+"):
        explanation += " Experimental intensity: major prompt drift and artifacts are possible."
    try:
        start, stop = active_noise_range(values)
        window = f"{start:g}–{stop:g}% progress"
    except (TypeError, ValueError) as exc:
        return str(exc)
    selection = "features" if values.get("granularity") == "values" else "tokens"
    strength = (f"{values.get('auto_strength_factor')}× auto strength"
                if float(values.get("auto_strength_factor", 0)) > 0 else
                f"{values.get('strength')} manual strength")
    return (explanation + f"  \n**{strength} · "
            f"{values.get('randomize_percent')}% {selection} · {window}**")
