"""Independent layer-balance controls; shared tensor path, no duplicate effect."""
from krea_sve_core import DEFAULTS, as_bool, validate_options

TITLE = "Krea Encoder Layer Balance"
PREFIX = "Krea Layer Balance"
KEYS = ("standalone_enabled", "standalone_shallow", "standalone_middle", "standalone_deep",
        "standalone_protect_from", "standalone_protect_percent")
DEFAULT_VALUES = dict(zip(KEYS, (False, 1.0, 1.0, 1.0, "beginning", 0.0)))
LABELS = dict(zip(KEYS, (PREFIX, PREFIX+" shallow", PREFIX+" middle", PREFIX+" deep",
                        PREFIX+" protect from", PREFIX+" protect percent")))


def layer_options(values):
    """Validate independently of disabled variance settings (including seeds)."""
    values = DEFAULT_VALUES | values
    return validate_options(dict(DEFAULTS, enabled=True, auto_strength_factor=0, strength=0,
        window="All", log=False, layer_enabled=as_bool(values["standalone_enabled"]),
        layer_shallow=values["standalone_shallow"], layer_middle=values["standalone_middle"],
        layer_deep=values["standalone_deep"], protect_from=values["standalone_protect_from"],
        protect_percent=values["standalone_protect_percent"]))


def normalized_values(options):
    return dict(zip(KEYS, (options["layer_enabled"], options["layer_shallow"], options["layer_middle"],
                          options["layer_deep"], options["protect_from"], options["protect_percent"])))


def restore_field(key, params):
    value = params.get(LABELS[key], DEFAULT_VALUES[key])
    return as_bool(value) if key == "standalone_enabled" else value


# Missing fields explicitly turn this panel off when restoring older images.
RESTORERS = {key: (lambda params, key=key: restore_field(key, params)) for key in KEYS}
