import json
from pathlib import Path
import sys
import unittest

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_fixture import load_adapter
from krea_sve_core import DEFAULTS, KEYS, LABELS, RESTORERS, validate_options
from krea_sve_presets import (PRESETS, PRESET_KEYS, CUSTOM, matching_preset,
                              preset_values, preset_description, MODE_KEYS, INTENSITY_KEYS,
                              MODES, INTENSITIES, mode_values, intensity_values, combined_values,
                              matching_mode, matching_intensity, INTENSITY_CHOICES)

adapter, _ = load_adapter()


class PresetTests(unittest.TestCase):
    def test_all_presets_valid_and_do_not_own_enable_seed_or_logging(self):
        protected = dict(enabled=False, seed_mode="Fixed", seed=str(2**64-1), log=False)
        for name in PRESETS:
            patch = preset_values(name)
            actual = validate_options(dict(DEFAULTS, **protected) | patch)
            self.assertEqual({key: actual[key] for key in protected}, protected)
            self.assertEqual(set(patch), set(PRESET_KEYS))
            self.assertEqual(matching_preset(actual), name)

    def test_intensity_ladder_increases_expected_noise_power(self):
        # With matched noise distributions, power scales with strength² × mask fraction.
        powers = []
        for name in ("Light", "Light+", "Medium", "Medium+", "Heavy", "Heavy+", "Chaos", "Chaos+"):
            values = preset_values(name)
            self.assertEqual(values["window"], "All")
            powers.append(values["auto_strength_factor"]**2 * values["randomize_percent"] / 100)
        self.assertTrue(all(a < b for a, b in zip(powers, powers[1:])))

    def test_custom_and_unknown_selection_do_not_change_controls(self):
        for name in (CUSTOM, "Removed preset", None):
            self.assertIsNone(preset_values(name))
            for apply, keys in ((adapter.apply_mode, MODE_KEYS), (adapter.apply_intensity, INTENSITY_KEYS)):
                updates = apply(name)
                self.assertEqual(len(updates), len(keys))
                self.assertTrue(all("value" not in update for update in updates))

    def test_manual_tweak_changes_match_but_seed_changes_do_not(self):
        values = dict(DEFAULTS) | preset_values("Medium")
        self.assertEqual(matching_preset(dict(values, seed="18", seed_mode="Fixed")), "Medium")
        self.assertEqual(matching_preset(dict(values, auto_strength_factor=1.05)), CUSTOM)
        self.assertEqual(matching_preset(dict(values, auto_strength_factor=float("nan"))), CUSTOM)

    def test_recipes_cannot_be_mutated_through_returned_values(self):
        values = preset_values("Light")
        values["auto_strength_factor"] = 90
        self.assertNotEqual(preset_values("Light")["auto_strength_factor"], 90)

    def test_png_restores_values_even_when_saved_preset_name_disagrees(self):
        values = dict(DEFAULTS, enabled=True, seed_mode="Random per image", seed="847") | preset_values("Heavy")
        png = {LABELS[k]: v for k, v in values.items()}
        png["Krea SVE preset"] = "Light"  # Stale label must not apply the wrong recipe.
        restored = validate_options({key: RESTORERS[key](png) for key in KEYS})
        self.assertEqual(matching_preset(restored), "Heavy")
        self.assertEqual(restored["seed_mode"], "Fixed")
        self.assertEqual(restored["seed"], "847")

    def test_original_defaults_unchanged_and_descriptions_explain_modes(self):
        self.assertEqual(matching_preset(DEFAULTS), "Original defaults")
        self.assertIn("clean", preset_description("Early exploration"))
        self.assertIn("early conditioning unchanged", preset_description("Late variation"))
        self.assertIn("artifacts", preset_description("Chaos"))

    def test_ui_presets_are_not_generation_inputs_and_only_user_input_applies(self):
        with gr.Blocks(analytics_enabled=False) as ui:
            script = adapter.KreaSeedVariance()
            controls = script.ui(False)
        self.assertEqual([c.elem_id for c in controls[:len(KEYS)]], ["krea_sve_txt2img_"+key for key in KEYS])
        self.assertEqual([c.value for c in controls[:len(KEYS)]], list(DEFAULTS.values()))
        config = ui.get_config_file()
        for axis, keys in (("mode", MODE_KEYS), ("intensity", INTENSITY_KEYS)):
            picker = next(c for c in config["components"] if c["props"].get("elem_id") == "krea_sve_txt2img_"+axis)
            self.assertNotIn(picker["id"], [c._id for c in controls])
            self.assertTrue(ui.blocks[picker["id"]].do_not_save_to_config)
            handlers = [d for d in config["dependencies"] if any(t[0] == picker["id"] for t in d["targets"])]
            self.assertEqual(len(handlers), 1)
            self.assertEqual(handlers[0]["targets"], [(picker["id"], "input")])
            output_ids = [controls[KEYS.index(key)]._id for key in keys]
            if axis == "mode":
                output_ids.append(controls[-1]._id)  # Selecting a mode clears the custom range.
            self.assertEqual(handlers[0]["outputs"], output_ids)
        json.dumps(config)

    def test_every_mode_accepts_every_level_without_touching_enable_seed_logging(self):
        protected = dict(enabled=False, seed_mode="Fixed", seed=str(2**64-1), log=False)
        for mode in MODES:
            for intensity in INTENSITIES:
                with self.subTest(mode=mode, intensity=intensity):
                    patch = combined_values(mode, intensity)
                    values = validate_options(dict(DEFAULTS, **protected) | patch)
                    self.assertEqual(set(patch), set(PRESET_KEYS))
                    self.assertEqual({key: values[key] for key in protected}, protected)
                    self.assertEqual(matching_mode(values), mode)
                    self.assertEqual(matching_intensity(values), intensity)

    def test_mode_and_intensity_changes_preserve_other_axis_including_custom(self):
        values = dict(DEFAULTS) | combined_values("Early exploration", "Medium+")
        values.update(auto_strength_factor=1.37, randomize_percent=57)
        mode_update = dict(zip(MODE_KEYS, adapter.apply_mode("Late variation")))
        changed_mode = values | mode_update
        self.assertEqual({k: changed_mode[k] for k in INTENSITY_KEYS}, {k: values[k] for k in INTENSITY_KEYS})
        self.assertEqual(matching_mode(changed_mode), "Late variation")
        self.assertEqual(matching_intensity(changed_mode), CUSTOM)
        changed_mode["switch_percent"] = 73
        intensity_update = dict(zip(INTENSITY_KEYS, adapter.apply_intensity("Heavy+")))
        changed_intensity = changed_mode | intensity_update
        self.assertEqual({k: changed_intensity[k] for k in MODE_KEYS}, {k: changed_mode[k] for k in MODE_KEYS})
        self.assertEqual(matching_mode(changed_intensity), CUSTOM)
        self.assertEqual(matching_intensity(changed_intensity), "Heavy+")

    def test_favorite_and_old_modes_retain_exact_recipes(self):
        favorite = dict(auto_strength_factor=1.5, randomize_percent=50., window="All", switch_percent=25.,
                        distribution="gaussian", granularity="tokens", protect_from="beginning",
                        protect_percent=0., strength=20.)
        self.assertEqual(combined_values("Continuous variation", "Medium+"), favorite)
        for old, mode, intensity in (("Medium+", "Continuous variation", "Medium+"),
                ("Early exploration", "Early exploration", "Medium"),
                ("Late variation", "Late variation", "Light"),
                ("Protect prompt opening", "Protect prompt opening", "Medium"),
                ("Original defaults", "Standard variation", "Medium")):
            self.assertEqual(preset_values(old), combined_values(mode, intensity))
        self.assertEqual(mode_values("Original behavior"), mode_values("Standard variation"))

    def test_new_combination_png_values_override_all_helper_labels(self):
        values = dict(DEFAULTS, enabled=True) | combined_values("Early exploration", "Medium+")
        png = {LABELS[k]: str(v) for k, v in values.items()}
        png.update({"Krea SVE preset": "Light", "Krea SVE mode": "Late variation", "Krea SVE intensity": "Chaos+"})
        restored = validate_options({key: RESTORERS[key](png) for key in KEYS})
        self.assertEqual(restored, values)
        self.assertEqual(adapter.identify_presets(*(restored[k] for k in PRESET_KEYS))[:2],
                         ("Early exploration", "Medium+"))
        self.assertEqual(matching_preset(restored), "Early exploration / Medium+")

    def test_generation_metadata_describes_actual_axes(self):
        from types import SimpleNamespace
        selected = dict(DEFAULTS, enabled=True) | combined_values("Late variation", "Heavy+")
        p = SimpleNamespace(extra_generation_params={}, all_seeds=[123])
        adapter.KreaSeedVariance().process(p, *(selected[k] for k in KEYS))
        self.assertEqual(p.extra_generation_params["Krea SVE mode"], "Late variation")
        self.assertEqual(p.extra_generation_params["Krea SVE intensity"], "Heavy+")
        self.assertEqual(p.extra_generation_params["Krea SVE preset"], "Late variation / Heavy+")

    def test_retired_chaos_recipes_are_not_selectable_but_png_values_are_preserved(self):
        for name in ("Chaos", "Chaos+"):
            self.assertNotIn(name, INTENSITY_CHOICES)
            self.assertIsNone(intensity_values(name))
            old = dict(DEFAULTS, enabled=True) | preset_values(name)
            png = {LABELS[k]: v for k, v in old.items()}
            restored = validate_options({key: RESTORERS[key](png) for key in KEYS})
            self.assertEqual(restored, old)
            self.assertEqual(matching_mode(restored), "Continuous variation")
            self.assertEqual(matching_intensity(restored), CUSTOM)


if __name__ == "__main__": unittest.main()
