"""Timing boundaries, legacy replay, API compatibility and real callback gating."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import gradio as gr
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_adapter import adapter, processing, conditioning, tensor, params
from krea_sve_core import DEFAULTS, KEYS, window_active, fading_weight, balance_encoder_layers
from krea_sve_timing import (RANGE_KEY, RANGE_LABEL, active_noise_range, noise_window_active,
                             normalize_range, parse_range, restore_range, range_state)
from krea_sve_presets import (combined_values, matching_mode, matching_preset,
                              matching_intensity, settings_description, CUSTOM, MODE_KEYS)


class NoiseRangeTests(unittest.TestCase):
    def test_legacy_ranges_are_exact_at_boundaries_and_substeps(self):
        for shift in (.5, 1, 3):
            def mapping(p):
                t = 1-p
                return shift*t / (1+(shift-1)*t)
            for window in ('Beginning', 'Ending', 'All'):
                for switch in (1, 25, 60.125, 99):
                    old = dict(DEFAULTS, window=window, switch_percent=switch)
                    start, stop = active_noise_range(old)
                    explicit = dict(old, noise_range=f'{start}:{stop}')
                    boundary = mapping(switch/100)
                    sigmas = [1.1, 1, boundary+1e-8, boundary, boundary-1e-8, .01, 0, -.01, .8]
                    for sigma in sigmas:
                        expected = window_active(window, sigma, boundary)
                        self.assertEqual(noise_window_active(old, sigma, mapping), expected)
                        self.assertEqual(noise_window_active(explicit, sigma, mapping), expected)

    def test_middle_range_includes_start_excludes_stop_and_revisits_substeps(self):
        options = dict(DEFAULTS, noise_range='20:60')
        mapping = lambda p: 1-p
        sigmas = [.9, .8, .7, .4, .39, .7, .1]
        self.assertEqual([noise_window_active(options, s, mapping) for s in sigmas],
                         [False, True, True, False, False, True, False])

    def test_invalid_ranges_rejected_and_fractional_values_preserved(self):
        for value in ('20:20', '60:20', '-1:60', '0:101', 'nan:50', '20:inf', '20', 'a:b', '1:2:3'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_range(value)
        precise = '20.123456789:60.987654321'
        self.assertEqual(parse_range(normalize_range(precise)), parse_range(precise))
        self.assertEqual(normalize_range(None), '')
        self.assertEqual(normalize_range(''), '')
        self.assertEqual(restore_range({}), '')
        self.assertEqual(restore_range({RANGE_LABEL: precise}), precise)

    def test_explicit_range_matches_modes_by_actual_timing_and_keeps_intensity(self):
        values = dict(DEFAULTS) | combined_values('Standard variation', 'Medium+')
        values[RANGE_KEY] = '20:60'
        self.assertEqual(matching_mode(values), CUSTOM)
        self.assertEqual(matching_intensity(values), 'Medium+')
        self.assertEqual(matching_preset(values), CUSTOM)
        self.assertIn('20–60% progress', settings_description(values))
        values[RANGE_KEY] = '0:25'
        self.assertEqual(matching_mode(values), 'Standard variation')
        self.assertEqual(adapter.apply_mode_with_range('Late variation')[-1], '')
        self.assertEqual(len(adapter.apply_mode_with_range('Late variation')), len(MODE_KEYS)+1)
        self.assertEqual(adapter.reset_effect_settings()[-1], '')
        self.assertTrue(all('value' not in item for item in adapter.apply_mode_with_range(CUSTOM)))

    def start(self, range_value, **changes):
        selected = dict(DEFAULTS, enabled=True, log=False) | changes
        p = processing()
        script = adapter.KreaSeedVariance()
        emb = tensor()
        script.process(p, *(selected[k] for k in KEYS), *adapter.standalone.DEFAULT_VALUES.values(), range_value)
        script.process_before_every_sampling(p, c=conditioning(emb))
        return p, emb, getattr(p, adapter.ATTR)

    def test_callback_applies_only_in_range_without_mutating_cache_or_negative(self):
        with redirect_stdout(io.StringIO()):
            p, emb, state = self.start('20:60')
        before = emb.clone()
        for sigma, expected in ((.9, False), (.7, True), (.3, False), (.7, True)):
            call = params(p, emb[None], sigma, step=999)
            negative = call.text_uncond.clone()
            adapter.on_cfg(call)
            self.assertEqual(not torch.equal(call.text_cond, emb[None]), expected)
            self.assertTrue(torch.equal(call.text_uncond, negative))
        self.assertTrue(torch.equal(emb, before))
        self.assertEqual(state.calls, 2)
        self.assertEqual(parse_range(p.extra_generation_params[RANGE_LABEL]), (20, 60))

    def test_fade_and_layer_balance_are_independent_of_noise_gate(self):
        with redirect_stdout(io.StringIO()):
            p, emb, state = self.start('20:60', fade_enabled=True, fade_start=20, fade_end=60,
                fade_remaining=25, layer_enabled=True, layer_shallow=1.25)
        balanced = balance_encoder_layers(emb, state.options)
        entry = state.schedules[0][0]
        for sigma in (.9, .6, .3):
            call = params(p, emb[None], sigma)
            adapter.on_cfg(call)
            weight = fading_weight(state.options, float(call.sigma[0]), lambda p: 1-p) if sigma == .6 else 0
            expected = balanced.float() + entry.cond.float()*weight
            torch.testing.assert_close(call.text_cond[0], expected, atol=2e-6, rtol=2e-6)

    def test_old_argument_counts_and_invalid_range_skip(self):
        script = adapter.KreaSeedVariance()
        for count in (13, 18, 22, 28):
            p = processing()
            values = list(dict(DEFAULTS, enabled=True, log=False).values()) + list(adapter.standalone.DEFAULT_VALUES.values())
            script.process(p, *values[:count])
            self.assertEqual(active_noise_range(getattr(p, adapter.ATTR).options), (0, 25))
        with redirect_stdout(io.StringIO()), patch.object(adapter.gr, 'Warning'):
            p, _, state = self.start('60:20')
        self.assertIsNone(state.options)
        self.assertIn('Start < Stop', p.extra_generation_params['Krea SVE status'])

    def test_ui_hides_legacy_timing_and_appends_atomic_field_for_queue_replay(self):
        with gr.Blocks(analytics_enabled=False) as ui:
            script = adapter.KreaSeedVariance()
            controls = script.ui(False)
        config = ui.get_config_file()
        hidden_rows = [c['id'] for c in config['components'] if c['type']=='row' and c['props'].get('visible') is False]
        # Rows can contain auto-created form wrappers; inspect descendants below.
        def below(node, parents, hidden=False):
            hidden = hidden or node['id'] in parents
            return ([node['id']] if hidden else []) + sum((below(c, parents, hidden) for c in node.get('children', [])), [])
        hidden_ids = below(config['layout'], hidden_rows)
        self.assertIn(controls[KEYS.index('window')]._id, hidden_ids)
        self.assertIn(controls[KEYS.index('switch_percent')]._id, hidden_ids)
        self.assertEqual(controls[-1].elem_id, 'krea_sve_txt2img_noise_range')
        self.assertEqual(controls[-1].value, '')
        self.assertEqual(script.paste_field_names[-1], RANGE_LABEL)
        self.assertEqual(script.infotext_fields[-1][1]({}), '')
        state = range_state('Ending', 65, '')
        self.assertIn('data-start="65.0"', state)
        self.assertIn('data-stop="100.0"', state)


if __name__ == '__main__': unittest.main()
