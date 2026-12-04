"""Numerical, replay and callback invariants for optional refinements (CPU only)."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_adapter import adapter, processing, conditioning, tensor, params
from krea_sve_core import (DEFAULTS, KEYS, REFINEMENT_KEYS, LABELS, RESTORERS,
                           validate_options, fading_weight, ConditioningStabilizer)
from krea_sve_presets import combined_values


class FadeTests(unittest.TestCase):
    def test_off_and_100_percent_remaining_do_not_touch_legacy_timing(self):
        def forbidden(_): self.fail("Inactive fading must not inspect the schedule")
        self.assertEqual(fading_weight(DEFAULTS, .4, forbidden), 1)
        self.assertEqual(fading_weight(dict(DEFAULTS, fade_enabled=True, fade_remaining=100), .4, forbidden), 1)

    def test_endpoints_midpoint_bounds_and_monotonicity_for_shifted_models(self):
        options = dict(DEFAULTS, fade_enabled=True)
        for shift in (1, 3, .5):
            def mapping(p):
                t = 1-p
                return shift*t / (1+(shift-1)*t)
            weights = [fading_weight(options, mapping(p/100), mapping) for p in range(101)]
            self.assertTrue(all(.25 <= w <= 1 for w in weights))
            self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])))
            self.assertEqual(weights[:41], [1]*41)
            self.assertEqual(weights[90:], [.25]*11)
            self.assertAlmostEqual(weights[65], .625, places=6)

    def test_zero_floor_and_nonmonotonic_sampler_substeps_are_stateless(self):
        o = dict(DEFAULTS, fade_enabled=True, fade_start=0, fade_end=100, fade_remaining=0)
        mapping = lambda p: 1-p
        values = [fading_weight(o, sigma, mapping) for sigma in (1, .5, .2, .5, 0)]
        self.assertEqual(values[0], 1)
        self.assertEqual(values[-1], 0)
        self.assertEqual(values[1], values[3])
        self.assertAlmostEqual(values[1], .5, places=6)

    def test_invalid_active_ranges_and_nonfinite_values_rejected(self):
        for changes in (dict(fade_start=90, fade_end=40), dict(fade_start=40, fade_end=40),
                        dict(fade_end=float('nan')), dict(stabilization=101), dict(fade_remaining=-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_options(dict(DEFAULTS, fade_enabled=True, **changes))
        # Inactive stale range values cannot disable an otherwise valid old recipe.
        validate_options(dict(DEFAULTS, fade_start=90, fade_end=40))


class StabilizationTests(unittest.TestCase):
    def sample(self, dtype=torch.float32):
        gen = torch.Generator().manual_seed(581)
        x = torch.randn(5, 12, 256, generator=gen) * torch.arange(1, 13).view(1, 12, 1) + 4
        n = torch.randn(x.shape, generator=gen) * 15
        n[0] = 0  # A protected token.
        n[2, :, ::3] = 0  # Individual unselected features.
        x[-1], n[-1] = 0, 0  # Padding.
        return x.to(dtype), n.to(dtype)

    def test_full_stabilization_restores_affected_moments_at_each_fade_amplitude(self):
        x, n = self.sample()
        stable = ConditioningStabilizer(x, n)
        for weight in (1, .65, .1):
            result = x + stable.delta(weight, 100)
            for token in (1, 2, 3):
                for layer in range(12):
                    selected = n[token, layer].ne(0)
                    before, after = x[token, layer, selected], result[token, layer, selected]
                    torch.testing.assert_close(after.mean(), before.mean(), atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(after.std(correction=0), before.std(correction=0), atol=2e-5, rtol=2e-5)

    def test_protected_unselected_and_padding_unchanged_across_dtypes(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x, n = self.sample(dtype)
            original = x.clone()
            stable = ConditioningStabilizer(x, n)
            for amount in (0, 50, 100):
                delta = stable.delta(.625, amount)
                self.assertTrue(torch.isfinite(delta).all())
                self.assertEqual(delta.dtype, dtype)
                self.assertEqual(delta[n == 0].count_nonzero(), 0)
                self.assertTrue(torch.equal(x, original))

    def test_zero_is_exact_identity_and_partial_stabilization_is_a_blend(self):
        x, n = self.sample()
        stable = ConditioningStabilizer(x, n)
        self.assertIs(stable.delta(1, 0), n)
        self.assertEqual(stable.delta(0, 100).count_nonzero(), 0)
        torch.testing.assert_close(stable.delta(.7, 50), (stable.delta(.7, 0)+stable.delta(.7, 100))*.5,
                                   atol=5e-6, rtol=2e-5)

    def test_constant_empty_singleton_and_collapsed_statistics_are_finite(self):
        for x, n in ((torch.ones(2, 12, 4), torch.ones(2, 12, 4)*9),
                     (torch.zeros(2, 12, 4), torch.zeros(2, 12, 4)),
                     (torch.ones(2, 12, 1), torch.ones(2, 12, 1)),
                     (torch.arange(4.).expand(2, 12, 4), -torch.arange(4.).expand(2, 12, 4))):
            delta = ConditioningStabilizer(x, n).delta(1, 100)
            self.assertTrue(torch.isfinite(delta).all())
            self.assertEqual(delta.count_nonzero(), 0)

    def test_no_rng_consumption(self):
        x, n = self.sample()
        before = torch.get_rng_state().clone()
        stable = ConditioningStabilizer(x, n)
        stable.delta(.5, 50)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


class RefinementIntegrationTests(unittest.TestCase):
    def start(self, p, emb, **changes):
        script = adapter.KreaSeedVariance()
        options = dict(DEFAULTS, enabled=True, log=False, window="All") | changes
        script.process(p, *(options[k] for k in KEYS))
        script.process_before_every_sampling(p, c=conditioning(emb))
        return script, getattr(p, adapter.ATTR)

    def test_fading_scales_same_delta_and_zero_floor_leaves_callback_untouched(self):
        p, emb = processing(), tensor()
        _, state = self.start(p, emb, fade_enabled=True, fade_remaining=0)
        early = params(p, emb[None], sigma=.9)
        middle = params(p, emb[None], sigma=.35, step=123)
        late = params(p, emb[None], sigma=.05)
        before = late.text_cond
        for call in (early, middle, late): adapter.on_cfg(call)
        torch.testing.assert_close(middle.text_cond-emb[None], (early.text_cond-emb[None])*.5, atol=2e-6, rtol=1e-4)
        self.assertIs(late.text_cond, before)
        self.assertEqual(state.calls, 2)

    def test_fade_and_stabilization_compose_with_other_callbacks_and_keep_negative(self):
        p, emb = processing(), tensor()
        _, state = self.start(p, emb, fade_enabled=True, stabilization=80)
        a = params(p, emb[None], sigma=.35)
        b = params(p, emb[None]+2, sigma=.35, step=99)
        negative = a.text_uncond.clone()
        adapter.on_cfg(a)
        adapter.on_cfg(b)
        torch.testing.assert_close(b.text_cond, a.text_cond+2)
        self.assertTrue(torch.equal(a.text_uncond, negative))
        self.assertIsNotNone(state.schedules[0][0].stabilizer)

    def test_beginning_and_ending_windows_still_gate_fading(self):
        emb = tensor()
        for window, sigma in (("Beginning", .01), ("Ending", .99)):
            p = processing()
            self.start(p, emb, window=window, fade_enabled=True, stabilization=50)
            call = params(p, emb[None], sigma=sigma)
            before = call.text_cond
            adapter.on_cfg(call)
            self.assertIs(before, call.text_cond)

    def test_old_13_argument_calls_and_old_pngs_keep_refinements_off(self):
        options = dict(DEFAULTS, enabled=True) | combined_values("Continuous variation", "Medium+")
        p = processing()
        adapter.KreaSeedVariance().process(p, *(options[k] for k in KEYS[:13]))
        state = getattr(p, adapter.ATTR)
        for key in REFINEMENT_KEYS: self.assertEqual(state.options[key], DEFAULTS[key])
        old_png = {LABELS[k]: options[k] for k in KEYS[:13]}
        restored = validate_options({k: RESTORERS[k](old_png) for k in KEYS})
        self.assertEqual(restored, options)

    def test_new_controls_png_restore_and_presets_do_not_reset_them(self):
        controls = dict(fade_enabled=True, fade_start=35., fade_end=85., fade_remaining=30., stabilization=55.)
        options = dict(DEFAULTS, **controls)
        for mode, level in (("Early exploration", "Heavy"), ("Continuous variation", "Medium+")):
            changed = options | combined_values(mode, level)
            self.assertEqual({key: changed[key] for key in controls}, controls)
        saved = {LABELS[k]: str(v) for k, v in options.items()}
        self.assertEqual(validate_options({k: RESTORERS[k](saved) for k in KEYS}), options)


if __name__ == '__main__': unittest.main()
