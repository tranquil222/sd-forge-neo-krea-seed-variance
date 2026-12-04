"""Layer rebalance invariants, backward compatibility, and callback integration."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_adapter import adapter, processing, conditioning, tensor, params
from krea_sve_core import (DEFAULTS, KEYS, LAYER_KEYS, LABELS, RESTORERS, LAYER_PRESETS,
                           balance_encoder_layers, validate_options, conditioning_noise,
                           ConditioningStabilizer)
from krea_sve_presets import combined_values


class LayerBalanceTests(unittest.TestCase):
    def options(self, **changes):
        return validate_options(dict(DEFAULTS, layer_enabled=True, layer_middle=1.25) | changes)

    def test_off_and_equal_positive_gains_return_original_tensor_exactly(self):
        x = tensor()
        self.assertIs(balance_encoder_layers(x, DEFAULTS), x)
        for gain in (.05, 1, 2):
            options = self.options(layer_shallow=gain, layer_middle=gain, layer_deep=gain)
            self.assertIs(balance_encoder_layers(x, options), x)

    def test_group_ratios_change_but_each_tokens_rms_is_preserved(self):
        x = torch.ones(3, 12, 32) * torch.tensor([1., 2., 7.]).view(3, 1, 1)
        y = balance_encoder_layers(x, self.options())
        torch.testing.assert_close(y[:, 4:8], y[:, :4]*1.25)
        torch.testing.assert_close(y[:, 8:], y[:, :4])
        torch.testing.assert_close(y.square().mean((1, 2)), x.square().mean((1, 2)))
        self.assertFalse(torch.equal(x, y))

    def test_nulls_protection_dtype_and_cache_preserved_without_rng_changes(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = tensor(8).to(dtype)
            x[3] = 0  # Interior null, not just trailing padding.
            x[-1] = 0
            before, rng = x.clone(), torch.get_rng_state().clone()
            for direction, protected in (("beginning", slice(0, 2)), ("end", slice(5, 7))):
                y = balance_encoder_layers(x, self.options(protect_percent=40, protect_from=direction))
                self.assertEqual(y.dtype, dtype)
                self.assertTrue(torch.equal(y[protected], x[protected]))
                self.assertEqual(y[[3, 7]].count_nonzero(), 0)
                torch.testing.assert_close(y.float().square().mean((1, 2)), x.float().square().mean((1, 2)),
                                           atol=.005, rtol=.005)
                self.assertTrue(torch.equal(x, before))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_zeroed_content_groups_and_empty_tokens_have_finite_fallback(self):
        x = torch.zeros(3, 12, 32)
        x[0, :4] = 1
        x[1, 4:8] = 1
        y = balance_encoder_layers(x, self.options(layer_shallow=0, layer_middle=1, layer_deep=0))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.equal(y, x))

    def test_invalid_values_are_rejected_and_disabled_zero_gains_are_ignored(self):
        for change in (dict(layer_shallow=-1), dict(layer_deep=2.1), dict(layer_middle=float('nan')),
                       dict(layer_shallow=0, layer_middle=0, layer_deep=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.options(**change)
        validate_options(dict(DEFAULTS, layer_shallow=0, layer_middle=0, layer_deep=0))

    def test_old_png_and_18_argument_calls_default_layer_balance_off(self):
        options = dict(DEFAULTS, enabled=True, fade_enabled=True, stabilization=50)
        p = processing()
        adapter.KreaSeedVariance().process(p, *(options[k] for k in KEYS[:18]))
        self.assertEqual(getattr(p, adapter.ATTR).options, options)
        old_png = {LABELS[k]: options[k] for k in KEYS[:18]}
        self.assertEqual(validate_options({k: RESTORERS[k](old_png) for k in KEYS}), options)

    def test_layer_presets_and_variance_recipes_have_separate_ownership(self):
        options = self.options()
        for mode in ("Early exploration", "Continuous variation", "Protect prompt opening"):
            updated = options | combined_values(mode, "Heavy+")
            self.assertEqual([updated[k] for k in LAYER_KEYS], [options[k] for k in LAYER_KEYS])
        for name, values in LAYER_PRESETS.items():
            self.assertEqual(adapter.apply_layer_preset(name), list(values))
            self.assertEqual(adapter.identify_layer_preset(True, *values)[0], name)
        self.assertIn("At least one", adapter.layer_description(True, 0, 0, 0))


class LayerIntegrationTests(unittest.TestCase):
    def start(self, emb, **changes):
        p = processing()
        options = validate_options(dict(DEFAULTS, enabled=True, log=False, window="All",
                                        layer_enabled=True, layer_middle=1.25) | changes)
        script = adapter.KreaSeedVariance()
        script.process(p, *(options[k] for k in KEYS))
        script.process_before_every_sampling(p, c=conditioning(emb))
        state = getattr(p, adapter.ATTR)
        self.assertTrue(state.active)
        return p, state, options, script

    def test_neutral_enabled_is_bit_exact_to_legacy_callback_across_dtypes(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            emb = tensor().to(dtype)
            a, _, _, _ = self.start(emb, layer_enabled=False, fade_enabled=True, stabilization=50)
            b, state, _, _ = self.start(emb, layer_shallow=2, layer_middle=2, layer_deep=2,
                                       fade_enabled=True, stabilization=50)
            self.assertFalse(state.balance_active)
            for sigma in (.9, .35, .01):
                ca, cb = params(a, emb[None], sigma=sigma), params(b, emb[None], sigma=sigma)
                adapter.on_cfg(ca)
                adapter.on_cfg(cb)
                self.assertTrue(torch.equal(ca.text_cond, cb.text_cond))

    def test_balance_alone_survives_noise_windows_and_zero_fade_without_repeated_drift(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            emb = tensor().to(dtype)
            for window in ("All", "Beginning", "Ending"):
                p, state, o, _ = self.start(emb, window=window, auto_strength_factor=0, strength=0,
                                           fade_enabled=True, fade_remaining=0)
                expected = balance_encoder_layers(emb, o)[None]
                for sigma in (.99, .5, .01, .5):
                    call = params(p, emb[None], sigma=sigma)
                    negative = call.text_uncond.clone()
                    adapter.on_cfg(call)
                    torch.testing.assert_close(call.text_cond, expected, atol=2e-7, rtol=1e-6)
                    self.assertTrue(torch.equal(call.text_uncond, negative))
                self.assertEqual(state.calls, 4)

    def test_noise_and_stabilization_use_balanced_clean_conditioning_and_compose(self):
        emb = tensor()
        p, state, o, _ = self.start(emb, stabilization=70, fade_enabled=True, fade_remaining=0)
        balanced = balance_encoder_layers(emb, o)
        noise, _ = conditioning_noise(balanced.reshape(1, 4, -1), o, 10)
        noise = noise.reshape_as(emb)
        self.assertTrue(torch.equal(state.schedules[0][0].cond, noise))
        expected = balanced + ConditioningStabilizer(balanced, noise).delta(.5, 70)
        call = params(p, emb[None]+2, sigma=.35)
        adapter.on_cfg(call)
        torch.testing.assert_close(call.text_cond, expected[None]+2, atol=2e-6, rtol=1e-5)

    def test_prompt_schedules_padding_and_hires_are_preserved(self):
        short, long = tensor(2), tensor(5)
        p, state, options, script = self.start(short, auto_strength_factor=0, strength=0)
        c = conditioning(short)
        c.batch[0][0].schedules[0].end_at_step = 1
        c.batch[0][0].schedules.append(NS(cond=long, end_at_step=1000))
        script.process_before_every_sampling(p, c=c)
        for step, emb in ((0, short), (2, long)):
            target = torch.zeros(1, 5, 12, 2560)
            target[0, :len(emb)] = emb
            call = params(p, target, step=step)
            adapter.on_cfg(call)
            expected = target.clone()
            expected[0, :len(emb)] = balance_encoder_layers(emb, options)
            torch.testing.assert_close(call.text_cond, expected)
        p.is_hr_pass = True
        call = params(p, long[None])
        before = call.text_cond
        adapter.on_cfg(call)
        self.assertIs(call.text_cond, before)


if __name__ == '__main__': unittest.main()
