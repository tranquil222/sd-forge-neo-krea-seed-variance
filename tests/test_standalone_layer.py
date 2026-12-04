"""Independent layer control, exact composition, metadata and UI ownership."""
import json
import unittest
from unittest.mock import patch

import gradio as gr
import torch

from test_adapter import adapter, processing, conditioning, tensor, params
from krea_sve_core import DEFAULTS, KEYS, RESTORERS, balance_encoder_layers, conditioning_noise, ConditioningStabilizer

panel = adapter.standalone


class StandaloneLayerTests(unittest.TestCase):
    def start(self, emb, variance=None, independent=None):
        p = processing()
        script = adapter.KreaSeedVariance()
        variance = DEFAULTS | dict(log=False) | (variance or {})
        independent = panel.DEFAULT_VALUES | dict(standalone_enabled=True, standalone_shallow=1.4) | (independent or {})
        script.process(p, *[variance[k] for k in KEYS], *[independent[k] for k in panel.KEYS])
        script.process_before_every_sampling(p, c=conditioning(emb))
        return p, script, getattr(p, adapter.ATTR)

    def test_independent_without_noise_rng_or_disabled_variance_validation(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            emb = tensor().to(dtype)
            before = emb.clone()
            random_state = torch.get_rng_state()
            with patch.object(adapter, 'conditioning_noise', side_effect=AssertionError('Noise must not run')):
                p, script, state = self.start(emb, dict(seed='not a seed', fade_enabled=True, fade_start=90, fade_end=10))
                expected = balance_encoder_layers(emb, state.layer_options)[None]
                for sigma in (.95, .5, .01, .5):
                    call = params(p, emb[None], sigma=sigma)
                    negative = call.text_uncond.clone()
                    adapter.on_cfg(call)
                    torch.testing.assert_close(call.text_cond, expected)
                    self.assertTrue(torch.equal(call.text_uncond, negative))
                self.assertEqual(state.calls, 4)
                p.is_hr_pass = True
                call = params(p, emb[None])
                original = call.text_cond
                adapter.on_cfg(call)
                self.assertIs(call.text_cond, original)
            self.assertTrue(torch.equal(before, emb))
            self.assertTrue(torch.equal(random_state, torch.get_rng_state()))
            self.assertIs(p.extra_generation_params['Krea SVE'], False)
            self.assertEqual(p.extra_generation_params['Krea Layer Balance status'], 'Applied (main pass)')

    def test_external_and_embedded_never_stack_and_noise_pipeline_is_identical(self):
        emb = tensor()
        variance = dict(enabled=True, window='All', fade_enabled=True, stabilization=65,
                        layer_enabled=True, layer_shallow=1.4, layer_middle=1, layer_deep=1)
        old, _, _ = self.start(emb, variance, dict(standalone_enabled=False))
        new, _, _ = self.start(emb, variance | dict(layer_shallow=0, layer_middle=0, layer_deep=0))
        for sigma in (.95, .5, .01):
            a, b = params(old, emb[None], sigma=sigma), params(new, emb[None], sigma=sigma)
            adapter.on_cfg(a)
            adapter.on_cfg(b)
            self.assertTrue(torch.equal(a.text_cond, b.text_cond))
        self.assertTrue(new.extra_generation_params['Krea SVE layer balance'])
        self.assertEqual(new.extra_generation_params['Krea SVE layer shallow'], 0)
        self.assertEqual(new.extra_generation_params['Krea Layer Balance shallow'], 1.4)

    def test_layer_protection_and_noise_protection_are_independent(self):
        emb = tensor(5)
        p, _, state = self.start(emb, dict(enabled=True, window='All', protect_from='end', protect_percent=40, stabilization=65),
            dict(standalone_protect_from='beginning', standalone_protect_percent=40))
        balanced = balance_encoder_layers(emb, state.layer_options)
        self.assertTrue(torch.equal(balanced[:2], emb[:2]))
        self.assertFalse(torch.equal(balanced[-2:], emb[-2:]))
        noise, _ = conditioning_noise(balanced.reshape(1, 5, -1), state.options, 10)
        noise = noise.reshape_as(emb)
        self.assertEqual(noise[-2:].count_nonzero(), 0)
        call = params(p, emb[None])
        adapter.on_cfg(call)
        expected = balanced + ConditioningStabilizer(balanced, noise).delta(1, 65)
        torch.testing.assert_close(call.text_cond, expected[None])

    def test_neutral_is_exact_identity_and_off_keeps_existing_embedded_controls(self):
        emb = tensor()
        p, _, state = self.start(emb, independent=dict(standalone_shallow=1))
        call = params(p, emb[None])
        original = call.text_cond
        adapter.on_cfg(call)
        self.assertIs(call.text_cond, original)
        self.assertFalse(state.active)
        self.assertEqual(p.extra_generation_params['Krea Layer Balance status'], 'Neutral; no change')
        p, _, state = self.start(emb, dict(enabled=True, auto_strength_factor=0, strength=0, layer_enabled=True, layer_deep=1.25),
                                 dict(standalone_enabled=False))
        call = params(p, emb[None])
        adapter.on_cfg(call)
        torch.testing.assert_close(call.text_cond, balance_encoder_layers(emb, state.options)[None])

    def test_metadata_roundtrip_and_old_images_disable_independent_panel(self):
        emb = tensor()
        p, _, state = self.start(emb, independent=dict(standalone_protect_from='end', standalone_protect_percent=25))
        saved = {key: str(value) for key, value in p.extra_generation_params.items()}
        noise = {k: RESTORERS[k](saved) for k in KEYS}
        own = {k: panel.RESTORERS[k](saved) for k in panel.KEYS}
        self.assertFalse(noise['enabled'])
        self.assertEqual(panel.layer_options(own), state.layer_options)
        p2, _, _ = self.start(emb, noise, own)
        a, b = params(p, emb[None]), params(p2, emb[None])
        adapter.on_cfg(a)
        adapter.on_cfg(b)
        self.assertTrue(torch.equal(a.text_cond, b.text_cond))
        self.assertEqual({k: panel.RESTORERS[k]({'Krea SVE':True}) for k in panel.KEYS}, panel.DEFAULT_VALUES)

    def test_new_ui_is_sibling_not_nested_and_recipes_only_own_new_controls(self):
        script = adapter.KreaSeedVariance()
        with gr.Blocks(analytics_enabled=False) as ui:
            controls = script.ui(False)
        config = ui.get_config_file()
        by_name = {c['props'].get('elem_id'):c for c in config['components']}
        old_id = by_name['krea_sve_txt2img_panel']['id']
        new_id = by_name['krea_layer_balance_txt2img_panel']['id']
        def parent(node, target):
            if any(c['id']==target for c in node.get('children',[])): return node['id']
            return next((result for c in node.get('children',[]) if (result:=parent(c,target)) is not None), None)
        self.assertEqual(parent(config['layout'], old_id), parent(config['layout'], new_id))
        old_controls = {c._id for c in controls[:len(KEYS)]}
        for name,event in [('preset','input'),('reset','click')]:
            component = by_name['krea_layer_balance_txt2img_'+name]
            deps = [d for d in config['dependencies'] if (component['id'],event) in d['targets']]
            self.assertEqual(len(deps),1)
            self.assertFalse(old_controls.intersection(deps[0]['outputs']))
        reset_dep=next(d for d in config['dependencies'] if (by_name['krea_layer_balance_txt2img_reset']['id'],'click') in d['targets'])
        self.assertEqual(ui.fns[reset_dep['id']].fn(), [1.,1.,1.,'beginning',0.])
        json.dumps(config)


if __name__ == '__main__': unittest.main()
