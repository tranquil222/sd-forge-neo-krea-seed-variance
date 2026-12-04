"""Phrase protection, including the installed Forge parser and Krea tokenizer."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_adapter import adapter, processing, params
from krea_sve_core import DEFAULTS, KEYS
from krea_sve_keep import split_markup


class MarkupTests(unittest.TestCase):
    def test_only_tags_removed_nested_adjacent_empty_and_line_breaks(self):
        self.assertEqual(split_markup("a<keep>b<keep>c</keep></keep><keep></keep>\n<keep>d</keep>."),
                         ("abc\nd.", ((1, 3), (4, 5))))
        for prompt in ("a <keep>b", "a </keep>b"):
            with self.assertRaises(ValueError):
                split_markup(prompt)


plugin = Path(__file__).resolve().parents[1]
forge = Path(os.environ.get("FORGE_ROOT", plugin.parent.parent))
vocab = forge / "backend/huggingface/krea/Krea-2-Raw/tokenizer"


@unittest.skipUnless(vocab.is_dir(), "set FORGE_ROOT to an installed Forge Neo")
class ForgeKeepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(forge))
        from modules import prompt_parser
        from backend.text_processing.krea2_engine import Qwen3VL4BEngine
        from backend.text_processing._comfy import SDTokenizer
        from transformers import Qwen2Tokenizer
        cls.parser = prompt_parser
        cls.tok = Qwen2Tokenizer.from_pretrained(vocab, local_files_only=True)
        # Real wrapping, slicing and tokenizer; only the heavy encoder forward is
        # replaced. Each row carries its token ID so expected locations are independent.
        def encode(chunks):
            ids = torch.tensor([item[0] for item in chunks[0]], dtype=torch.float32)
            return (ids.view(1, 1, -1, 1).expand(1, 12, -1, 2560),)
        with patch("backend.text_processing.krea2_engine.SDClipModel",
                   return_value=NS(encode_token_weights=encode)):
            cls.engine = Qwen3VL4BEngine(None, cls.tok)
        assert isinstance(cls.engine.tokenizer, SDTokenizer)

    def prepare(self, marked, **changes):
        p = processing([11] * len(marked), len(marked))
        p.firstpass_steps = 10
        p.all_prompts = list(marked)
        p.prompts = list(marked)
        p.hr_prompts = list(marked)
        p.negative_prompts = ["rain"] * len(marked)
        p.sd_model.text_processing_engine_qwen = self.engine
        p.sd_model.get_learned_conditioning = self.engine
        script = adapter.KreaSeedVariance()
        opts = dict(DEFAULTS, enabled=True, log=False, randomize_percent=100, window="All")
        opts.update(changes)
        script.process(p, *(opts[k] for k in KEYS))
        script.process_batch(p)
        cond = self.parser.get_multicond_learned_conditioning(p.sd_model, p.prompts, p.firstpass_steps)
        script.process_before_every_sampling(p, c=cond)
        self.assertEqual(p.all_prompts, marked)
        self.assertEqual(p.prompts, p.hr_prompts)
        self.assertEqual(p.negative_prompts, ["rain"] * len(marked))
        return p, cond, getattr(p, adapter.ATTR)

    def test_same_cached_prompt_two_different_lamps_all_modes(self):
        marked = ["A <keep>street lamp</keep> in front, street lamp with fog and rain on the top left of the image",
                  "A street lamp in front, <keep>street lamp with fog and rain on the top left of the image</keep>"]
        for granularity in ("values", "tokens"):
            p, cond, state = self.prepare(marked, granularity=granularity, stabilization=80,
                                          layer_enabled=True, layer_shallow=1.5)
            self.assertTrue(state.active, p.extra_generation_params)
            self.assertEqual(p.prompts, ["A street lamp in front, street lamp with fog and rain on the top left of the image"] * 2)
            emb = cond.batch[0][0].schedules[0].cond
            self.assertIs(emb, cond.batch[1][0].schedules[0].cond)
            ids = emb[:, 0, 0].tolist()
            starts = [i for i, token in enumerate(ids) if token == self.tok(" street")["input_ids"][0]]
            self.assertEqual(len(starts), 2)
            first, last = starts
            end = ids.index(self.tok.convert_tokens_to_ids("<|im_end|>"))
            batch = emb.unsqueeze(0).expand(2, -1, -1, -1).clone()
            call = params(p, batch)
            adapter.on_cfg(call)
            untouched = (call.text_cond == batch).all(dim=-1).all(dim=-1)
            self.assertEqual(untouched[0].nonzero().flatten().tolist(), list(range(first, first+2)))
            self.assertEqual(untouched[1].nonzero().flatten().tolist(), list(range(last, end)))

    def test_branches_weights_schedules_unicode_and_disabled(self):
        marked = [r"a [<keep>lamp</keep>:<keep>fog</keep>:5] AND <keep>rain 🌧️</keep>:0.7"]
        p, cond, state = self.prepare(marked)
        self.assertTrue(state.active, p.extra_generation_params)
        self.assertEqual(cond.batch[0][1].weight, .7)
        self.assertEqual([s.end_at_step for s in state.schedules[0]], [5, 10])
        for entry in state.schedules[0]:
            self.assertEqual(entry.cond.abs().sum(dim=(1, 2)).eq(0).nonzero().flatten().tolist(), [1])
        emoji = state.schedules[1][0].cond
        before_suffix = cond.batch[0][1].schedules[0].cond[:,0,0].tolist().index(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.assertGreater(before_suffix, 1)
        self.assertFalse(emoji[:before_suffix].any())
        self.assertTrue(emoji[before_suffix:].any())
        p, _, state = self.prepare(marked, enabled=False)
        self.assertFalse(state.active)
        self.assertEqual(p.prompts, ["a [lamp:fog:5] AND rain 🌧️:0.7"])

    def test_existing_percentage_and_marked_phrase_leave_other_noise_unchanged(self):
        text = "photo of fog, rain and lamplight"
        p, cond, state = self.prepare([text], protect_from="beginning", protect_percent=20)
        _, _, marked = self.prepare([text.replace("lamplight", "lamp<keep>light</keep>")],
                                    protect_from="beginning", protect_percent=20)
        base = state.schedules[0][0].cond
        delta = marked.schedules[0][0].cond
        ids = cond.batch[0][0].schedules[0].cond[:, 0, 0].tolist()
        end = ids.index(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.assertFalse(delta[0].any())
        self.assertFalse(delta[end-1].any())
        self.assertTrue(base[end-1].any())
        torch.testing.assert_close(base[:end-2], delta[:end-2], rtol=0, atol=0)
        torch.testing.assert_close(base[end:], delta[end:], rtol=0, atol=0)
