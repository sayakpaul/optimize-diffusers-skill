"""Run with python -m unittest discover -s tests from the skill root."""

import math
import unittest
from unittest.mock import patch

import torch

from scripts import probe_sdpa


class TestSDPAProbe(unittest.TestCase):
    def setUp(self):
        # Batch > 1 exposes gaps between slices. Q and K/V have different lengths.
        generator = torch.Generator().manual_seed(17)
        self.q, self.k, self.v = [torch.randn(2, n, 3, 8, generator=generator).transpose(1, 2) for n in (17, 11, 11)]

    def test_layouts_and_prefixes(self):
        q = self.q[:, :, :15]
        reference = probe_sdpa.sdpa(self.q, self.k, self.v)[:, :, :15]
        for layout, packed in (("original", 0), ("pack_kv", 2), ("pack_qkv", 3)):
            with self.subTest(layout=layout), patch.object(probe_sdpa, "sdpa", wraps=probe_sdpa.sdpa) as call:
                out = probe_sdpa.attention(q, self.k, self.v, layout)
                torch.testing.assert_close(out, reference)
                tensors = call.call_args.args
                self.assertEqual(sum(t.is_contiguous() for t in tensors), packed)
                for x, y in zip(tensors, (q, self.k, self.v)):
                    self.assertTrue(torch.equal(x, y))

    def test_split_preserves_query_order_and_full_kv(self):
        expected = probe_sdpa.sdpa(self.q, self.k, self.v)
        with patch.object(probe_sdpa, "sdpa", wraps=probe_sdpa.sdpa) as call:
            actual = probe_sdpa.attention(self.q, self.k, self.v, "split_q", split_at=13)
        torch.testing.assert_close(actual, expected)
        self.assertEqual([c.args[0].size(2) for c in call.call_args_list], [13, 4])
        for c in call.call_args_list:
            self.assertIs(c.args[1], self.k)
            self.assertIs(c.args[2], self.v)

    def test_invalid_split(self):
        for split in (-1, 0, 15, 16, 1.5):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "split_at"):
                probe_sdpa.probe(self.q, self.k, self.v, [16, 15], split_at=split)

    @patch.object(torch.cuda, "synchronize")
    @patch.object(torch.cuda, "Event")
    @patch.object(probe_sdpa, "attention")
    def test_timing_keeps_kv_fixed_and_excludes_warmups(self, attention, event, sync):
        cases = [(n, layout) for n in (15, 16) for layout in probe_sdpa.LAYOUTS]
        events = probe_sdpa.time_cases(self.q, self.k, self.v, cases, warmups=1, runs=2, split_at=None)
        self.assertEqual(list(events), cases)
        self.assertTrue(all(len(events[case]) == 2 for case in cases))
        observed = []
        for call in attention.call_args_list:
            q, k, v, layout, _ = call.args
            self.assertIs(k, self.k)
            self.assertIs(v, self.v)
            self.assertEqual(q.data_ptr(), self.q.data_ptr())
            self.assertEqual(q.stride(), self.q.stride())
            observed.append((q.size(2), layout))
        self.assertEqual(observed, cases[-1:] + cases[:-1] + cases + cases[1:] + cases[:1])

    def test_error(self):
        a = torch.tensor([1, 2, 3, 4], dtype=torch.bfloat16)
        self.assertEqual(probe_sdpa.error(a, a + 1), dict(changed=4, max_abs=1, mean_abs=1))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            probe_sdpa.error(a, a * float("inf"))

    def test_invalid_inputs(self):
        for lengths in ([], [0], [18], [8, 8], [1.5]):
            with self.subTest(lengths=lengths), self.assertRaisesRegex(ValueError, "query lengths"):
                probe_sdpa.probe(self.q, self.k, self.v, lengths)
        for v in (self.v[0], self.v[:, :1], self.v[:, :, :-1], self.v.double()):
            with self.assertRaises(ValueError):
                probe_sdpa.probe(self.q, self.k, v, [15])
        with self.assertRaisesRegex(ValueError, "positive"):
            probe_sdpa.probe(self.q, self.k, self.v, [15], runs=0)
        with self.assertRaisesRegex(ValueError, "CUDA or ROCm"):
            probe_sdpa.probe(self.q, self.k, self.v, [15])

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA or ROCm")
    def test_gpu(self):
        q, k, v = (x.cuda() for x in (self.q, self.k, self.v))
        result = probe_sdpa.probe(q, k, v, [16, 15], split_at=13, warmups=1, runs=2)
        self.assertEqual(result["inputs"][0]["stride"], list(q.stride()))
        self.assertEqual(result["split_at"], 13)
        rows = result["rows"]
        self.assertEqual(
            [(r["queries"], r["layout"]) for r in rows],
            [(n, name) for n in (15, 16) for name in (*probe_sdpa.LAYOUTS, "split_q")],
        )
        for row in rows:
            self.assertEqual(len(row["samples_ms"]), 2)
            self.assertTrue(all(math.isfinite(t) and t >= 0 for t in row["samples_ms"]))
            self.assertLess(row["vs_original"]["max_abs"], 0.01)
            self.assertLess(row["vs_shortest_prefix"]["max_abs"], 0.01)
            self.assertNotIn("aten_attention_ops", row)
