"""Run with python -m unittest discover -s tests from the skill root."""

import json
import math
import unittest
from unittest.mock import patch

import torch

from scripts import probe_linear as p


class TestLinearProbe(unittest.TestCase):
    def setUp(self):
        # The input has both a batch gap and a non-unit feature stride.
        self.x = torch.arange(2 * 5 * 16, dtype=torch.float32).view(2, 5, 16)[:, :3, ::2]
        self.w = torch.arange(8 * 4, dtype=torch.float32).view(8, 4).t()
        self.bias = torch.arange(4, dtype=torch.float32)

    def test_layouts_preserve_values_and_original(self):
        variants = dict(p.layouts(self.x, [0, 4]))
        self.assertIs(variants[None], self.x)
        self.assertEqual(variants[None].stride(), (80, 16, 2))
        self.assertEqual(variants[0].stride(), (24, 8, 1))
        self.assertEqual(variants[4].stride(), (36, 12, 1))
        for gap in (0, 4):
            self.assertTrue(torch.equal(variants[gap], self.x))
            self.assertNotEqual(variants[gap].data_ptr(), self.x.data_ptr())
        self.assertEqual(list(dict(p.layouts(self.x.contiguous(), [0, 4]))), [None, 4])

    def test_repack_input_each_time_with_prepared_weight(self):
        weight = p.copy_rows(self.w, 4)
        with patch.object(p, "copy_rows", wraps=p.copy_rows) as copy:
            for x in (self.x, self.x + 1):
                output = p.copy_then_linear(x, 4, weight, self.bias)
                self.assertTrue(torch.equal(output, p.linear(x, self.w, self.bias)))
                self.assertIs(copy.call_args.args[0], x)
            self.assertEqual(copy.call_count, 2)

    @patch.object(torch.cuda, "synchronize")
    @patch.object(torch.cuda, "Event")
    def test_reverse_and_rotate_excluding_warmups(self, event, sync):
        event.return_value.elapsed_time.return_value = 1.0
        seen = []
        calls = {"a": lambda: seen.append("a"), "b": lambda: seen.append("b")}
        results = p.measure(calls, warmups=1, runs=2, reverse=True)
        self.assertEqual(seen, list("abbaab"))
        for key in calls:
            self.assertEqual(results[key], dict(median_ms=1.0, samples_ms=[1.0, 1.0]))

    def test_invalid_inputs(self):
        for gaps in ([], [1, 1], [-1], [0.5], [False]):
            with self.subTest(gaps=gaps), self.assertRaisesRegex(ValueError, "gaps"):
                p.probe(self.x, self.w, gaps=gaps)
        for args in ((self.x[0, 0], self.w), (self.x, self.w[:, :7]), (self.x, self.w.double()),
                     (self.x, self.w, self.bias[:3]), (self.x[:0], self.w)):
            with self.assertRaises(ValueError):
                p.probe(*args)
        for kwargs in (dict(warmups=0), dict(runs=-1)):
            with self.assertRaisesRegex(ValueError, "positive"):
                p.probe(self.x, self.w, **kwargs)
        with self.assertRaisesRegex(ValueError, "CUDA or ROCm"):
            p.probe(self.x, self.w)

    def test_reject_broadcasting_or_dtype_change(self):
        for candidate in (self.x[:1], self.x.double()):
            with self.assertRaises(ValueError):
                p.error(candidate, self.x)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA or ROCm")
    def test_gpu_batched_with_bias(self):
        # Small integers make sums exact across different accumulation orders.
        x = torch.ones(2, 5, 8, device="cuda")[:, :3]
        w = torch.ones(8, 4, device="cuda").t()
        bias = self.bias.cuda()
        result = p.probe(x, w, bias, gaps=[0, 8], warmups=1, runs=2, reverse=True)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["input"]["stride"], list(x.stride()))
        self.assertEqual(result["weight"]["stride"], list(w.stride()))
        self.assertEqual(len(result["copies"]), 4)
        self.assertEqual(len(result["rows"]), 9)
        for row in result["rows"]:
            self.assertEqual("with_input_copy" in row, row["input_gap"] is not None)
            for path in ("prepared", "with_input_copy"):
                if path in row:
                    self.assertEqual(row[path]["vs_original"]["changed"], 0)
                    samples = row[path]["samples_ms"]
                    self.assertEqual(len(samples), 2)
                    self.assertTrue(all(math.isfinite(t) and t >= 0 for t in samples))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA or ROCm")
    def test_mismatches_stay_in_report(self):
        x = torch.ones(4, 8, device="cuda")
        w = torch.ones(2, 8, device="cuda")
        original = p.linear

        def perturbed(x, weight, bias):
            return original(x, weight, bias) + int(not weight.is_contiguous())

        with patch.object(p, "linear", perturbed):
            result = p.probe(x, w, gaps=[8], warmups=1, runs=2)
        for row in result["rows"]:
            expected = 8 if row["weight_gap"] else 0
            self.assertEqual(row["prepared"]["vs_original"]["changed"], expected)
            if "with_input_copy" in row:
                self.assertEqual(row["with_input_copy"]["vs_original"]["changed"], expected)
