import json
import unittest
from unittest.mock import patch

import torch

from scripts import probe_accumulation as p


class TestAccumulation(unittest.TestCase):
    def test_recover_all_rotations_including_wraparound(self):
        # Independent simulation. 2**70 swallows small integers even in binary64.
        for k in (5, 8, 17):
            offsets = list(range(k - 1))
            for start in range(k):
                values = []
                for pos in offsets:
                    terms = [1.] * k
                    terms[pos:pos + 2] = [2.**70, -2.**70]
                    total = 0.
                    for x in terms[start:] + terms[:start]:
                        total += x
                    values.append(total)
                self.assertEqual(p.possible_starts(k, offsets, values), [start])

    def test_ambiguous_or_inconsistent(self):
        self.assertEqual(p.possible_starts(8, [0], [0]), [1, 2])
        self.assertEqual(p.possible_starts(8, [0, 2], [6, 6]), [])
        self.assertEqual(p.possible_starts(8, [0], [1.25]), [])

    def test_group_boundaries(self):
        sweeps = [[254, 254, 62, 254], [190, 190, 254, 190]]
        spans = p.groups(256, [0, 64], sweeps)
        self.assertEqual([(s["first"], s["stop"], s["possible_serial_starts"]) for s in spans],
                         [(0, 2, [0]), (2, 3, [64]), (3, 4, [0])])

    def test_control_offsets_strides_and_row_variation(self):
        for transpose in (False, True):
            seen = []

            def run(a, b):
                seen.append(b.clone())
                y = a @ b
                if len(seen) > 1:
                    y[1, 1, 2] += 1
                return y

            with patch.object(p.torch, "bmm", run):
                r = p.probe(2, 3, 7, 4, offsets=[0, 1, 5], transpose_rhs=transpose)
            self.assertEqual(r["rhs_stride"], [28, 1, 7] if transpose else [28, 4, 1])
            self.assertEqual(r["entries_different_from_first_row"], [1, 1, 1])
            self.assertTrue((seen[0] == 1).all())
            for b, pos in zip(seen[1:], r["offsets"], strict=True):
                expected = torch.ones_like(b)
                expected[:, pos] = 2.**70
                expected[:, pos + 1] = -2.**70
                self.assertTrue(torch.equal(b, expected))
            json.dumps(r, allow_nan=False)

    def test_bad_inputs_and_output(self):
        for offsets in ([], [1, 1], [-1], [7], [True]):
            with self.assertRaises(ValueError):
                p.probe(1, 2, 8, 3, offsets=offsets)
        with self.assertRaises(ValueError):
            p.probe(0, 2, 8, 3)
        with patch.object(p.torch, "bmm", side_effect=[torch.tensor(8.), torch.tensor(float("inf"))]):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                p.probe(1, 2, 8, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA or ROCm")
    def test_gpu(self):
        r = p.probe(2, 32, 64, 65, device="cuda", offsets=[0, 16, 62], transpose_rhs=True)
        self.assertEqual(r["first_row_groups"][-1]["stop"], 65)
        self.assertEqual(len(r["entries_different_from_first_row"]), 3)
