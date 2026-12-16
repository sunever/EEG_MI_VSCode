"""Run with python -m unittest test_reflection after prepare.py."""
import unittest

import numpy as np

from compare import PLAN, VOTE, mirror_order


class ReflectionTests(unittest.TestCase):
    def test_interleaved_montage_and_midline(self):
        names = ["FC5", "C4", "Cz", "C3", "FC6", "Fpz", "T10", "T9"]
        order = mirror_order(names)
        np.testing.assert_array_equal(order, [4, 3, 2, 1, 0, 5, 7, 6])
        np.testing.assert_array_equal(order[order], np.arange(len(names)))

    def test_incomplete_pairs_fail(self):
        with self.assertRaises(ValueError):
            mirror_order(["C3", "Cz"])

    def test_independent_ablations(self):
        self.assertEqual(len(PLAN) + len(VOTE), 12)
        for tag in ("fusion", "wide_matched"):
            self.assertEqual(PLAN[tag + "_mirror"], (tag, True, {}))
        for tag in ("fusion_sma20", "fusion_d8"):
            self.assertFalse(PLAN[tag][1])
            self.assertNotIn(tag, VOTE)
        sampling = PLAN["fusion_d8"][2]
        self.assertEqual(2 * sampling["domains"] * sampling["per_class"], 64)


if __name__ == "__main__":
    unittest.main()
