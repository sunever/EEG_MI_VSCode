"""Run from mirror_160hz with python -m unittest test_fivefold."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import bilateral
from fivefold_score import ROOT, summarize


class FiveFoldTests(unittest.TestCase):
    def test_direction_and_time_windows(self):
        names = [f"E{i}" for i in range(1, 55)] + [f"M{i}z" for i in range(10)]
        order = np.r_[np.arange(54) ^ 1, np.arange(54, 64)]
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(2, 64, 640)).astype(np.float32)
        q = bilateral.basis(names)
        store = SimpleNamespace(x={band: x for band in bilateral.BANDS})
        z = bilateral.features(store, names, np.arange(2))["time_log"]
        self.assertEqual(z.shape, (2, 3, 2, 37, 27))
        segments = [bilateral.extract(a, q) for a in np.split(x, 4, axis=-1)]
        np.testing.assert_allclose(z[:, 0, 0], segments[0])
        np.testing.assert_allclose(z[:, 0, 1], np.mean(segments[1:], axis=0), atol=1e-7)
        mirror = bilateral.extract(x[:, order, :160], q)
        np.testing.assert_allclose(mirror, -segments[0], atol=1e-7)

    def test_reproduce_reference(self):
        ref = ROOT / "fivefold_results"
        counts = pd.read_csv(ref / "counts.csv")
        with TemporaryDirectory() as temp:
            out = Path(temp)
            summarize(counts, out)
            for name in ("summary", "paired", "by_fold", "by_seed"):
                path = name + ".csv"
                pd.testing.assert_frame_equal(
                    pd.read_csv(ref / path), pd.read_csv(out / path)
                )
            with self.assertRaises(ValueError):
                summarize(counts.iloc[1:], out)


if __name__ == "__main__":
    unittest.main()
