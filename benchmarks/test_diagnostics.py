"""Unit tests for benchmarks/diagnostics.py secondary metrics."""
import math
import unittest

import numpy as np

from benchmarks.diagnostics import (
    score_profile,
    spearman_delta,
    three_way_sign_agreement,
    transform_log1p,
)


class DiagnosticsTest(unittest.TestCase):
    def test_three_way_sign_agreement(self) -> None:
        pred = np.array([0.5, -0.2, 0.0, 0.1, -0.3])
        true = np.array([1.0, -0.8, 0.0, -0.1, 0.0])
        # Matches at indices 0 (+/+), 1 (-/-), 2 (0/0) -> 3/5 = 0.6
        self.assertAlmostEqual(three_way_sign_agreement(pred, true), 0.6)

    def test_spearman_constant_is_nan(self) -> None:
        self.assertTrue(math.isnan(spearman_delta(np.zeros(5), np.arange(5, dtype=float))))
        self.assertTrue(math.isnan(spearman_delta(np.arange(5, dtype=float), np.ones(5))))

    def test_spearman_monotonic(self) -> None:
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        self.assertAlmostEqual(spearman_delta(x, x * 3.0), 1.0)
        self.assertAlmostEqual(spearman_delta(x, -x), -1.0)

    def test_score_profile_topk(self) -> None:
        base = np.zeros(4)
        truth = np.array([2.0, -2.0, 0.01, -0.01])
        pred = np.array([1.5, -1.5, 0.0, 0.0])
        res = score_profile(pred, truth, base, top_k=2)
        self.assertAlmostEqual(res["topk_mae"], 0.5)
        self.assertAlmostEqual(res["topk_sign_agree"], 1.0)
        # Tied 0.0 values in pred vs untied +-0.01 in truth gives 3/sqrt(10)
        self.assertAlmostEqual(res["spearman_delta"], 3.0 / math.sqrt(10.0), places=6)

    def test_transform_counts_cpm(self) -> None:
        raw = np.array([[10.0, 90.0]])
        out = transform_log1p(raw, "counts")
        expected = np.log1p(np.array([[100000.0, 900000.0]]))
        np.testing.assert_allclose(out, expected)


if __name__ == "__main__":
    unittest.main()
