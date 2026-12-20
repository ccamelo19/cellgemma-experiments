"""Unit tests for PairwiseCytoSigOperator."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


class PairwiseCytoSigOperatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.genes = ["Ifng", "Ifngr1", "Stat1", "Cd274", "Repressed", "Housekeeping"]
        self.cytosig = root / "cytosig.tsv"
        self.lr = root / "lr.tsv"

        self.cytosig.write_text(
            "IFNG\tTNFA\n"
            "STAT1\t2.0\t0.1\n"
            "CD274\t1.5\t0.2\n"
            "REPRESSED\t-1.0\t0.0\n"
            "HOUSEKEEPING\t0.02\t0.01\n",
            encoding="utf-8",
        )
        self.lr.write_text(
            "source_genesymbol\ttarget_genesymbol\n"
            "Ifng\tIfngr1\n",
            encoding="utf-8",
        )
        self.priors = CytoSigPriors.from_files(self.genes, self.cytosig, self.lr)
        self.op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_cell_ifng_response(self) -> None:
        # Cell 0 = melanoma (Ifngr1=4, Ifng=0); Cell 1 = CD8 (Ifng=4, Ifngr1=0)
        mel = np.array([0.0, 4.0, 1.0, 0.5, 2.0, 3.0])
        cd8 = np.array([4.0, 0.0, 1.0, 0.5, 2.0, 3.0])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]])
        nxt = self.op.step(np.stack([mel, cd8]), adj, dt=1.0)

        # Melanoma upregulates Stat1 & Cd274, downregulates Repressed, leaves Housekeeping unchanged
        self.assertGreater(nxt[0, 2], mel[2])
        self.assertGreater(nxt[0, 3], mel[3])
        self.assertLess(nxt[0, 4], mel[4])
        self.assertEqual(nxt[0, 5], mel[5])
        # CD8 has Ifngr1=0, so no IFNG response
        np.testing.assert_allclose(nxt[1], cd8)

    def test_autocrine_subtraction(self) -> None:
        x = np.array([4.0, 4.0, 1.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(self.op.pairwise_message(x, x), np.zeros_like(x))

    def test_n_cell_permutation_invariance(self) -> None:
        rng = np.random.default_rng(1)
        states = rng.uniform(0.0, 4.0, size=(5, len(self.genes)))
        adj = np.ones((5, 5)) - np.eye(5)
        out = self.op.step(states, adj)
        perm = np.array([3, 0, 4, 1, 2])
        np.testing.assert_allclose(self.op.step(states[perm], adj[np.ix_(perm, perm)]), out[perm])


if __name__ == "__main__":
    unittest.main()
