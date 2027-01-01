"""Unit tests for the pairwise L-R -> Signaling -> GRN cell interaction operator."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_lr import PairwiseLRConfig, PairwiseLROperator, PriorGraphs


def _write_tsv(path: Path, rows: list[tuple[str, str, bool, bool]]) -> None:
    lines = ["source_genesymbol\ttarget_genesymbol\tconsensus_stimulation\tconsensus_inhibition"]
    for src, tgt, stim, inhib in rows:
        lines.append(f"{src}\t{tgt}\t{stim}\t{inhib}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class PairwiseLROperatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.genes = ["LigA", "RecA", "KinA", "TfA", "TgtUp", "TgtDown", "Unrelated"]
        self.lr_path = root / "lr.tsv"
        self.sig_path = root / "sig.tsv"
        self.grn_path = root / "grn.tsv"

        _write_tsv(self.lr_path, [("LigA", "RecA", True, False)])
        _write_tsv(self.sig_path, [("RecA", "KinA", True, False), ("KinA", "TfA", True, False)])
        _write_tsv(
            self.grn_path,
            [("TfA", "TgtUp", True, False), ("TfA", "TgtDown", False, True)],
        )
        self.priors = PriorGraphs.from_omnipath_tsvs(
            self.genes, self.lr_path, self.sig_path, self.grn_path
        )
        self.op = PairwiseLROperator(
            self.priors,
            PairwiseLRConfig(signaling_hops=2, signaling_damping=0.5, step_scale=0.1),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_cell_directed_signaling(self) -> None:
        # Cell 0 expresses RecA (receiver); Cell 1 expresses LigA (sender)
        x0 = np.array([0.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        x1 = np.array([4.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]])
        nxt = self.op.step(np.stack([x0, x1]), adj, dt=1.0)

        # Cell 0 should upregulate TgtUp, downregulate TgtDown, leave Unrelated unchanged
        self.assertGreater(nxt[0, 4], x0[4])
        self.assertLess(nxt[0, 5], x0[5])
        self.assertEqual(nxt[0, 6], x0[6])
        # Cell 1 has RecA = 0, so it receives no signal
        np.testing.assert_allclose(nxt[1], x1)

    def test_zero_gating_when_ligand_absent(self) -> None:
        x0 = np.array([0.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        x1 = np.zeros_like(x0)
        msg = self.op.pairwise_message(x0, x1)
        np.testing.assert_allclose(msg, np.zeros_like(x0))

    def test_n_cell_permutation_invariance(self) -> None:
        rng = np.random.default_rng(0)
        states = rng.uniform(0.0, 3.0, size=(5, len(self.genes)))
        adj = np.ones((5, 5)) - np.eye(5)
        out = self.op.step(states, adj)

        perm = np.array([2, 4, 0, 3, 1])
        out_perm = self.op.step(states[perm], adj[np.ix_(perm, perm)])
        np.testing.assert_allclose(out_perm, out[perm])

    def test_autocrine_subtraction_zeroes_identical_partner(self) -> None:
        # If receiver already expresses LigA at >= sender level, novel heterotypic signal is 0
        x = np.array([4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        msg = self.op.pairwise_message(x, x)
        np.testing.assert_allclose(msg, np.zeros_like(x))

    def test_activity_threshold_zeros_weak_drive(self) -> None:
        x0 = np.array([0.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        x1 = np.array([4.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0])
        op_thr = PairwiseLROperator(
            self.priors,
            PairwiseLRConfig(activity_threshold=10.0),
        )
        np.testing.assert_allclose(op_thr.pairwise_message(x0, x1), np.zeros_like(x0))


if __name__ == "__main__":
    unittest.main()
