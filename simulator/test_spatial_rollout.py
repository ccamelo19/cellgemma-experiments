"""Unit tests for N-cell 2D spatial tissue rollout."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)
from simulator.spatial_rollout import (
    build_spatial_adjacency,
    make_ring_layout,
    simulate_tissue,
)


class SpatialRolloutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.genes = ["Ifng", "Ifngr1", "Stat1", "Cd274"]
        cytosig = root / "cytosig.tsv"
        lr = root / "lr.tsv"
        cytosig.write_text(
            "IFNG\nSTAT1\t2.0\nCD274\t1.5\n",
            encoding="utf-8",
        )
        lr.write_text("source_genesymbol\ttarget_genesymbol\nIfng\tIfngr1\n", encoding="utf-8")
        priors = CytoSigPriors.from_files(self.genes, cytosig, lr)
        self.op = PairwiseCytoSigOperator(
            priors, PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1)
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_adjacency_radius_and_no_self_loops(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
        adj = build_spatial_adjacency(coords, radius=1.5)
        self.assertEqual(adj[0, 0], 0.0)
        self.assertGreater(adj[0, 1], 0.0)
        self.assertEqual(adj[0, 2], 0.0)
        self.assertEqual(adj[2].sum(), 0.0)

    def test_mixed_layout_induces_stronger_response_than_separated(self) -> None:
        mel = np.array([0.0, 4.0, 1.0, 0.5])
        cd8 = np.array([4.0, 0.0, 1.0, 0.5])

        coords_mix, labels_mix = make_ring_layout("mixed", rings=4)
        states_mix = np.where(labels_mix[:, None] == 0, mel, cd8)
        res_mix = simulate_tissue(self.op, states_mix, coords_mix, labels_mix, radius=1.5, steps=2, dt=0.5)

        coords_sep, labels_sep = make_ring_layout("separated", rings=4)
        states_sep = np.where(labels_sep[:, None] == 0, mel, cd8)
        res_sep = simulate_tissue(self.op, states_sep, coords_sep, labels_sep, radius=1.5, steps=2, dt=0.5)

        # Average Stat1 induction in melanoma cells (label == 0) must be strictly higher when mixed
        mix_delta = (res_mix.trajectory[-1, labels_mix == 0, 2] - mel[2]).mean()
        sep_delta = (res_sep.trajectory[-1, labels_sep == 0, 2] - mel[2]).mean()
        self.assertGreater(mix_delta, sep_delta)
        self.assertGreater(sep_delta, 0.0)  # boundary cells in separated layout still respond

    def test_permutation_invariance(self) -> None:
        coords, labels = make_ring_layout("clustered", rings=3)
        mel = np.array([0.0, 4.0, 1.0, 0.5])
        cd8 = np.array([4.0, 0.0, 1.0, 0.5])
        states = np.where(labels[:, None] == 0, mel, cd8)
        res = simulate_tissue(self.op, states, coords, labels, radius=1.5, steps=2, dt=0.5)

        perm = np.random.default_rng(7).permutation(len(labels))
        res_p = simulate_tissue(
            self.op, states[perm], coords[perm], labels[perm], radius=1.5, steps=2, dt=0.5
        )
        np.testing.assert_allclose(res_p.trajectory, res.trajectory[:, perm, :])


if __name__ == "__main__":
    unittest.main()
