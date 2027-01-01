"""Unit tests for benchmarks/score_cellgemma.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.score_cellgemma import (
    CONTROLS,
    _load_export_npz,
    format_summary_table,
    score_profile,
    score_trajectories,
    spearman_corr,
)


class TestSpearmanTieAveraging(unittest.TestCase):
    def test_perfect_positive_and_negative(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(spearman_corr(x, x * 2.0 + 1.0), 1.0, places=12)
        self.assertAlmostEqual(spearman_corr(x, -x), -1.0, places=12)

    def test_ties_averaged_exact(self) -> None:
        # x ranks: [1.5, 1.5, 3.0, 4.0]
        # y ranks: [1.0, 2.5, 2.5, 4.0]
        x = np.array([10.0, 10.0, 20.0, 30.0])
        y = np.array([1.0, 5.0, 5.0, 9.0])
        rx = np.array([1.5, 1.5, 3.0, 4.0])
        ry = np.array([1.0, 2.5, 2.5, 4.0])
        dx, dy = rx - rx.mean(), ry - ry.mean()
        expected = float(np.dot(dx, dy) / np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
        self.assertAlmostEqual(spearman_corr(x, y), expected, places=12)

    def test_constant_vector_returns_none(self) -> None:
        self.assertIsNone(spearman_corr(np.ones(5), np.arange(5, dtype=float)))
        self.assertIsNone(spearman_corr(np.arange(5, dtype=float), np.zeros(5)))


class TestScoreProfileAndSignAgreement(unittest.TestCase):
    def test_exact_three_way_sign_agreement(self) -> None:
        start = np.array([1.0, 1.0, 1.0, 1.0])
        actual = np.array([2.0, 0.0, 1.0, 3.0])  # signs: +1, -1, 0, +1
        pred = np.array([1.5, 0.5, 1.0, 0.5])    # signs: +1, -1, 0, -1 -> 3/4 match
        metrics = score_profile(pred, actual, start, top_k=2)
        self.assertAlmostEqual(metrics["sign_agreement"], 0.75, places=12)
        self.assertEqual(metrics["top_k"], 2)
        # Top-2 by |actual - start| are indices 3 (|2|) and 0 (|1|) (or 1, ties resolved by mergesort -> 0).
        # idx 3: pred -0.5 vs actual +2.0 (miss), idx 0: pred +0.5 vs actual +1.0 (hit) -> 0.5
        self.assertAlmostEqual(metrics["top_500_sign_agreement"], 0.5, places=12)
        # 3 changed genes in pred (0, 1, 3): 2 match sign -> 2/3
        self.assertAlmostEqual(metrics["precision_at_20"], 2.0 / 3.0, places=12)

    def test_tier2b_top_k_spearman_sign_and_precision_at_20(self) -> None:
        # 30 genes: top-5 actual changes are large and inverted in pred;
        # next 25 actual changes are small and match pred.
        start = np.zeros(30, dtype=float)
        actual_delta = np.concatenate([
            np.array([10.0, -9.0, 8.0, -7.0, 6.0]),
            np.linspace(0.1, 0.5, 25),
        ])
        pred_delta = np.concatenate([
            np.array([-5.0, 4.0, -3.0, 2.0, -1.0]),  # top 5 by |pred_delta|: all wrong sign
            np.linspace(0.1, 0.5, 25),                # next 15 in top-20 by |pred_delta|: all right sign
        ])
        m = score_profile(start + pred_delta, start + actual_delta, start, top_k=5)
        self.assertAlmostEqual(m["top_500_delta_spearman"], -1.0, places=12)
        self.assertAlmostEqual(m["top_500_sign_agreement"], 0.0, places=12)
        # Top-20 by |pred_delta| includes all 5 wrong-sign genes + 15 right-sign genes -> 15/20 = 0.75
        self.assertAlmostEqual(m["precision_at_20"], 0.75, places=12)
        self.assertGreater(m["sign_agreement"], 0.8)

        # Persistence (no predicted changes) -> precision_at_20 is None.
        m_zero = score_profile(start, start + actual_delta, start, top_k=5)
        self.assertIsNone(m_zero["precision_at_20"])
        self.assertIsNone(m_zero["top_500_delta_spearman"])

        # Sparse prediction (<20 changed genes): precision among changed genes only.
        sparse_pred = start.copy()
        sparse_pred[0] = 1.0   # matches +10.0
        sparse_pred[1] = -2.0  # matches -9.0
        sparse_pred[2] = -0.5  # disagrees with +8.0
        m_sparse = score_profile(sparse_pred, start + actual_delta, start, top_k=5)
        self.assertAlmostEqual(m_sparse["precision_at_20"], 2.0 / 3.0, places=12)

        # Perfect prediction with unchanged genes still gets precision_at_20 == 1.0.
        partial_actual = np.array([2.0, 0.0, 1.0, 1.0, 3.0])
        partial_start = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        m_perf = score_profile(partial_actual, partial_actual, partial_start, top_k=3)
        self.assertAlmostEqual(m_perf["precision_at_20"], 1.0, places=12)
        self.assertAlmostEqual(m_perf["top_500_delta_spearman"], 1.0, places=12)
        self.assertAlmostEqual(m_perf["top_500_sign_agreement"], 1.0, places=12)


class TestScoreTrajectories(unittest.TestCase):
    def _make_base(self) -> tuple[list[str], list[str], np.ndarray]:
        genes = [f"G{i}" for i in range(6)]
        pops = ["CD8", "Melanoma"]
        start = np.array([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        ])
        return genes, pops, start

    def test_perfect_prediction_passes_strict_gate(self) -> None:
        genes, pops, start = self._make_base()
        endpoint = start + np.array([
            [0.5, -0.5, 0.2, -0.2, 0.4, -0.4],
            [-0.6, 0.4, -0.3, 0.3, -0.1, 0.5],
        ])
        off = np.stack([start, start])
        fixed = np.stack([start, 0.5 * (start + endpoint)])
        exchange = np.stack([start, endpoint])

        report = score_trajectories(
            {"off": off, "fixed": fixed, "exchange": exchange},
            endpoint,
            genes,
            pops,
        )
        self.assertTrue(report["strict_gate_pass"])
        self.assertEqual(report["strict_gate_status"], "PASS")
        self.assertEqual(report["wins"], 2)
        self.assertEqual(report["controls"], list(CONTROLS))
        self.assertIn("scale99", report["controls"])
        for entry in report["per_population"]:
            self.assertIn("scale99", entry["metrics"])
            self.assertIn("scale99", entry["deltas_vs_controls"])
            self.assertIsNone(entry["exchange_vs_sender_permutation"])
            m = entry["metrics"]["exchange"]
            self.assertAlmostEqual(m["full_mae"], 0.0, places=12)
            self.assertAlmostEqual(m["top_500_mae"], 0.0, places=12)
            self.assertAlmostEqual(m["delta_spearman"], 1.0, places=12)
            self.assertAlmostEqual(m["sign_agreement"], 1.0, places=12)
            self.assertAlmostEqual(m["top_500_delta_spearman"], 1.0, places=12)
            self.assertAlmostEqual(m["top_500_sign_agreement"], 1.0, places=12)
            self.assertAlmostEqual(m["precision_at_20"], 1.0, places=12)

        table = format_summary_table(report)
        self.assertIn("PASS", table)
        self.assertIn("scale99", table)
        self.assertIn("CD8", table)
        self.assertIn("Melanoma", table)

    def test_scale99_strict_gate_blocks_weak_exchange(self) -> None:
        genes, pops, start = self._make_base()
        # True endpoint is exact 0.99 * start (so scale99 has 0.0 MAE).
        endpoint = 0.99 * start
        off = np.stack([start, start])
        fixed = np.stack([start, 0.996 * start])
        # exchange beats off, fixed, and direct, but loses to scale99.
        exchange = np.stack([start, 0.992 * start])

        report = score_trajectories(
            {"off": off, "fixed": fixed, "exchange": exchange},
            endpoint,
            genes,
            pops,
        )
        self.assertFalse(report["strict_gate_pass"])
        self.assertEqual(report["wins"], 0)
        for entry in report["per_population"]:
            self.assertEqual(entry["best_control"], "scale99")
            self.assertLess(entry["deltas_vs_controls"]["off"], 0.0)
            self.assertLess(entry["deltas_vs_controls"]["fixed"], 0.0)
            self.assertLess(entry["deltas_vs_controls"]["direct"], 0.0)
            self.assertGreater(entry["deltas_vs_controls"]["scale99"], 0.0)
            self.assertFalse(entry["strict_gate_pass"])

    def test_sender_permutation_control_gate_and_gap(self) -> None:
        genes, pops, start = self._make_base()
        endpoint = start + np.array([
            [0.5, -0.5, 0.2, -0.2, 0.4, -0.4],
            [-0.6, 0.4, -0.3, 0.3, -0.1, 0.5],
        ])
        off = np.stack([start, start])
        fixed = np.stack([start, 0.5 * (start + endpoint)])
        exchange = np.stack([start, start + 0.9 * (endpoint - start)])
        sender_perm_worse = np.stack([start, start + 0.6 * (endpoint - start)])

        report_pass = score_trajectories(
            {
                "off": off,
                "fixed": fixed,
                "exchange": exchange,
                "sender_permutation": sender_perm_worse,
            },
            endpoint,
            genes,
            pops,
        )
        self.assertTrue(report_pass["strict_gate_pass"])
        self.assertIn("sender_permutation", report_pass["controls"])
        for entry in report_pass["per_population"]:
            self.assertIn("sender_permutation", entry["metrics"])
            self.assertIn("sender_permutation", entry["deltas_vs_controls"])
            self.assertLess(entry["exchange_vs_sender_permutation"], 0.0)
            self.assertAlmostEqual(
                entry["exchange_vs_sender_permutation"],
                entry["deltas_vs_controls"]["sender_permutation"],
                places=12,
            )
        table = format_summary_table(report_pass)
        self.assertIn("sender_permutation", table)
        self.assertIn("Exchange - SenderPerm", table)

        # If sender_permutation beats or ties exchange, strict gate MUST fail.
        sender_perm_better = np.stack([start, endpoint])
        report_fail = score_trajectories(
            {
                "off": off,
                "fixed": fixed,
                "exchange": exchange,
                "sender_permutation": sender_perm_better,
            },
            endpoint,
            genes,
            pops,
        )
        self.assertFalse(report_fail["strict_gate_pass"])
        self.assertEqual(report_fail["wins"], 0)
        for entry in report_fail["per_population"]:
            self.assertEqual(entry["best_control"], "sender_permutation")
            self.assertGreater(entry["exchange_vs_sender_permutation"], 0.0)
            self.assertFalse(entry["strict_gate_pass"])

        # Mismatched initial state on sender_permutation raises ValueError.
        bad_sp = np.stack([start + 1.0, endpoint])
        with self.assertRaises(ValueError):
            score_trajectories(
                {"off": off, "fixed": fixed, "exchange": exchange, "sender_permutation": bad_sp},
                endpoint,
                genes,
                pops,
            )

    def test_load_export_npz_colab_metadata_and_optional_keys(self) -> None:
        genes, pops, start = self._make_base()
        endpoint = start + np.array([
            [0.8, -0.6, 0.4, -0.2, 0.1, -0.3],
            [-0.7, 0.5, -0.3, 0.2, -0.4, 0.6],
        ])
        trajs = {
            "off": np.stack([start, start]),
            "fixed": np.stack([start, 0.5 * (start + endpoint)]),
            "exchange": np.stack([start, endpoint]),
            "sender_permutation": np.stack([start, 0.3 * endpoint + 0.7 * start]),
            "first_receives": np.stack([start, start]),
            "second_receives": np.stack([start, start]),
        }
        script = ROOT / "benchmarks" / "score_cellgemma.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            colab_npz = tmp_dir / "cellgemma_feedback.npz"
            metadata = {
                "model": "google/cellgemma-e4b",
                "ids": genes,
                "labels": pops,
            }
            np.savez_compressed(colab_npz, metadata=json.dumps(metadata), **trajs)

            loaded_trajs, loaded_genes, loaded_pops = _load_export_npz(colab_npz)
            self.assertEqual(loaded_genes, genes)
            self.assertEqual(loaded_pops, pops)
            self.assertEqual(
                set(loaded_trajs.keys()),
                {"off", "fixed", "exchange", "sender_permutation", "first_receives", "second_receives"},
            )

            # Top-level genes/populations take precedence over metadata when both exist.
            override_npz = tmp_dir / "override.npz"
            alt_genes = [f"ALT{i}" for i in range(len(genes))]
            alt_pops = ["PopA", "PopB"]
            np.savez_compressed(
                override_npz,
                genes=np.array(alt_genes),
                populations=np.array(alt_pops),
                metadata=json.dumps(metadata),
                off=trajs["off"],
                fixed=trajs["fixed"],
                exchange=trajs["exchange"],
            )
            _, g2, p2 = _load_export_npz(override_npz)
            self.assertEqual(g2, alt_genes)
            self.assertEqual(p2, alt_pops)

            # Missing both top-level and metadata raises ValueError.
            broken_npz = tmp_dir / "broken.npz"
            np.savez_compressed(
                broken_npz,
                off=trajs["off"],
                fixed=trajs["fixed"],
                exchange=trajs["exchange"],
            )
            with self.assertRaises(ValueError):
                _load_export_npz(broken_npz)

            # End-to-end CLI scoring on Colab metadata-only .npz with sender_permutation.
            ep_json = tmp_dir / "endpoint.json"
            out_json = tmp_dir / "report.json"
            ep_json.write_text(
                json.dumps({"genes": genes, "populations": pops, "endpoint": endpoint.tolist()}),
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(script), str(colab_npz), str(ep_json), "--json", str(out_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Strict Gate: **PASS**", res.stdout)
            self.assertIn("sender_permutation", res.stdout)
            self.assertIn("scale99", res.stdout)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["strict_gate_pass"])
            self.assertIn("sender_permutation", report["controls"])

    def test_persistence_tie_fails_strict_gate(self) -> None:
        genes, pops, start = self._make_base()
        endpoint = start + np.array([
            [1.0, -1.0, 0.5, -0.5, 0.2, -0.2],
            [-1.0, 1.0, -0.5, 0.5, -0.2, 0.2],
        ])
        off = np.stack([start, start])
        fixed = np.stack([start, start + 0.1])
        exchange = np.stack([start, start])  # ties off (persistence)

        report = score_trajectories(
            {"off": off, "fixed": fixed, "exchange": exchange},
            endpoint,
            genes,
            pops,
        )
        self.assertFalse(report["strict_gate_pass"])
        self.assertEqual(report["strict_gate_status"], "FAIL")
        self.assertEqual(report["wins"], 0)
        self.assertIn("FAIL", format_summary_table(report))

    def test_cli_npz_and_json_round_trip(self) -> None:
        genes, pops, start = self._make_base()
        endpoint = start + np.array([
            [0.8, -0.6, 0.4, -0.2, 0.1, -0.3],
            [-0.7, 0.5, -0.3, 0.2, -0.4, 0.6],
        ])
        trajectories = {
            "off": np.stack([start, start]),
            "fixed": np.stack([start, 0.5 * (start + endpoint)]),
            "exchange": np.stack([start, endpoint]),
        }
        script = ROOT / "benchmarks" / "score_cellgemma.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            export_path = tmp_dir / "export.npz"
            ep_npz = tmp_dir / "endpoint.npz"
            ep_json = tmp_dir / "endpoint.json"
            out_json = tmp_dir / "report.json"

            np.savez_compressed(
                export_path,
                genes=np.array(genes),
                populations=np.array(pops),
                **trajectories,
            )
            np.savez_compressed(
                ep_npz,
                genes=np.array(genes),
                populations=np.array(pops),
                endpoint=endpoint,
            )
            ep_json.write_text(
                json.dumps({
                    "genes": genes,
                    "populations": pops,
                    "endpoint": endpoint.tolist(),
                }),
                encoding="utf-8",
            )

            res_npz = subprocess.run(
                [sys.executable, str(script), str(export_path), str(ep_npz), "--json", str(out_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Strict Gate: **PASS**", res_npz.stdout)
            report_npz = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report_npz["strict_gate_pass"])

            res_json = subprocess.run(
                [sys.executable, str(script), str(export_path), str(ep_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Strict Gate: **PASS**", res_json.stdout)


if __name__ == "__main__":
    unittest.main()
