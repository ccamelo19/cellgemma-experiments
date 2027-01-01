"""Unit and CLI tests for benchmarks/compare_engines.py (pure NumPy + stdlib)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.compare_engines import (
    apply_expression_gate,
    compare_engines,
    compute_dual_blend,
    compute_dual_strict_consensus,
    format_comparison_markdown,
    load_cytosig_prediction,
    load_endpoint,
    main,
    run_cytosig_v3_from_priors,
)
from benchmarks.score_cellgemma import score_profile, score_trajectories
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_synthetic_benchmark() -> dict[str, object]:
    """Synthetic 2-population x 8-gene benchmark with silent-gene hallucinations."""
    genes = [
        "IL26",    # 0: silent gene (start=0.0) with large CellGemma hallucination
        "KRT79",   # 1: boundary gene (start=0.5 == min_expr_gate) hallucination
        "STAT1",   # 2: expressed (start=2.0), both engines agree (+)
        "CXCL9",   # 3: expressed (start=1.5), both engines agree (+)
        "VIM",     # 4: expressed (start=4.0), both engines agree (-)
        "MYC",     # 5: expressed (start=3.0), engines disagree (cyto +, cg -)
        "IFNG",    # 6: expressed in Tcell, CytoSig only (+) in Tumor
        "GAPDH",   # 7: expressed stable gene
    ]
    pops = ["AML", "Tcell"]
    start = np.array([
        [0.00, 0.50, 2.00, 1.50, 4.00, 3.00, 0.20, 6.00],  # AML
        [0.05, 0.40, 2.50, 1.00, 3.00, 2.50, 5.00, 6.20],  # Tcell
    ], dtype=np.float64)

    # CellGemma raw exchange delta: includes huge hallucinations on IL26 & KRT79
    d_cg = np.array([
        [+3.50, +2.80, +1.00, +0.80, -0.60, -0.40, +0.00, +0.00],
        [+2.00, +1.50, +0.40, +0.30, -0.20, +0.50, +0.60, +0.00],
    ], dtype=np.float64)
    cg_raw = np.maximum(0.0, start + d_cg)

    # CytoSig v3 delta:
    d_cyto = np.array([
        [+0.00, +0.00, +0.60, +0.40, -0.40, +0.80, +0.50, +0.00],
        [+0.00, +0.00, +0.20, -0.30, -0.40, +0.10, +0.00, +0.00],
    ], dtype=np.float64)
    cyto_pred = np.maximum(0.0, start + d_cyto)

    # Held-out true endpoint: IL26 & KRT79 remain silent; STAT1, CXCL9 up; VIM down
    d_true = np.array([
        [+0.00, +0.00, +0.90, +0.70, -0.50, +0.30, +0.20, +0.01],
        [+0.00, +0.00, +0.35, -0.10, -0.35, +0.25, +0.30, -0.01],
    ], dtype=np.float64)
    endpoint = np.maximum(0.0, start + d_true)

    trajectories = {
        "off": np.stack([start, start, start]),
        "fixed": np.stack([start, 0.5 * (start + cg_raw), cg_raw]),
        "exchange": np.stack([start, 0.5 * (start + cg_raw), cg_raw]),
        "sender_permutation": np.stack([start, start, start]),
    }
    return {
        "genes": genes,
        "pops": pops,
        "start": start,
        "cg_raw": cg_raw,
        "cyto_pred": cyto_pred,
        "endpoint": endpoint,
        "trajectories": trajectories,
    }


class TestExpressionGateAndDualMath(unittest.TestCase):
    def test_cellgemma_expr_gated_removes_silent_hallucinations(self) -> None:
        data = _make_synthetic_benchmark()
        start = data["start"]
        cg_raw = data["cg_raw"]
        gated = apply_expression_gate(cg_raw, start, min_expr_gate=0.5)

        # Silent IL26 (start=0.0 <= 0.5) and boundary KRT79 (start=0.5 <= 0.5) MUST be zeroed
        self.assertAlmostEqual(gated[0, 0], start[0, 0], places=12)
        self.assertAlmostEqual(gated[0, 1], start[0, 1], places=12)
        self.assertAlmostEqual(gated[1, 0], start[1, 0], places=12)
        self.assertAlmostEqual(gated[1, 1], start[1, 1], places=12)

        # Expressed genes (start > 0.5) keep their exact CellGemma delta
        np.testing.assert_allclose(gated[0, 2:6], cg_raw[0, 2:6], atol=1e-12)
        np.testing.assert_allclose(gated[1, 2:], cg_raw[1, 2:], atol=1e-12)

        # Verify hallucination removal strictly improves Full MAE against held-out endpoint
        ep = data["endpoint"]
        raw_mae = score_profile(cg_raw[0], ep[0], start[0], top_k=5)["full_mae"]
        gated_mae = score_profile(gated[0], ep[0], start[0], top_k=5)["full_mae"]
        self.assertLess(gated_mae, raw_mae)

    def test_dual_strict_consensus_vs_dual_blend_exact_math(self) -> None:
        start = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 0.2]], dtype=np.float64)
        # Gene 0: both + (+0.6, +1.0) -> agree, avg = +0.8
        # Gene 1: both - (-0.4, -0.8) -> agree, avg = -0.6
        # Gene 2: opposite (+0.8, -0.4) -> disagree: strict=0.0, blend=+0.2
        # Gene 3: cyto only (+0.6, 0.0) -> strict=0.0, blend=+0.3
        # Gene 4: cg only (0.0, -0.5) -> strict=0.0, blend=-0.25
        # Gene 5: clipping check: cyto=-0.5, cg=-0.5 -> start=0.2 + (-0.5) -> clipped to 0.0
        d_cyto = np.array([[+0.6, -0.4, +0.8, +0.6, 0.0, -0.5]], dtype=np.float64)
        d_cg = np.array([[+1.0, -0.8, -0.4, 0.0, -0.5, -0.5]], dtype=np.float64)
        pred_cyto = start + d_cyto
        pred_cg = start + d_cg

        strict = compute_dual_strict_consensus(start, pred_cyto, pred_cg)
        blend = compute_dual_blend(start, pred_cyto, pred_cg)

        expected_strict = np.array([[1.8, 1.4, 3.0, 4.0, 5.0, 0.0]], dtype=np.float64)
        expected_blend = np.array([[1.8, 1.4, 3.2, 4.3, 4.75, 0.0]], dtype=np.float64)
        np.testing.assert_allclose(strict, expected_strict, atol=1e-12)
        np.testing.assert_allclose(blend, expected_blend, atol=1e-12)

    def test_compare_engines_exact_consistency_with_score_cellgemma(self) -> None:
        data = _make_synthetic_benchmark()
        trajs = data["trajectories"]
        ep = data["endpoint"]
        genes = data["genes"]
        pops = data["pops"]
        cyto_pred = data["cyto_pred"]

        report = compare_engines(
            trajs,
            ep,
            genes,
            pops,
            cytosig_pred=cyto_pred,
            min_expr_gate=0.5,
            top_k=5,
        )
        ref = score_trajectories(trajs, ep, genes, pops, top_k=5)

        self.assertEqual(
            report["controls"],
            ["off", "scale99", "direct", "fixed", "sender_permutation"],
        )
        self.assertEqual(
            report["candidates"],
            [
                "cellgemma_raw",
                "cellgemma_expr_gated",
                "cytosig_v3",
                "dual_strict_consensus",
                "dual_blend",
            ],
        )

        # Exact metric identity against score_cellgemma.score_trajectories
        for idx in range(len(pops)):
            ref_m = ref["per_population"][idx]["metrics"]
            got_m = report["per_population"][idx]["metrics"]
            for ctrl in ("off", "scale99", "direct", "fixed", "sender_permutation"):
                self.assertEqual(got_m[ctrl], ref_m[ctrl])
            self.assertEqual(got_m["cellgemma_raw"], ref_m["exchange"])

        # Check diagnostics counts for AML (pop 0):
        # CG raw changed 6 genes (indices 0..5); 2 gated out (0,1); 4 retained (2..5)
        # CytoSig changed 5 genes (2..6); dual active overlap = 4 (2,3,4,5);
        # strict consensus agrees on 3 (2,3,4), disagrees on MYC (5).
        aml_diag = report["per_population"][0]["diagnostics"]
        self.assertEqual(aml_diag["cellgemma_raw_changed_genes"], 6)
        self.assertEqual(aml_diag["cellgemma_gated_out_genes"], 2)
        self.assertEqual(aml_diag["cellgemma_retained_genes"], 4)
        self.assertEqual(aml_diag["cytosig_v3_changed_genes"], 5)
        self.assertEqual(aml_diag["dual_active_overlap_genes"], 4)
        self.assertEqual(aml_diag["dual_strict_consensus_genes"], 3)

    def test_compare_engines_without_cytosig_and_without_sender_perm(self) -> None:
        data = _make_synthetic_benchmark()
        trajs = {k: v for k, v in data["trajectories"].items() if k != "sender_permutation"}
        report = compare_engines(
            trajs, data["endpoint"], data["genes"], data["pops"], cytosig_pred=None, top_k=4
        )
        self.assertEqual(report["controls"], ["off", "scale99", "direct", "fixed"])
        self.assertEqual(report["candidates"], ["cellgemma_raw", "cellgemma_expr_gated"])
        md = format_comparison_markdown(report)
        self.assertIn("`cellgemma_raw`", md)
        self.assertIn("`cellgemma_expr_gated`", md)
        self.assertNotIn("`cytosig_v3`", md)


class TestLoadersPriorsAndCLIRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_run_cytosig_v3_from_priors_matches_operator(self) -> None:
        genes = ["IFNG", "IFNGR1", "STAT1", "CD274"]
        priors_dir = self.root / "priors"
        priors_dir.mkdir()
        (priors_dir / "signature.centroid").write_text(
            "IFNG\nSTAT1\t2.0\nCD274\t1.5\n", encoding="utf-8"
        )
        (priors_dir / "omnipath_lr_human.tsv").write_text(
            "source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\n", encoding="utf-8"
        )
        start = np.array([
            [0.0, 4.0, 1.0, 0.5],
            [4.0, 0.0, 1.0, 0.5],
        ], dtype=np.float64)

        pred = run_cytosig_v3_from_priors(start, genes, priors_dir)
        ref_priors = CytoSigPriors.from_files(
            genes, priors_dir / "signature.centroid", priors_dir / "omnipath_lr_human.tsv"
        )
        ref_op = PairwiseCytoSigOperator(
            ref_priors,
            PairwiseCytoSigConfig(
                edge_aggregation="expressed_mean",
                response_threshold=0.05,
                soft_threshold=True,
            ),
        )
        ref_pred = ref_op.rollout(start, np.array([[0.0, 1.0], [1.0, 0.0]]), n_steps=4, dt=1.0)
        np.testing.assert_allclose(pred, ref_pred, atol=1e-12)

    def test_load_endpoint_tsv_counts_and_gene_reordering(self) -> None:
        genes = ["G1", "G2", "G3"]
        pops = ["PopA", "PopB"]
        tsv = self.root / "outcome.tsv"
        # Intentionally reversed gene order in TSV + extra column
        tsv.write_text(
            "Geneid\tcol_extra\tS1:a\tS1:b\n"
            "G3\t10\t300\t100\n"
            "G2\t20\t200\t400\n"
            "G1\t30\t500\t500\n",
            encoding="utf-8",
        )
        ep = load_endpoint(
            tsv, genes, pops, endpoint_cols=["S1:a,S1:b"], endpoint_units="counts"
        )
        expected_a = np.log1p(1e6 * np.array([500.0, 200.0, 300.0]) / 1000.0)
        expected_b = np.log1p(1e6 * np.array([500.0, 400.0, 100.0]) / 1000.0)
        np.testing.assert_allclose(ep[0], expected_a, atol=1e-12)
        np.testing.assert_allclose(ep[1], expected_b, atol=1e-12)

    def test_load_cytosig_prediction_reorders_genes_and_checks_start(self) -> None:
        data = _make_synthetic_benchmark()
        genes = data["genes"]
        pops = data["pops"]
        start = data["start"]
        cyto_pred = data["cyto_pred"]

        # Save with reversed gene order and reversed population order
        cyto_npz = self.root / "cyto_reordered.npz"
        np.savez_compressed(
            cyto_npz,
            genes=np.array(genes[::-1]),
            populations=np.array(pops[::-1]),
            start=start[::-1, ::-1],
            predicted=cyto_pred[::-1, ::-1],
        )
        loaded = load_cytosig_prediction(cyto_npz, genes, pops, expected_start=start)
        np.testing.assert_allclose(loaded, cyto_pred, atol=1e-12)

        # Mismatched start must raise ValueError (frozen t=0 integrity)
        with self.assertRaises(ValueError):
            load_cytosig_prediction(cyto_npz, genes, pops, expected_start=start + 0.5)

    def test_cli_round_trip_cytosig_npz_and_priors_dir(self) -> None:
        data = _make_synthetic_benchmark()
        genes = data["genes"]
        pops = data["pops"]
        start = data["start"]
        trajs = data["trajectories"]
        cyto_pred = data["cyto_pred"]
        ep = data["endpoint"]

        cg_npz = self.root / "cellgemma.npz"
        np.savez_compressed(
            cg_npz,
            genes=np.array(genes),
            symbols=np.array(genes),
            populations=np.array(pops),
            metadata=json.dumps({"model": "google/cellgemma-e4b", "truncated": 0}),
            **trajs,
        )
        cyto_npz = self.root / "cytosig_v3.npz"
        np.savez_compressed(
            cyto_npz,
            genes=np.array(genes),
            symbols=np.array(genes),
            populations=np.array(pops),
            start=start,
            predicted=cyto_pred,
        )
        ep_json = self.root / "endpoint.json"
        ep_json.write_text(
            json.dumps({"genes": genes, "populations": pops, "endpoint": ep.tolist()}),
            encoding="utf-8",
        )

        out_md = self.root / "out" / "comparison.md"
        out_json = self.root / "out" / "comparison.json"

        # 1. Subprocess CLI test with --cytosig-npz
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "benchmarks" / "compare_engines.py"),
                str(cg_npz),
                str(ep_json),
                "--cytosig-npz",
                str(cyto_npz),
                "--min-expr-gate",
                "0.5",
                "--top-k",
                "5",
                "--out-md",
                str(out_md),
                "--out-json",
                str(out_json),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertTrue(out_md.is_file())
        self.assertTrue(out_json.is_file())

        md = out_md.read_text(encoding="utf-8")
        for col in (
            "Full MAE",
            "Top-500 MAE",
            "Delta Spearman",
            "Top-500 Spearman",
            "Sign Agree",
            "Top-500 Sign",
            "P@20",
        ):
            self.assertIn(col, md)
        for mode in (
            "`off`",
            "`scale99`",
            "`direct`",
            "`fixed`",
            "`sender_permutation`",
            "`cellgemma_raw`",
            "`cellgemma_expr_gated`",
            "`cytosig_v3`",
            "`dual_strict_consensus`",
            "`dual_blend`",
        ):
            self.assertIn(mode, md)

        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(parsed["min_expr_gate"], 0.5)
        self.assertEqual(len(parsed["per_population"]), 2)
        self.assertIn("dual_strict_consensus", parsed["per_population"][0]["metrics"])
        self.assertIn("dual_blend", parsed["per_population"][0]["metrics"])

        # 2. In-process main() test with --priors-dir
        priors_dir = self.root / "priors"
        priors_dir.mkdir()
        (priors_dir / "signature.centroid").write_text(
            "IFNG\nSTAT1\t2.0\nCXCL9\t1.5\n", encoding="utf-8"
        )
        (priors_dir / "omnipath_lr_human.tsv").write_text(
            "source_genesymbol\ttarget_genesymbol\nIFNG\tSTAT1\n", encoding="utf-8"
        )
        out_json2 = self.root / "out" / "comparison_priors.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([
                str(cg_npz),
                str(ep_json),
                "--priors-dir",
                str(priors_dir),
                "--top-k",
                "5",
                "--out-json",
                str(out_json2),
            ])
        self.assertEqual(rc, 0)
        self.assertIn("`cytosig_v3`", buf.getvalue())
        self.assertTrue(out_json2.is_file())


if __name__ == "__main__":
    unittest.main()
