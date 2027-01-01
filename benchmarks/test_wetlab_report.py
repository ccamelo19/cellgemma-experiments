"""Unit and CLI tests for benchmarks/wetlab_report.py (pure NumPy + stdlib)."""

from __future__ import annotations

import contextlib
import csv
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

from benchmarks.wetlab_report import (
    HOUSEKEEPING_CANDIDATES,
    NSCLC_IO_PATHWAYS,
    QPCR_CSV_FIELDS,
    PredictionBundle,
    annotate_pathway,
    build_wetlab_report,
    compute_direct_vs_transwell_contrast,
    compute_dual_engine_consensus,
    compute_spatial_sensitivity_preview,
    extract_top_responders,
    file_sha256,
    load_prediction,
    main,
    render_markdown_report,
    select_qpcr_panel,
    write_qpcr_csv,
)
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_sample_panel() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Create a synthetic NSCLC Tumor x CD8 T-cell panel covering all report behaviors."""
    genes = [
        # Upregulated IFN-gamma / checkpoint / TNF responders in Tumor (pop 0)
        "STAT1",      # 0: high-expr up
        "CXCL9",      # 1: high-expr up
        "CD274",      # 2: high-expr up
        "IRF1",       # 3: high-expr up
        "IDO1",       # 4: high-expr up
        "GBP1",       # 5: high-expr up
        "DROPOUT_UP", # 6: huge relative jump but max(start, pred) = 0.85 < 1.0!
        # Downregulated EMT / RTK responders in Tumor (pop 0)
        "EGFR",       # 7: high-expr down
        "VIM",        # 8: high-expr down
        "SNAI1",      # 9: high-expr down
        "MYC",        # 10: high-expr down
        "CCND1",      # 11: high-expr down
        "MET",        # 12: high-expr down
        "DROPOUT_DN", # 13: low-expr down max(start, pred) = 0.70 < 1.0!
        # Housekeeping candidates (B2M shifted strongly under IFNG!)
        "ACTB",       # 14: stable HK
        "GAPDH",      # 15: stable HK
        "RPLP0",      # 16: stable HK
        "B2M",        # 17: IFNG-induced (+1.40) -> MUST be excluded from HK!
        "HPRT1",      # 18: stable HK
        # Negative controls (well-expressed, unchanged, non-HK)
        "STABLE_A",   # 19: start=4.5, delta=0.000
        "STABLE_B",   # 20: start=3.2, delta=0.004
        "STABLE_C",   # 21: start=2.4, delta=-0.008
        "LOW_STABLE", # 22: start=0.5, delta=0.000 -> fails start >= 2.0
        # Ligand/receptor genes for baseline L-R proxy checks
        "IFNG",       # 23
        "IFNGR1",     # 24
        "TNF",        # 25
        "TNFRSF1A",   # 26
    ]
    pops = ["NSCLC_Tumor", "CD8_Tcell"]
    start = np.array([
        # NSCLC_Tumor baseline
        [
            2.0, 1.2, 1.5, 1.8, 0.8, 1.4, 0.15,
            5.0, 4.5, 3.8, 4.2, 3.6, 3.0, 0.70,
            6.5, 6.2, 5.8, 4.0, 3.5,
            4.5, 3.2, 2.4, 0.5,
            0.0, 4.0, 0.1, 3.5,
        ],
        # CD8_Tcell baseline
        [
            2.5, 0.5, 0.4, 2.0, 0.2, 1.6, 0.10,
            0.2, 3.0, 1.0, 2.8, 2.2, 0.3, 0.50,
            6.8, 6.4, 5.9, 5.0, 3.6,
            4.2, 3.1, 2.5, 0.4,
            5.5, 2.0, 3.8, 2.2,
        ],
    ], dtype=np.float64)

    delta = np.array([
        # NSCLC_Tumor deltas
        [
            +1.80, +1.55, +1.25, +1.10, +0.95, +0.80, +0.70,  # DROPOUT_UP -> pred 0.85 < 1.0
            -1.30, -1.10, -0.90, -0.75, -0.60, -0.50, -0.60,  # DROPOUT_DN -> start 0.70, pred 0.10 < 1.0
            +0.002, -0.003, +0.005, +1.40, -0.004,            # B2M shifted +1.40!
            +0.000, +0.004, -0.008, +0.000,
            +0.000, -0.10, +0.000, +0.05,
        ],
        # CD8_Tcell deltas
        [
            +0.60, +0.20, +0.10, +0.45, +0.05, +0.35, +0.40,
            -0.05, -0.35, -0.20, -0.50, -0.40, -0.10, -0.30,
            +0.001, -0.002, +0.003, +0.02, -0.001,
            +0.000, -0.003, +0.006, +0.000,
            +0.90, -0.15, +0.55, -0.05,
        ],
    ], dtype=np.float64)
    predicted = np.maximum(0.0, start + delta)
    return genes, pops, start, predicted


class TestPathwayDictionary(unittest.TestCase):
    def test_curated_pathway_coverage_and_size(self) -> None:
        self.assertGreaterEqual(len(NSCLC_IO_PATHWAYS), 80)
        self.assertLessEqual(len(NSCLC_IO_PATHWAYS), 130)
        expected = {
            "STAT1": "IFN-gamma / JAK-STAT",
            "B2M": "IFN-gamma / JAK-STAT",
            "HLA-A": "IFN-gamma / JAK-STAT",
            "TAP1": "IFN-gamma / JAK-STAT",
            "NFKBIA": "TNF / NF-kB",
            "TNFAIP3": "TNF / NF-kB",
            "CXCL8": "TNF / NF-kB",
            "SOCS3": "IL-6 / STAT3",
            "VEGFA": "IL-6 / STAT3",
            "CD274": "Immune Checkpoint / Exhaustion",
            "PDCD1": "Immune Checkpoint / Exhaustion",
            "LAG3": "Immune Checkpoint / Exhaustion",
            "GZMB": "Immune Checkpoint / Exhaustion",
            "VIM": "TGF-beta / EMT / Fibrosis",
            "SNAI1": "TGF-beta / EMT / Fibrosis",
            "SERPINE1": "TGF-beta / EMT / Fibrosis",
            "EGFR": "RTK / Lung Oncogenic",
            "TACSTD2": "RTK / Lung Oncogenic",
            "KRAS": "RTK / Lung Oncogenic",
            "CD163": "Myeloid / Macrophage Polarization",
            "SPP1": "Myeloid / Macrophage Polarization",
        }
        for sym, tag in expected.items():
            self.assertEqual(annotate_pathway(sym), tag)
        # Case-insensitive matching (supports mouse ortholog symbols)
        self.assertEqual(annotate_pathway("Stat1"), "IFN-gamma / JAK-STAT")
        self.assertEqual(annotate_pathway("cd274"), "Immune Checkpoint / Exhaustion")
        self.assertEqual(annotate_pathway("UNKNOWN_GENE_XYZ"), "Unannotated")


class TestLoadersAndTruncation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_load_legacy_cellgemma_metadata_only_npz(self) -> None:
        genes, pops, start, pred = _make_sample_panel()
        ens_ids = [f"ENSG{i:011d}" for i in range(len(genes))]
        # Leave one symbol unmapped ("") to verify fallback to Ensembl ID
        symbols = list(genes)
        symbols[22] = ""

        off = np.stack([start, start, start])
        fixed = np.stack([start, 0.5 * (start + pred), 0.75 * pred + 0.25 * start])
        exchange = np.stack([start, 0.5 * (start + pred), pred])
        meta = {
            "model": "google/cellgemma-e4b",
            "steps": 2,
            "assay": "direct",
            "truncated": 2,
            "truncation_warning": "WARNING: 2/4 unique generation(s) hit the token limit.",
            "ids": ens_ids,
            "symbols": symbols,
            "labels": pops,
            "channels": [["IFNG", "IFNGR1"], ["TNF", "TNFRSF1A"]],
            "events": [
                {
                    "mode": "exchange",
                    "step": 1,
                    "receiver": 0,
                    "channel": 0,
                    "channels": [0, 1],
                    "strength": 0.95,
                    "strengths": [0.70, 0.25],
                    "ligand": "IFNG",
                    "receptor": "IFNGR1",
                },
                {
                    "mode": "exchange",
                    "step": 2,
                    "receiver": 0,
                    "channel": 0,
                    "channels": [0, 1],
                    "strength": 0.90,
                    "strengths": [0.60, 0.30],
                    "ligand": "IFNG",
                    "receptor": "IFNGR1",
                },
                {
                    "mode": "exchange",
                    "step": 1,
                    "receiver": 1,
                    "channel": 1,
                    "strength": 0.40,
                    "ligand": "TNF",
                    "receptor": "TNFRSF1A",
                },
            ],
        }
        npz_path = self.root / "legacy_cellgemma.npz"
        np.savez_compressed(
            npz_path,
            metadata=json.dumps(meta),
            off=off,
            fixed=fixed,
            exchange=exchange,
        )

        bundle = load_prediction(npz_path)
        self.assertEqual(bundle.populations, tuple(pops))
        self.assertEqual(bundle.genes, tuple(ens_ids))
        self.assertEqual(bundle.symbols[0], "STAT1")
        self.assertEqual(bundle.symbols[22], ens_ids[22])
        self.assertEqual(bundle.steps, 2)
        self.assertEqual(bundle.truncated, 2)
        self.assertIn("token limit", bundle.truncation_warning)
        self.assertEqual(bundle.sha256, file_sha256(npz_path))
        self.assertEqual(bundle.channel_source, "rollout_events")
        tumor_axes = bundle.active_channels["NSCLC_Tumor"]
        self.assertEqual(len(tumor_axes), 2)
        self.assertEqual(tumor_axes[0]["ligand"], "IFNG")
        self.assertAlmostEqual(tumor_axes[0]["strength"], 0.65, places=6)
        self.assertEqual(tumor_axes[1]["ligand"], "TNF")

        report = build_wetlab_report(bundle)
        md = render_markdown_report(report)
        self.assertIn("TRUNCATION WARNING (2 truncated generation(s))", md)
        self.assertIn("Do NOT finalize wet-lab primer orders", md)
        self.assertIn(bundle.sha256, md)

    def test_load_top_level_keys_npz_and_baseline_lr_fallback(self) -> None:
        genes, pops, start, pred = _make_sample_panel()
        npz_path = self.root / "top_level.npz"
        np.savez_compressed(
            npz_path,
            genes=np.array(genes),
            populations=np.array(pops),
            start=start,
            predicted=pred,
            assay=np.array("direct"),
        )
        bundle = load_prediction(npz_path)
        self.assertEqual(bundle.populations, tuple(pops))
        self.assertEqual(bundle.truncated, 0)
        self.assertEqual(bundle.channel_source, "baseline_lr_proxy")
        # CD8_Tcell expresses IFNG=5.5, NSCLC_Tumor expresses IFNGR1=4.0 -> strong IFNG axis
        tumor_axes = bundle.active_channels["NSCLC_Tumor"]
        self.assertTrue(any(ax["ligand"] == "IFNG" and ax["receptor"] == "IFNGR1" for ax in tumor_axes))
        report = build_wetlab_report(bundle)
        md = render_markdown_report(report)
        self.assertIn("OK (0 truncated)", md)
        self.assertNotIn("TRUNCATION WARNING", md)

    def test_load_generic_json_with_explicit_active_channels(self) -> None:
        genes, pops, start, pred = _make_sample_panel()
        json_path = self.root / "cytosig_pred.json"
        json_path.write_text(
            json.dumps({
                "engine": "pairwise_cytosig",
                "genes": genes,
                "populations": pops,
                "initial": start.tolist(),
                "predicted": pred.tolist(),
                "assay": "direct",
                "active_channels": {
                    "NSCLC_Tumor": [
                        {"sender": "CD8_Tcell", "ligand": "IFNG", "receptor": "IFNGR1", "strength": 0.88},
                        {"sender": "CD8_Tcell", "ligand": "TNF", "receptor": "TNFRSF1A", "strength": 0.34},
                    ]
                },
            }),
            encoding="utf-8",
        )
        bundle = load_prediction(json_path)
        self.assertEqual(bundle.engine, "pairwise_cytosig")
        self.assertEqual(bundle.channel_source, "active_channels")
        self.assertEqual(bundle.active_channels["NSCLC_Tumor"][0]["ligand"], "IFNG")
        self.assertAlmostEqual(bundle.active_channels["NSCLC_Tumor"][0]["strength"], 0.88, places=6)

    def test_truncation_warning_synthesized_when_omitted_from_metadata(self) -> None:
        genes, pops, start, pred = _make_sample_panel()
        json_path = self.root / "truncated_no_msg.json"
        json_path.write_text(
            json.dumps({
                "genes": genes,
                "populations": pops,
                "initial": start.tolist(),
                "predicted": pred.tolist(),
                "metadata": {"truncated": 3, "assay": "direct"},
            }),
            encoding="utf-8",
        )
        bundle = load_prediction(json_path)
        self.assertEqual(bundle.truncated, 3)
        self.assertIn("3 generation(s)", bundle.truncation_warning)


class TestConsensusContrastAndQPCR(unittest.TestCase):
    def _make_primary_and_secondary(self) -> tuple[PredictionBundle, PredictionBundle]:
        genes, pops, start, pred_a = _make_sample_panel()
        primary = PredictionBundle(
            populations=tuple(pops),
            genes=tuple(genes),
            symbols=tuple(genes),
            start=start,
            predicted=pred_a,
            engine="cellgemma",
            assay="direct",
        )
        # Secondary engine with reversed gene order to test alignment!
        # Make STAT1 disagree (-0.5) while CXCL9, CD274, IRF1, IDO1, GBP1, B2M agree (+)
        # Make EGFR disagree (+0.3) while VIM, SNAI1, MYC, CCND1, MET agree (-)
        delta_b = primary.delta.copy()
        delta_b[0, 0] = -0.50   # STAT1 flips sign -> non-consensus
        delta_b[0, 7] = +0.30   # EGFR flips sign -> non-consensus
        rev = slice(None, None, -1)
        secondary = PredictionBundle(
            populations=tuple(pops),
            genes=tuple(genes[::-1]),
            symbols=tuple(genes[::-1]),
            start=start[:, rev],
            predicted=np.maximum(0.0, start[:, rev] + delta_b[:, rev]),
            engine="pairwise_cytosig",
            assay="direct",
        )
        return primary, secondary

    def test_dual_engine_consensus_and_qpcr_prioritization(self) -> None:
        primary, secondary = self._make_primary_and_secondary()
        cons = compute_dual_engine_consensus(primary, secondary)
        tumor_cons = cons["per_population"]["NSCLC_Tumor"]
        self.assertEqual(tumor_cons["overlap_genes"], len(primary.genes))
        self.assertIsNotNone(tumor_cons["delta_spearman"])
        self.assertGreater(tumor_cons["sign_agreement_all"], 0.85)

        top = extract_top_responders(primary, secondary=secondary, top_n=15)
        up_by_sym = {r["symbol"]: r for r in top["NSCLC_Tumor"]["up"]}
        self.assertFalse(up_by_sym["STAT1"]["consensus"])
        self.assertTrue(up_by_sym["CXCL9"]["consensus"])
        self.assertTrue(up_by_sym["CD274"]["consensus"])

        # qPCR panel must prioritize dual-engine consensus responders ahead of STAT1 & EGFR!
        panel = select_qpcr_panel(primary, population="NSCLC_Tumor", secondary=secondary)
        up_syms = [r["symbol"] for r in panel["upregulated"]]
        dn_syms = [r["symbol"] for r in panel["downregulated"]]
        self.assertEqual(len(up_syms), 5)
        self.assertEqual(len(dn_syms), 5)
        # Because there are 6 consensus upregulated genes (CXCL9, B2M, CD274, IRF1, IDO1, GBP1),
        # non-consensus STAT1 must NOT displace any of the top 5 consensus upregulated genes!
        self.assertNotIn("STAT1", up_syms)
        self.assertEqual(up_syms[:4], ["CXCL9", "B2M", "CD274", "IRF1"])
        # Because there are 5 consensus downregulated genes (VIM, SNAI1, MYC, CCND1, MET),
        # non-consensus EGFR must NOT be in the top 5 downregulated qPCR targets!
        self.assertNotIn("EGFR", dn_syms)
        self.assertEqual(dn_syms, ["VIM", "SNAI1", "MYC", "CCND1", "MET"])

    def test_qpcr_expression_floor_b2m_exclusion_and_negative_controls(self) -> None:
        primary, _ = self._make_primary_and_secondary()
        panel = select_qpcr_panel(primary, population="NSCLC_Tumor", n_neg_controls=2, min_expr=1.0)

        up_syms = [r["symbol"] for r in panel["upregulated"]]
        dn_syms = [r["symbol"] for r in panel["downregulated"]]
        neg_syms = [r["symbol"] for r in panel["negative_controls"]]
        hk_syms = [r["symbol"] for r in panel["housekeeping"]]
        excl_hk = {e["symbol"]: e for e in panel["excluded_housekeeping"]}

        # Dropout genes must be filtered out by max(start, pred) >= 1.0
        self.assertNotIn("DROPOUT_UP", up_syms)
        self.assertNotIn("DROPOUT_DN", dn_syms)

        # B2M shifted +1.40 under IFNG -> MUST be excluded from housekeeping & flagged
        self.assertNotIn("B2M", hk_syms)
        self.assertIn("B2M", excl_hk)
        self.assertIn("1.4000", excl_hk["B2M"]["reason"])
        # Stable housekeeping genes ARE detected
        self.assertEqual(set(hk_syms), {"ACTB", "GAPDH", "RPLP0", "HPRT1"})

        # Negative controls: start >= 2.0, |delta| <= 0.01, NO housekeeping genes, NO low-expr genes
        self.assertEqual(neg_syms, ["STABLE_A", "STABLE_B"])
        self.assertTrue(set(neg_syms).isdisjoint(set(HOUSEKEEPING_CANDIDATES)))
        self.assertNotIn("LOW_STABLE", neg_syms)

    def test_qpcr_negative_controls_prefer_canonical_over_ensg_and_mt(self) -> None:
        # ENSG00000251562 and MT-CO1 have much higher baseline expression and 0 delta,
        # yet must be skipped in favor of canonical symbols when >= n_neg_controls exist.
        genes = [
            "STAT1",
            "EGFR",
            "ENSG00000251562",
            "MT-CO1",
            "CANON_A",
            "CANON_B",
        ]
        pops = ["NSCLC_Tumor", "CD8_Tcell"]
        start = np.array([
            [2.0, 5.0, 9.5, 10.2, 3.8, 2.5],
            [2.0, 1.0, 9.0, 10.0, 3.5, 2.4],
        ], dtype=np.float64)
        delta = np.array([
            [+1.5, -1.2, 0.0, 0.0, 0.0, 0.0],
            [+0.5, -0.2, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)
        bundle = PredictionBundle(
            populations=tuple(pops),
            genes=tuple(genes),
            symbols=tuple(genes),
            start=start,
            predicted=np.maximum(0.0, start + delta),
        )

        panel = select_qpcr_panel(bundle, population="NSCLC_Tumor", n_neg_controls=2)
        neg_syms = [r["symbol"] for r in panel["negative_controls"]]
        self.assertEqual(neg_syms, ["CANON_A", "CANON_B"])
        self.assertNotIn("ENSG00000251562", neg_syms)
        self.assertNotIn("MT-CO1", neg_syms)

        # Fallback behavior: if fewer than n_neg_controls canonical candidates exist,
        # canonical symbols are taken first and MT-/ENSG fill only the remaining slots.
        panel_fallback = select_qpcr_panel(bundle, population="NSCLC_Tumor", n_neg_controls=3)
        fallback_syms = [r["symbol"] for r in panel_fallback["negative_controls"]]
        self.assertEqual(fallback_syms[:2], ["CANON_A", "CANON_B"])
        self.assertEqual(len(fallback_syms), 3)
        self.assertEqual(fallback_syms[2], "MT-CO1")

    def test_direct_vs_transwell_contrast(self) -> None:
        genes, pops, start, pred_dir = _make_sample_panel()
        direct = PredictionBundle(
            populations=tuple(pops),
            genes=tuple(genes),
            symbols=tuple(genes),
            start=start,
            predicted=pred_dir,
            assay="direct",
        )
        # In Transwell, CD274 induction drops sharply (+1.25 -> +0.20, contact amplifies +1.05),
        # STAT1 stays similar (+1.80 -> +1.70), and EGFR repression is abolished (-1.30 -> -0.10, contact amplifies -)
        delta_tw = direct.delta.copy()
        delta_tw[0, 2] = +0.20   # CD274: contact_delta = +1.05
        delta_tw[0, 0] = +1.70   # STAT1: contact_delta = +0.10
        delta_tw[0, 7] = -0.10   # EGFR:  contact_delta = -1.20
        delta_tw[0, 3] = +1.60   # IRF1:  direct=+1.10, tw=+1.60 -> contact suppresses (+)
        transwell = PredictionBundle(
            populations=tuple(pops),
            genes=tuple(genes),
            symbols=tuple(genes),
            start=start,
            predicted=np.maximum(0.0, start + delta_tw),
            assay="transwell",
        )
        contrast = compute_direct_vs_transwell_contrast(direct, transwell, top_n=10)
        tumor_rows = contrast["per_population"]["NSCLC_Tumor"]
        self.assertGreaterEqual(len(tumor_rows), 4)
        # Largest |contact_delta| is EGFR (1.20), then CD274 (1.05), then IRF1 (0.50)
        self.assertEqual(tumor_rows[0]["symbol"], "EGFR")
        self.assertAlmostEqual(tumor_rows[0]["contact_delta"], -1.20, places=6)
        self.assertIn("amplifies", tumor_rows[0]["contact_effect"].lower())

        self.assertEqual(tumor_rows[1]["symbol"], "CD274")
        self.assertAlmostEqual(tumor_rows[1]["contact_delta"], +1.05, places=6)
        self.assertIn("amplifies", tumor_rows[1]["contact_effect"].lower())

        self.assertEqual(tumor_rows[2]["symbol"], "IRF1")
        self.assertAlmostEqual(tumor_rows[2]["contact_delta"], -0.50, places=6)
        self.assertIn("suppresses", tumor_rows[2]["contact_effect"].lower())

        report = build_wetlab_report(direct, transwell=transwell)
        md = render_markdown_report(report)
        self.assertIn("Direct vs. Transwell Contact-Dependence Contrast", md)
        self.assertIn("`CD274`", md)


class TestSpatialPreviewAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_spatial_sensitivity_preview_mixed_vs_clustered_vs_separated(self) -> None:
        genes = ["IFNG", "IFNGR1", "STAT1", "CD274"]
        cytosig = self.root / "cytosig.tsv"
        lr = self.root / "lr.tsv"
        cytosig.write_text("IFNG\nSTAT1\t2.0\nCD274\t1.5\n", encoding="utf-8")
        lr.write_text("source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\n", encoding="utf-8")
        priors = CytoSigPriors.from_files(genes, cytosig, lr)
        op = PairwiseCytoSigOperator(
            priors, PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1)
        )
        initial = np.array([
            [0.0, 4.0, 1.0, 0.5],  # NSCLC_Tumor
            [4.0, 0.0, 1.0, 0.5],  # CD8_Tcell
        ])
        preview = compute_spatial_sensitivity_preview(
            op, initial, ["NSCLC_Tumor", "CD8_Tcell"], rings=4, radius=1.5, steps=2, dt=0.5
        )
        self.assertEqual(set(preview["layouts"].keys()), {"mixed", "clustered", "separated"})
        mix_mean = preview["layouts"]["mixed"]["per_population"]["NSCLC_Tumor"]["mean_abs_delta"]
        clu_mean = preview["layouts"]["clustered"]["per_population"]["NSCLC_Tumor"]["mean_abs_delta"]
        sep_mean = preview["layouts"]["separated"]["per_population"]["NSCLC_Tumor"]["mean_abs_delta"]
        self.assertGreater(mix_mean, clu_mean)
        self.assertGreater(clu_mean, sep_mean)
        self.assertGreater(preview["mixed_vs_separated_ratio"]["NSCLC_Tumor"], 1.0)

        # Verify rendering into Markdown
        bundle = PredictionBundle(
            populations=("NSCLC_Tumor", "CD8_Tcell"),
            genes=tuple(genes),
            symbols=tuple(genes),
            start=initial,
            predicted=initial + np.array([[0.0, 0.0, 0.8, 0.6], [0.0, 0.0, 0.0, 0.0]]),
        )
        report = build_wetlab_report(bundle, spatial_preview=preview)
        md = render_markdown_report(report)
        self.assertIn("2D Spatial Sensitivity Preview", md)
        self.assertIn("| mixed | NSCLC_Tumor |", md)
        self.assertIn("| clustered | NSCLC_Tumor |", md)
        self.assertIn("| separated | NSCLC_Tumor |", md)

    def test_full_cli_writes_markdown_csv_and_json(self) -> None:
        genes, pops, start, pred = _make_sample_panel()
        primary_npz = self.root / "primary.npz"
        secondary_npz = self.root / "secondary.npz"
        transwell_npz = self.root / "transwell.npz"
        spatial_json = self.root / "spatial.json"

        # Save primary as CellGemma 3D trajectory with 0 truncations
        np.savez_compressed(
            primary_npz,
            genes=np.array(genes),
            populations=np.array(pops),
            off=np.stack([start, start]),
            fixed=np.stack([start, 0.5 * (start + pred)]),
            exchange=np.stack([start, pred]),
            metadata=json.dumps({
                "model": "google/cellgemma-e4b",
                "assay": "direct",
                "truncated": 0,
                "channels": [["IFNG", "IFNGR1"], ["TNF", "TNFRSF1A"]],
                "events": [
                    {"mode": "exchange", "step": 1, "receiver": 0, "channel": 0, "strength": 0.72}
                ],
            }),
        )
        # Save secondary as PairwiseCytoSig prediction
        delta_sec = (pred - start).copy()
        delta_sec[0, 0] = -0.25  # STAT1 disagrees
        np.savez_compressed(
            secondary_npz,
            genes=np.array(genes),
            populations=np.array(pops),
            start=start,
            predicted=np.maximum(0.0, start + delta_sec),
            metadata=json.dumps({"engine": "pairwise_cytosig", "assay": "direct"}),
        )
        # Save transwell prediction
        delta_tw = (pred - start).copy()
        delta_tw[0, 2] = 0.15  # CD274 contact-dependent
        np.savez_compressed(
            transwell_npz,
            genes=np.array(genes),
            populations=np.array(pops),
            start=start,
            predicted=np.maximum(0.0, start + delta_tw),
            metadata=json.dumps({"assay": "transwell"}),
        )
        # Save minimal spatial preview dict JSON
        spatial_json.write_text(
            json.dumps({
                "populations": pops,
                "layouts": {
                    "mixed": {"per_population": {"NSCLC_Tumor": {"n_cells": 30, "mean_abs_delta": 0.12, "max_abs_delta": 0.8, "responsive_cell_fraction": 1.0, "top_shifted_genes": [{"symbol": "STAT1", "mean_delta": 0.8}]}}},
                    "clustered": {"per_population": {"NSCLC_Tumor": {"n_cells": 30, "mean_abs_delta": 0.08, "max_abs_delta": 0.7, "responsive_cell_fraction": 0.7, "top_shifted_genes": [{"symbol": "STAT1", "mean_delta": 0.5}]}}},
                    "separated": {"per_population": {"NSCLC_Tumor": {"n_cells": 30, "mean_abs_delta": 0.03, "max_abs_delta": 0.6, "responsive_cell_fraction": 0.2, "top_shifted_genes": [{"symbol": "STAT1", "mean_delta": 0.2}]}}},
                },
                "mixed_vs_separated_ratio": {"NSCLC_Tumor": 4.0},
            }),
            encoding="utf-8",
        )

        out_md = self.root / "out" / "dossier.md"
        out_csv = self.root / "out" / "qpcr_panel.csv"
        out_json = self.root / "out" / "summary.json"

        # Test via subprocess to verify standalone CLI execution (no scipy, clean sys.path)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO_ROOT / "benchmarks" / "wetlab_report.py"),
                str(primary_npz),
                "--secondary-npz",
                str(secondary_npz),
                "--transwell-npz",
                str(transwell_npz),
                "--spatial-json",
                str(spatial_json),
                "--out-md",
                str(out_md),
                "--qpcr-csv",
                str(out_csv),
                "--out-json",
                str(out_json),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertTrue(out_md.is_file())
        self.assertTrue(out_csv.is_file())
        self.assertTrue(out_json.is_file())

        md_text = out_md.read_text(encoding="utf-8")
        self.assertIn(file_sha256(primary_npz), md_text)
        self.assertIn(file_sha256(secondary_npz), md_text)
        self.assertIn(file_sha256(transwell_npz), md_text)
        self.assertIn("Dual-Engine Consensus Summary", md_text)
        self.assertIn("Direct vs. Transwell Contact-Dependence Contrast", md_text)
        self.assertIn("Suggested qPCR Validation Panel", md_text)
        self.assertIn("2D Spatial Sensitivity Preview", md_text)
        self.assertIn("Excluded Housekeeping Candidates", md_text)
        self.assertIn("`B2M`", md_text)

        # Validate CSV
        with out_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames or ()), QPCR_CSV_FIELDS)
            csv_rows = list(reader)
        self.assertGreater(len(csv_rows), 10)
        tumor_hk = [r["symbol"] for r in csv_rows if r["population"] == "NSCLC_Tumor" and r["role"] == "housekeeping"]
        self.assertNotIn("B2M", tumor_hk)
        self.assertIn("ACTB", tumor_hk)

        # Validate JSON
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(summary["provenance"]["primary_sha256"], file_sha256(primary_npz))
        self.assertEqual(summary["provenance"]["truncated"], 0)
        self.assertIn("dual_engine_consensus", summary)
        self.assertIn("direct_vs_transwell", summary)
        self.assertIn("qpcr_panel", summary)
        self.assertIn("spatial_preview", summary)

        # Also verify direct in-process main() call writes Markdown to stdout cleanly
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([str(primary_npz), "--qpcr-csv", str(self.root / "panel2.csv")])
        self.assertEqual(rc, 0)
        self.assertIn("# Wet-Lab Co-Culture Prediction & Validation Dossier", buf.getvalue())
        self.assertTrue((self.root / "panel2.csv").is_file())


if __name__ == "__main__":
    unittest.main()
