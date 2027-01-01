"""Unit tests for benchmarks/intake_pair.py and notebooks/build_feedback.py."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.intake_pair import intake_pair, main as intake_main
from benchmarks.score_cellgemma import _load_export_npz, score_trajectories
from notebooks import build_feedback
from simulator.cellgemma_loop import CHANNELS, MODES, prepare, rollout


def _all_channel_genes() -> list[str]:
    genes: list[str] = []
    for lig, rec in CHANNELS:
        for g in (lig, rec):
            if g not in genes:
                genes.append(g)
    return genes


class IntakePairTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_text(self, rel: str, content: str, encoding: str = "utf-8") -> Path:
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding=encoding)
        return p

    def test_counts_tsv_multi_replicate_averaging_and_prepare(self) -> None:
        ch_genes = _all_channel_genes()
        extra = ["GAPDH", "ACTB", "ZERO_BOTH"]
        all_genes = ch_genes + extra

        # Replicate A2 has 10x total depth of A1 with slightly shifted IFNG expression;
        # linear CPM averaging must give equal weight to both replicates.
        lines = ["gene\tA1\tA2\tB1\tB2"]
        for i, g in enumerate(all_genes):
            if g == "ZERO_BOTH":
                a1, a2, b1, b2 = 0, 0, 0, 0
            elif g == "IFNG":
                a1, a2, b1, b2 = 50, 1000, 5, 10
            elif g == "IFNGR1":
                a1, a2, b1, b2 = 10, 100, 40, 80
            else:
                base = 10 + i
                a1, a2, b1, b2 = base, base * 10, base + 2, (base + 2) * 2
            lines.append(f"{g}\t{a1}\t{a2}\t{b1}\t{b2}")

        tsv = self._write_text("counts.tsv", "\n".join(lines) + "\n")
        out_gz = self.tmp / "day0.json.gz"
        qc_path = self.tmp / "qc.json"

        payload, qc = intake_pair(
            input_path=tsv,
            pop_a="NSCLC Tumor",
            pop_b="CD8 T Cell",
            cols_a=["A1", "A2"],
            cols_b=["B1", "B2"],
            units="counts",
            out_path=out_gz,
            qc_out=qc_path,
        )

        # Verify bundle round-trip and SHA-256 hashes
        raw_bundle = out_gz.read_bytes()
        self.assertEqual(qc["bundle_sha256"], hashlib.sha256(raw_bundle).hexdigest())
        self.assertEqual(qc["input_sha256"], hashlib.sha256(tsv.read_bytes()).hexdigest())
        loaded = json.loads(gzip.decompress(raw_bundle))
        self.assertEqual(loaded["labels"], ["NSCLC Tumor", "CD8 T Cell"])
        self.assertEqual(loaded["donors"], [["A1", "A2"], ["B1", "B2"]])

        # Verify cellgemma_loop.prepare() compatibility
        x, panel, pairs = prepare(loaded)
        self.assertEqual(x.shape, (2, len(all_genes)))
        self.assertTrue(np.allclose(np.expm1(x).sum(1), 1e6))
        self.assertEqual(len(panel), len(all_genes))
        self.assertEqual(pairs.shape, (len(CHANNELS), 2))

        # Verify linear CPM replicate averaging math explicitly for IFNG
        raw_mat = np.array([
            [float(row.split("\t")[1]) for row in lines[1:]],
            [float(row.split("\t")[2]) for row in lines[1:]],
        ])
        cpm_reps = raw_mat * (1e6 / raw_mat.sum(axis=1, keepdims=True))
        expected_a = np.log1p(cpm_reps.mean(axis=0))
        np.testing.assert_allclose(x[0], expected_a, rtol=1e-7, atol=1e-7)

        # Verify QC report written and populated
        qc_disk = json.loads(qc_path.read_text(encoding="utf-8"))
        self.assertEqual(qc_disk["gene_count"], len(all_genes))
        self.assertEqual(qc_disk["mapped_symbol_count"], len(all_genes))
        self.assertAlmostEqual(
            qc_disk["zero_expression_fraction"]["NSCLC Tumor"],
            1.0 / len(all_genes),
            places=6,
        )
        self.assertTrue(qc_disk["channels"]["complete"])
        self.assertEqual(qc_disk["channels"]["present_count"], len(CHANNELS))
        ifng_entry = next(d for d in qc_disk["channels"]["details"] if d["ligand"] == "IFNG")
        self.assertTrue(ifng_entry["present"])
        self.assertGreater(ifng_entry["strength_a_to_b"], 0.0)
        self.assertGreater(ifng_entry["net_heterotypic_a_to_b"], 0.0)

    def test_tpm_csv_with_bom_and_rpkm(self) -> None:
        csv_content = "gene,T1,M1\nIFNG,25.5,5.0\nIFNGR1,10.0,80.0\nTP53,64.5,15.0\n"
        csv_path = self._write_text("tpm.csv", csv_content, encoding="utf-8-sig")
        out_tpm = self.tmp / "tpm_day0.json.gz"
        payload_tpm, qc_tpm = intake_pair(
            input_path=csv_path,
            pop_a="Tumor",
            pop_b="Macrophage",
            cols_a=["T1"],
            cols_b=["M1"],
            units="tpm",
            out_path=out_tpm,
        )
        x = np.asarray(payload_tpm["cpm_log"], dtype=float)
        self.assertTrue(np.allclose(np.expm1(x).sum(1), 1e6))
        self.assertEqual(qc_tpm["units"], "tpm")
        # IFNG had 25.5 / 100 = 255,000 CPM in Tumor
        self.assertAlmostEqual(float(np.expm1(x[0, 0])), 255000.0, places=4)

        out_rpkm = self.tmp / "rpkm_day0.json.gz"
        payload_rpkm, _ = intake_pair(
            input_path=csv_path,
            pop_a="Tumor",
            pop_b="Macrophage",
            cols_a=["T1"],
            cols_b=["M1"],
            units="rpkm",
            out_path=out_rpkm,
        )
        np.testing.assert_allclose(payload_rpkm["cpm_log"], payload_tpm["cpm_log"])

    def test_log1p_cpm_json_single_and_multi_replicate(self) -> None:
        ch_genes = _all_channel_genes()
        # Construct valid log1p_cpm dicts summing to ~1e6 (plus deliberate slight drift to test renorm)
        pop_a_rep1 = {g: float(np.log1p(1e6 / len(ch_genes))) for g in ch_genes}
        pop_a_rep2 = {g: float(np.log1p((1e6 / len(ch_genes)) * (2.0 if i == 0 else 1.0))) for i, g in enumerate(ch_genes)}
        pop_b_dict = {g: float(np.log1p(1e6 / len(ch_genes))) for g in ch_genes}

        # Standard population -> {gene: value} mapping
        json_single = self._write_text(
            "single.json",
            json.dumps({"Epithelial": pop_a_rep1, "Stromal": pop_b_dict}),
        )
        out_single = self.tmp / "single_day0.json.gz"
        payload_single, qc_single = intake_pair(
            input_path=json_single,
            pop_a="Epithelial",
            pop_b="Stromal",
            units="log1p_cpm",
            out_path=out_single,
        )
        x_single, _, _ = prepare(payload_single)
        self.assertTrue(np.allclose(np.expm1(x_single).sum(1), 1e6))
        self.assertEqual(qc_single["replicate_counts"], {"Epithelial": 1, "Stromal": 1})

        # Multi-replicate JSON (list of replicate dicts)
        json_multi = self._write_text(
            "multi.json",
            json.dumps({"Epithelial": [pop_a_rep1, pop_a_rep2], "Stromal": [pop_b_dict]}),
        )
        out_multi = self.tmp / "multi_day0.json.gz"
        payload_multi, qc_multi = intake_pair(
            input_path=json_multi,
            pop_a="Epithelial",
            pop_b="Stromal",
            units="log1p_cpm",
            out_path=out_multi,
        )
        x_multi, _, _ = prepare(payload_multi)
        self.assertTrue(np.allclose(np.expm1(x_multi).sum(1), 1e6))
        self.assertEqual(qc_multi["replicate_counts"], {"Epithelial": 2, "Stromal": 1})
        # Gene 0 was elevated in rep 2 so should exceed single-rep baseline
        self.assertGreater(x_multi[0, 0], x_single[0, 0])

    def test_duplicate_symbols_and_vocab_filtering(self) -> None:
        ch_genes = _all_channel_genes()
        lines = ["gene_id\tsymbol\tA1\tB1"]
        for i, g in enumerate(ch_genes):
            lines.append(f"ENSG{i:04d}\t{g.lower()}\t{10 + i}\t{20 + i}")
        # Two distinct Ensembl IDs colliding on symbol TP53 (mixed case)
        lines.append("ENSG9001\tTP53\t100\t50")
        lines.append("ENSG9002\ttp53\t40\t60")
        # Unique symbol outside vocab
        lines.append("ENSG9003\tNOVELGENE\t30\t30")

        tsv = self._write_text("dups.tsv", "\n".join(lines) + "\n")
        vocab_dict = {g: 0.0 for g in ch_genes}
        vocab_dict["TP53"] = 0.1
        vocab_path = self._write_text("vocab.json", json.dumps(vocab_dict))

        out_gz = self.tmp / "dups_day0.json.gz"
        payload, qc = intake_pair(
            input_path=tsv,
            pop_a="PopA",
            pop_b="PopB",
            cols_a=["A1"],
            cols_b=["B1"],
            units="counts",
            out_path=out_gz,
            vocab_path=vocab_path,
        )

        # Full feature IDs retained, uppercase unique symbols mapped, duplicates & non-vocab -> ""
        self.assertEqual(len(payload["ids"]), len(ch_genes) + 3)
        self.assertEqual(payload["ids"][-3:], ["ENSG9001", "ENSG9002", "ENSG9003"])
        self.assertEqual(payload["symbols"][-3:], ["", "", ""])
        self.assertEqual(payload["symbols"][:len(ch_genes)], ch_genes)
        self.assertEqual(qc["duplicate_symbols"], ["TP53"])
        self.assertEqual(qc["duplicate_symbol_count"], 2)
        self.assertEqual(qc["mapped_symbol_count"], len(ch_genes))
        self.assertEqual(qc["vocabulary_sha256"], hashlib.sha256(vocab_path.read_bytes()).hexdigest())

        # Must pass cellgemma_loop.prepare()
        x, panel, pairs = prepare(payload)
        self.assertEqual(len(panel), len(ch_genes))
        self.assertEqual(pairs.shape, (len(CHANNELS), 2))
        self.assertTrue(np.allclose(np.expm1(x).sum(1), 1e6))

        # Also test duplicate raw feature IDs in a 1-gene-col TSV get unique IDs and "" symbols
        dup_id_tsv = self._write_text(
            "dup_ids.tsv",
            "gene\tA1\tB1\n" + "\n".join(f"{g}\t10\t10" for g in ch_genes) + "\nACTB\t5\t5\nACTB\t7\t7\n",
        )
        p2, q2 = intake_pair(
            input_path=dup_id_tsv,
            pop_a="PopA",
            pop_b="PopB",
            cols_a=["A1"],
            cols_b=["B1"],
            units="counts",
            out_path=self.tmp / "dup_ids.json.gz",
        )
        self.assertEqual(len(set(p2["ids"])), len(p2["ids"]))
        self.assertEqual(p2["symbols"][-2:], ["", ""])
        self.assertEqual(q2["duplicate_symbols"], ["ACTB"])
        prepare(p2)

    def test_invalid_inputs_rejected(self) -> None:
        # Empty matrix
        empty = self._write_text("empty.tsv", "gene\tA1\tB1\n")
        with self.assertRaises(ValueError):
            intake_pair(empty, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # NaN value
        nan_tsv = self._write_text("nan.tsv", "gene\tA1\tB1\nIFNG\tnan\t10\nIFNGR1\t5\t5\n")
        with self.assertRaises(ValueError):
            intake_pair(nan_tsv, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # Inf value
        inf_tsv = self._write_text("inf.tsv", "gene\tA1\tB1\nIFNG\tinf\t10\nIFNGR1\t5\t5\n")
        with self.assertRaises(ValueError):
            intake_pair(inf_tsv, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # Negative value
        neg_tsv = self._write_text("neg.tsv", "gene\tA1\tB1\nIFNG\t-1.0\t10\nIFNGR1\t5\t5\n")
        with self.assertRaises(ValueError):
            intake_pair(neg_tsv, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # All-zero profile
        zero_tsv = self._write_text("zero.tsv", "gene\tA1\tB1\nIFNG\t0\t10\nIFNGR1\t0\t5\n")
        with self.assertRaises(ValueError):
            intake_pair(zero_tsv, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # Overlapping columns
        ok_tsv = self._write_text("ok.tsv", "gene\tA1\tB1\nIFNG\t10\t10\nIFNGR1\t5\t5\n")
        with self.assertRaises(ValueError):
            intake_pair(ok_tsv, "A", "B", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["A1"])

        # Same population names
        with self.assertRaises(ValueError):
            intake_pair(ok_tsv, "Same", "Same", "counts", self.tmp / "o.gz", cols_a=["A1"], cols_b=["B1"])

        # Boolean value in JSON
        bool_json = self._write_text("bool.json", json.dumps({"A": {"IFNG": True}, "B": {"IFNG": 5.0}}))
        with self.assertRaises(ValueError):
            intake_pair(bool_json, "A", "B", "cpm", self.tmp / "o.gz")

    def test_priors_coverage_and_cli(self) -> None:
        ch_genes = _all_channel_genes()
        tsv = self._write_text(
            "cli.tsv",
            "gene\tS1\tS2\n" + "\n".join(f"{g}\t{10 + i}\t{20 + i}" for i, g in enumerate(ch_genes)) + "\nSTAT1\t50\t60\n",
        )
        priors_dir = self.tmp / "priors"
        priors_dir.mkdir()
        (priors_dir / "omnipath_lr_human.tsv").write_text(
            "source_genesymbol\ttarget_genesymbol\n"
            "IFNG\tIFNGR1\n"
            "TNF\tTNFRSF1A\n"
            "MISSING_LIG\tMISSING_REC\n",
            encoding="utf-8",
        )
        (priors_dir / "cytosig_centroid.tsv").write_text(
            "IFNG\tTNFA\tIL1B\n"
            "STAT1\t2.5\t0.1\t0.0\n"
            "UNMEASURED\t1.0\t1.0\t1.0\n",
            encoding="utf-8",
        )

        out_gz = self.tmp / "cli_out" / "day0.json.gz"
        qc_json = self.tmp / "cli_out" / "qc.json"
        rc = intake_main([
            "--input", str(tsv),
            "--pop-a", "Tumor",
            "--cols-a", "S1",
            "--pop-b", "TCell",
            "--cols-b", "S2",
            "--units", "cpm",
            "--out", str(out_gz),
            "--priors-dir", str(priors_dir),
            "--qc-out", str(qc_json),
        ])
        self.assertEqual(rc, 0)
        qc = json.loads(qc_json.read_text(encoding="utf-8"))
        cov = qc["priors_coverage"]
        self.assertEqual(cov["omnipath_lr"]["total_edges"], 3)
        self.assertEqual(cov["omnipath_lr"]["matched_edges"], 2)
        self.assertEqual(cov["cytosig"]["total_cytokines"], 3)
        self.assertEqual(cov["cytosig"]["matched_target_genes"], 1)
        self.assertEqual(cov["cytosig"]["cytokines_with_lr_edges"], 2)
        self.assertEqual(cov["cytosig"]["active_cytokines"], ["IFNG", "TNFA"])

    def test_build_feedback_bundle_mode_and_notebook_invariants(self) -> None:
        ch_genes = _all_channel_genes()
        tsv = self._write_text(
            "nsclc.tsv",
            "gene\tT1\tT2\tC1\n"
            + "\n".join(f"{g}\t{15 + i}\t{18 + i}\t{30 + i}" for i, g in enumerate(ch_genes))
            + "\n",
        )
        bundle_path = self.tmp / "nsclc_day0.json.gz"
        payload, _ = intake_pair(
            input_path=tsv,
            pop_a="NSCLC Tumor",
            pop_b="CD8 T Cell",
            cols_a=["T1", "T2"],
            cols_b=["C1"],
            units="counts",
            out_path=bundle_path,
        )

        # Ensure source notebook in git is NOT modified by --bundle mode
        source_nb_path = REPO_ROOT / "notebooks" / "CellGemma_Feedback.ipynb"
        source_nb_before = source_nb_path.read_bytes() if source_nb_path.exists() else None

        nb_out_dir = self.tmp / "colab_out"
        rc = build_feedback.main(["--bundle", str(bundle_path), "--out", str(nb_out_dir)])
        self.assertEqual(rc, 0)
        if source_nb_before is not None:
            self.assertEqual(source_nb_path.read_bytes(), source_nb_before)

        nb_file = nb_out_dir / "CellGemma_Feedback.ipynb"
        self.assertTrue(nb_file.is_file())
        self.assertTrue((nb_out_dir / "day0.json.gz").is_file())

        nb = json.loads(nb_file.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)

        # Dynamic Step 1 markdown header reflects custom bundle labels (NOT hardcoded GSE254282)
        first_md = "".join(nb["cells"][0]["source"])
        self.assertIn("NSCLC Tumor × CD8 T Cell", first_md)
        self.assertNotIn("GSE254282", first_md)
        self.assertNotIn("PAPZCL AML", first_md)

        # Source edition (build(None)) also uses generic title without hardcoded GSE254282
        src_nb = json.loads(build_feedback.build(None))
        src_first_md = "".join(src_nb["cells"][0]["source"])
        self.assertNotIn("GSE254282", src_first_md)
        self.assertIn("source edition", src_first_md)

        all_code = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )

        # Bug B2 checks: @param toggles, transwell warning, sender_permutation wiring
        self.assertIn("SUBTRACT_AUTOCRINE = True", all_code)
        self.assertIn("RUN_SENDER_PERMUTATION = True", all_code)
        self.assertIn("ASSAY == 'transwell'", all_code)
        self.assertIn("transwell_mask_warning", all_code)
        self.assertIn("CHANNEL_PRESET", all_code)
        self.assertIn("TOKEN_LIMIT = 4096", all_code)
        self.assertIn("CACHE_PATH", all_code)
        self.assertIn("MIN_EXPR_GATE", all_code)
        self.assertIn("'sender_permutation' in MODES", all_code)

        # Bug B1 checks: Step 4 export saves top-level genes, populations, symbols
        self.assertIn("genes=np.array(payload['ids'])", all_code)
        self.assertIn("populations=np.array(payload['labels'])", all_code)
        self.assertIn("symbols=np.array(payload['symbols'])", all_code)

        # Every code cell (excluding IPython %pip line magic) must compile cleanly
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("%")]
            src = "".join(lines)
            compile(src, f"<cell:{cell['id']}>", "exec")

        # Verify embedded base64 payload matches input bundle exactly
        load_cell = next(
            "".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and "Load day-zero profiles" in "".join(c["source"])
        )
        b64_block = load_cell.split('base64.b64decode("""\n', 1)[1].split('""")', 1)[0]
        self.assertEqual(base64.b64decode(b64_block), bundle_path.read_bytes())

        # Verify NPZ export layout is directly readable by score_cellgemma._load_export_npz
        # and end-to-end compatible with rollout() + score_trajectories()
        x, panel, pairs = prepare(payload)
        modes = ["off", "fixed", "exchange"]
        if "sender_permutation" in MODES:
            modes.append("sender_permutation")
        states = {}
        for mode in modes:
            hist, _ = rollout(
                x,
                [[0, 1], [1, 0]],
                pairs,
                lambda state, ch: np.full_like(state, 0.01),
                mode=mode,
                steps=2,
                top_k_channels=2,
                assay="direct",
                subtract_autocrine=True,
            )
            states[mode] = hist

        npz_path = self.tmp / "cellgemma_feedback.npz"
        np.savez_compressed(
            npz_path,
            genes=np.array(payload["ids"]),
            populations=np.array(payload["labels"]),
            symbols=np.array(payload["symbols"]),
            metadata=json.dumps({"labels": payload["labels"], "modes": modes}),
            **states,
        )
        trajs, genes_out, pops_out = _load_export_npz(npz_path)
        self.assertEqual(genes_out, payload["ids"])
        self.assertEqual(pops_out, ["NSCLC Tumor", "CD8 T Cell"])
        self.assertEqual(set(trajs.keys()), set(modes))
        report = score_trajectories(trajs, x + 0.05, genes_out, pops_out)
        self.assertEqual(report["populations"], ["NSCLC Tumor", "CD8 T Cell"])
        if "sender_permutation" in modes:
            self.assertIn("sender_permutation", report["controls"])

        # Reject output directory inside git repo
        with self.assertRaises(SystemExit):
            build_feedback.main(["--bundle", str(bundle_path), "--out", str(REPO_ROOT / "tmp_bad_out")])

    def test_build_feedback_existing_gse254282_bundle_if_present(self) -> None:
        existing = REPO_ROOT.parent / "cellgemma-verified-results/colab/day0.json.gz"
        if not existing.is_file():
            self.skipTest("Existing GSE254282 bundle not present")
        out_dir = self.tmp / "gse254282_rebuild"
        rc = build_feedback.main(["--bundle", str(existing), "--out", str(out_dir)])
        self.assertEqual(rc, 0)
        nb = json.loads((out_dir / "CellGemma_Feedback.ipynb").read_text(encoding="utf-8"))
        first_md = "".join(nb["cells"][0]["source"])
        self.assertIn("GSE254282 · PAPZCL AML × LV10 072", first_md)


if __name__ == "__main__":
    unittest.main()
