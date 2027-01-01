"""Unit tests for notebooks/build_batch_eval.py and build_feedback --filename."""

from __future__ import annotations

import ast
import base64
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.intake_pair import intake_pair
from notebooks import build_batch_eval, build_feedback
from simulator.cellgemma_loop import CHANNELS, MODES, prepare_channels, rollout


def _channel_genes() -> list[str]:
    genes: list[str] = []
    for lig, rec in CHANNELS:
        for g in (lig, rec):
            if g not in genes:
                genes.append(g)
    return genes


class BatchEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_synthetic_dataset(self) -> tuple[Path, Path, list[str]]:
        """Create a synthetic 2 AML × 2 LV10 dataset (4 pairs) with technical replicates."""
        inputs_dir = self.tmp / "synthetic_inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)

        genes = _channel_genes() + ["GAPDH", "ACTB", "DUPGENE", "DUPGENE", "UNMAPPED"]
        features = [[f"ENSG{i:06d}", g, "Gene Expression"] for i, g in enumerate(genes)]
        (inputs_dir / "inputs.json").write_text(
            json.dumps({"features": features}), encoding="utf-8"
        )

        # Vocabulary includes all channel genes + GAPDH + ACTB + DUPGENE (excluded via dup)
        vocab = {g: 0.01 for g in _channel_genes() + ["GAPDH", "ACTB", "DUPGENE"]}
        means_path = self.tmp / "mean_delta_global.json"
        means_path.write_text(json.dumps(vocab), encoding="utf-8")

        # 2 AML donors (2 technical replicates each) + 2 LV10 donors (1 replicate each)
        sample_rows = [
            ("S_LV1", "lv10", "LV10_101", "0"),
            ("S_LV2", "lv10", "LV10_202", "0"),
            ("S_AML1_R1", "aml", "AML_A", "0"),
            ("S_AML1_R2", "aml", "AML_A", "0"),
            ("S_AML2_R1", "aml", "AML_B", "0"),
            ("S_AML2_R2", "aml", "AML_B", "0"),
        ]
        samples_tsv = "sample_id\tpopulation\tdonor\ttime_hours\n" + "\n".join(
            "\t".join(r) for r in sample_rows
        ) + "\n"
        (inputs_dir / "samples.tsv").write_text(samples_tsv, encoding="utf-8")

        sample_ids = [r[0] for r in sample_rows]
        lines = ["Geneid\t" + "\t".join(sample_ids)]
        for i, feat in enumerate(features):
            gid = feat[0]
            vals = [
                10 + i * 2,         # S_LV1
                25 + i * 3,         # S_LV2
                5 + i * 4,          # S_AML1_R1
                15 + i * 6,         # S_AML1_R2
                30 + i * 2,         # S_AML2_R1
                40 + i * 5,         # S_AML2_R2
            ]
            lines.append(gid + "\t" + "\t".join(str(v) for v in vals))
        (inputs_dir / "initial.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return inputs_dir, means_path, [f[0] for f in features]

    def test_synthetic_2x2_packing_normalization_and_notebook(self) -> None:
        inputs_dir, means_path, expected_ids = self._make_synthetic_dataset()
        out_dir = self.tmp / "batch_out"

        rc = build_batch_eval.main([
            "--inputs", str(inputs_dir),
            "--means", str(means_path),
            "--out", str(out_dir),
        ])
        self.assertEqual(rc, 0)

        gz_path = out_dir / "batch_day0.json.gz"
        nb_path = out_dir / build_batch_eval.DEFAULT_NOTEBOOK_FILENAME
        self.assertTrue(gz_path.is_file())
        self.assertTrue(nb_path.is_file())

        payload = json.loads(gzip.decompress(gz_path.read_bytes()))
        self.assertEqual(payload["populations"], ["AML", "LV10"])
        self.assertEqual(payload["ids"], expected_ids)
        self.assertEqual(payload["aml_donors"], ["AML_A", "AML_B"])
        self.assertEqual(payload["lv10_donors"], ["101", "202"])

        pair_ids = [p["pair_id"] for p in payload["pairs"]]
        self.assertEqual(
            pair_ids,
            ["AML_A__101", "AML_A__202", "AML_B__101", "AML_B__202"],
        )

        # Duplicate symbol DUPGENE and out-of-vocab UNMAPPED must be mapped to ""
        self.assertEqual(payload["symbols"][-3:], ["", "", ""])

        # Exact normalization check: expm1(state).sum() == 1e6 for every donor
        for d, vec in payload["aml_profiles"].items():
            arr = np.asarray(vec, dtype=float)
            self.assertTrue(np.isfinite(arr).all() and (arr >= 0).all())
            self.assertTrue(np.allclose(np.expm1(arr).sum(), 1e6), msg=f"AML {d} sum mismatch")
        for d, vec in payload["lv10_profiles"].items():
            arr = np.asarray(vec, dtype=float)
            self.assertTrue(np.isfinite(arr).all() and (arr >= 0).all())
            self.assertTrue(np.allclose(np.expm1(arr).sum(), 1e6), msg=f"LV10 {d} sum mismatch")

        # Validate nbformat-4 notebook structure and ast.parse on all non-magic code cells
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("%")]
            ast.parse("".join(lines), filename=f"<cell:{cell['id']}>")

        all_code = "\n".join(
            "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
        )
        # Verify T4-safe @param defaults and standardized NPZ export keys
        for expected_snippet in (
            "STEPS = 2",
            "TOKEN_LIMIT = 4096",
            'CHANNEL_PRESET = "tme31"',
            "TOP_K_CHANNELS = 1",
            'ASSAY = "direct"',
            "SUBTRACT_AUTOCRINE = True",
            "MIN_EXPR_GATE = 0.5",
            "RUN_SENDER_PERMUTATION = True",
            "SAVE_CACHE_TO_DRIVE = True",
            "FOUR_BIT = True",
            "cellgemma_gse254282_8pairs.npz",
            "pair_ids=np.array(pair_ids)",
            "populations=np.array(populations)",
        ):
            self.assertIn(expected_snippet, all_code)

        # Embedded base64 payload matches batch_day0.json.gz exactly
        load_cell = next(
            "".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and "Load multi-donor day-zero profiles" in "".join(c["source"])
        )
        b64_block = load_cell.split('base64.b64decode("""\n', 1)[1].split('""")', 1)[0]
        self.assertEqual(base64.b64decode(b64_block), gz_path.read_bytes())

        # Simulate stacked (4, 3, 2, n_genes) batch rollout end-to-end with stub respond
        first_p = payload["pairs"][0]
        first_init = np.stack([
            np.asarray(payload["aml_profiles"][first_p["aml_donor"]]),
            np.asarray(payload["lv10_profiles"][first_p["lv10_donor"]]),
        ])
        _, panel, pairs_idx, _, active_contact = prepare_channels(
            {"ids": payload["ids"], "symbols": payload["symbols"], "cpm_log": first_init},
            preset="legacy6",
        )
        modes = ["off", "fixed", "exchange", "sender_permutation"]
        stacked = {m: [] for m in modes}
        for p in payload["pairs"]:
            init = np.stack([
                np.asarray(payload["aml_profiles"][p["aml_donor"]]),
                np.asarray(payload["lv10_profiles"][p["lv10_donor"]]),
            ])
            for m in modes:
                hist, _ = rollout(
                    init, [[0, 1], [1, 0]], pairs_idx,
                    lambda s, ch: np.full_like(s, 0.01),
                    mode=m, steps=2, top_k_channels=1, assay="direct",
                    contact_only=active_contact, subtract_autocrine=True,
                    min_expr_gate=0.5,
                )
                stacked[m].append(hist)
        for m in modes:
            arr = np.stack(stacked[m], axis=0)
            self.assertEqual(arr.shape, (4, 3, 2, len(expected_ids)))

    def test_reject_out_inside_git(self) -> None:
        inputs_dir, means_path, _ = self._make_synthetic_dataset()
        with self.assertRaises(SystemExit):
            build_batch_eval.main([
                "--inputs", str(inputs_dir),
                "--means", str(means_path),
                "--out", str(REPO_ROOT / "tmp_should_fail"),
            ])

    def test_build_feedback_custom_filename(self) -> None:
        ch_genes = _channel_genes()
        tsv = self.tmp / "a549.tsv"
        tsv.write_text(
            "gene\tA1\tB1\n"
            + "\n".join(f"{g}\t{10 + i}\t{20 + i}" for i, g in enumerate(ch_genes))
            + "\n",
            encoding="utf-8",
        )
        bundle = self.tmp / "a549_day0.json.gz"
        intake_pair(
            input_path=tsv,
            pop_a="A549 NSCLC",
            pop_b="CD8 T Cell",
            cols_a=["A1"],
            cols_b=["B1"],
            units="counts",
            out_path=bundle,
        )
        out_dir = self.tmp / "custom_nb_out"
        rc = build_feedback.main([
            "--bundle", str(bundle),
            "--out", str(out_dir),
            "--filename", "CellGemma_A549_NSCLC.ipynb",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "CellGemma_A549_NSCLC.ipynb").is_file())
        self.assertFalse((out_dir / "CellGemma_Feedback.ipynb").exists())

        # Reject path traversal in --filename
        with self.assertRaises(SystemExit):
            build_feedback.main([
                "--bundle", str(bundle),
                "--out", str(out_dir),
                "--filename", "../escape.ipynb",
            ])

    def test_real_gse254282_8pairs_if_present(self) -> None:
        inputs_dir = REPO_ROOT.parent / "cellgemma-verified-results/GSE254282/inputs"
        means_path = REPO_ROOT.parent / "cellgemma-verified-results/cellgemma-meta/mean_delta_global.json"
        if not (inputs_dir / "initial.tsv").is_file() or not means_path.is_file():
            self.skipTest("Local GSE254282 inputs or mean_delta_global.json not present")

        out_dir = self.tmp / "real_gse254282_batch"
        rc = build_batch_eval.main([
            "--inputs", str(inputs_dir),
            "--means", str(means_path),
            "--out", str(out_dir),
        ])
        self.assertEqual(rc, 0)

        payload = json.loads(gzip.decompress((out_dir / "batch_day0.json.gz").read_bytes()))
        self.assertEqual(len(payload["ids"]), 36601)
        self.assertEqual(len(payload["symbols"]), 36601)
        self.assertEqual(payload["populations"], ["AML", "LV10"])
        self.assertEqual(payload["aml_donors"], ["PAPZCL", "PARCEV", "PARCHW", "PATISD"])
        self.assertEqual(payload["lv10_donors"], ["072", "2441"])
        self.assertEqual(
            [p["pair_id"] for p in payload["pairs"]],
            [
                "PAPZCL__072",
                "PAPZCL__2441",
                "PARCEV__072",
                "PARCEV__2441",
                "PARCHW__072",
                "PARCHW__2441",
                "PATISD__072",
                "PATISD__2441",
            ],
        )

        # Verify exact match against build_feedback.pack() for PAPZCL × 072
        ref_payload = json.loads(gzip.decompress(build_feedback.pack(inputs_dir, means_path)))
        np.testing.assert_allclose(payload["aml_profiles"]["PAPZCL"], ref_payload["cpm_log"][0])
        np.testing.assert_allclose(payload["lv10_profiles"]["072"], ref_payload["cpm_log"][1])
        self.assertEqual(payload["symbols"], ref_payload["symbols"])

        # Verify notebook compiles cleanly with ast.parse
        nb = json.loads((out_dir / build_batch_eval.DEFAULT_NOTEBOOK_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertIn("8 donor pairs (4 AML × 2 LV10)", "".join(nb["cells"][0]["source"]))
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("%")]
            ast.parse("".join(lines), filename=f"<cell:{cell['id']}>")


if __name__ == "__main__":
    unittest.main()
