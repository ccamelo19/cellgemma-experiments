"""Unit tests for benchmarks/replay_cellgemma_offline.py."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.replay_cellgemma_offline import (  # noqa: E402
    GSE254282_H24,
    GSE254282_LV10_DONORS,
    analyze_generation_entry,
    audit_generations,
    format_audit_markdown,
    format_batch_markdown,
    main,
    score_batch_export,
    transform_log1p,
)
from benchmarks.score_cellgemma import score_trajectories  # noqa: E402


class TestAuditGenerations(unittest.TestCase):
    def test_clean_generation(self) -> None:
        rec = analyze_generation_entry(
            "aaaa1111bbbb2222",
            {"text": "+IFITM1 -GZMA +STAT1 -HOPX", "tokens": 9, "truncated": False},
        )
        self.assertEqual(rec["total_tokens"], 9)
        self.assertFalse(rec["truncated"])
        self.assertEqual(rec["total_signed_words"], 4)
        self.assertEqual(rec["unique_gene_symbols"], 4)
        self.assertEqual(rec["duplicate_count"], 0)
        self.assertEqual(rec["conflicting_sign_gene_count"], 0)
        self.assertIsNone(rec["first_duplicate_word_index"])
        self.assertIsNone(rec["first_duplicate_word"])
        self.assertAlmostEqual(rec["unique_word_ratio"], 1.0)

    def test_duplicated_generation(self) -> None:
        rec = analyze_generation_entry(
            "bbbb2222cccc3333",
            {
                "text": "+IFITM1 -GZMA +STAT1 -GZMA +IFITM1 -GZMA",
                "tokens": 20,
                "truncated": True,
            },
        )
        self.assertEqual(rec["total_tokens"], 20)
        self.assertTrue(rec["truncated"])
        self.assertEqual(rec["total_signed_words"], 6)
        self.assertEqual(rec["unique_gene_symbols"], 3)
        self.assertEqual(rec["duplicate_count"], 3)
        self.assertEqual(rec["conflicting_sign_gene_count"], 0)
        self.assertEqual(rec["first_duplicate_word_index"], 3)
        self.assertEqual(rec["first_duplicate_word"], "-GZMA")
        self.assertAlmostEqual(rec["unique_word_ratio"], 3 / 6)

    def test_conflicting_sign_generation(self) -> None:
        rec = analyze_generation_entry(
            "cccc3333dddd4444",
            {
                "text": "+MT-CO1 -RPL10 -MT-CO1 +RPL10 +STAT1",
                "tokens": 15,
                "truncated": False,
            },
        )
        self.assertEqual(rec["total_signed_words"], 5)
        self.assertEqual(rec["unique_gene_symbols"], 3)
        self.assertEqual(rec["duplicate_count"], 0)  # all 5 signed words are distinct
        self.assertEqual(rec["gene_duplicate_count"], 2)
        self.assertEqual(rec["conflicting_sign_gene_count"], 2)
        self.assertEqual(rec["conflicting_sign_genes_sample"], ["MT-CO1", "RPL10"])
        self.assertIsNone(rec["first_duplicate_word_index"])
        self.assertEqual(rec["first_duplicate_gene_index"], 2)
        self.assertEqual(rec["first_duplicate_gene"], "MT-CO1")
        self.assertAlmostEqual(rec["unique_word_ratio"], 1.0)

    def test_audit_npz_and_cli(self) -> None:
        meta = {
            "model": "google/cellgemma-e4b",
            "limit": 2048,
            "channel_preset": "tme31",
            "generations": {
                "clean_key_0001": {
                    "text": "+IFITM1 -GZMA +STAT1",
                    "tokens": 7,
                    "truncated": False,
                },
                "loop_key_0002": {
                    "text": "+A -B +C +A -B",
                    "tokens": 2048,
                    "truncated": True,
                },
                "conflict_key_0003": {
                    "text": "+X -Y -X +Z +X",
                    "tokens": 12,
                    "truncated": False,
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npz_path = tmp_dir / "mock_export.npz"
            out_json = tmp_dir / "audit.json"
            out_md = tmp_dir / "audit.md"
            np.savez_compressed(npz_path, metadata=json.dumps(meta))

            report = audit_generations(npz_path)
            s = report["summary"]
            self.assertEqual(s["n_generations"], 3)
            self.assertEqual(s["n_truncated"], 1)
            self.assertEqual(s["n_with_duplicates"], 2)
            self.assertEqual(s["n_with_conflicting_signs"], 1)
            self.assertEqual(s["max_tokens"], 2048)
            self.assertEqual(s["total_signed_words"], 13)
            self.assertEqual(s["total_duplicates"], 3)  # 2 in loop_key + 1 in conflict_key
            self.assertEqual(s["total_conflicting_sign_genes"], 1)
            self.assertEqual(s["earliest_first_duplicate_word_index"], 3)
            self.assertAlmostEqual(s["min_unique_word_ratio"], 3 / 5)

            md = format_audit_markdown(report)
            self.assertIn("mock_export.npz", md)
            self.assertIn("`loop_key_0`", md)

            rc = main(["audit", str(npz_path), "--out-json", str(out_json), "--out-md", str(out_md)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["summary"]["total_duplicates"], 3)
            self.assertTrue(out_md.read_text(encoding="utf-8").startswith("Source: `mock_export.npz`"))


class TestScoreBatchExport(unittest.TestCase):
    def _make_synthetic_4pair_dataset(
        self, tmp_dir: Path
    ) -> tuple[Path, Path, Path, dict[str, np.ndarray], list[str], list[str], list[str], np.ndarray]:
        rng = np.random.default_rng(42)
        n_pairs = 4
        n_steps = 2
        n_pop = 2
        n_genes = 60

        genes = [f"ENSG{i:06d}" for i in range(n_genes)]
        populations = ["aml", "lv10"]
        pair_ids = [
            "PAPZCL__LV10_072",
            "PAPZCL__LV10_2441",
            "PARCEV__LV10_072",
            "PARCEV__LV10_2441",
        ]

        # Generate positive raw counts for day-0 and 24h endpoints, then convert to log1p(CPM).
        raw_start = rng.integers(50, 2000, size=(n_pairs, n_pop, n_genes)).astype(np.float64)
        starts = np.stack(
            [transform_log1p(raw_start[p], units="counts") for p in range(n_pairs)], axis=0
        )

        # True endpoint shifts: distinct per pair & population.
        raw_end = np.empty_like(raw_start)
        for p in range(n_pairs):
            for k in range(n_pop):
                factor = np.exp(rng.normal(0.0, 0.35, size=n_genes))
                raw_end[p, k] = np.maximum(1.0, np.round(raw_start[p, k] * factor))
        endpoints = np.stack(
            [transform_log1p(raw_end[p], units="counts") for p in range(n_pairs)], axis=0
        )

        # Construct trajectories of shape (P, steps+1, 2, G):
        # - off: stays at start
        # - fixed: moves 20% toward endpoint + noise
        # - sender_permutation: moves in wrong direction slightly
        # - exchange:
        #     * For aml (k=0): wins on pairs 0, 1, 2 (80% toward endpoint), loses on pair 3 (worse than off)
        #     * For lv10 (k=1): wins on pairs 0, 1 (85% toward endpoint), loses on pairs 2, 3
        off = np.repeat(starts[:, None, :, :], n_steps + 1, axis=1)
        fixed = off.copy()
        sender_perm = off.copy()
        exchange = off.copy()

        for p in range(n_pairs):
            for k in range(n_pop):
                delta = endpoints[p, k] - starts[p, k]
                fixed[p, 1, k] = starts[p, k] + 0.10 * delta
                fixed[p, 2, k] = starts[p, k] + 0.20 * delta
                sender_perm[p, 1, k] = np.maximum(0.0, starts[p, k] - 0.10 * delta)
                sender_perm[p, 2, k] = np.maximum(0.0, starts[p, k] - 0.20 * delta)

                should_win = (k == 0 and p in (0, 1, 2)) or (k == 1 and p in (0, 1))
                if should_win:
                    exchange[p, 1, k] = np.maximum(0.0, starts[p, k] + 0.45 * delta)
                    exchange[p, 2, k] = np.maximum(0.0, starts[p, k] + 0.85 * delta)
                else:
                    # Deliberately push away from endpoint so exchange loses to all controls.
                    exchange[p, 1, k] = np.maximum(0.0, starts[p, k] - 0.80 * delta)
                    exchange[p, 2, k] = np.maximum(0.0, starts[p, k] - 1.60 * delta)

        trajs = {
            "off": off,
            "fixed": fixed,
            "exchange": exchange,
            "sender_permutation": sender_perm,
        }

        batch_npz = tmp_dir / "batch_4pair.npz"
        meta = {
            "model": "google/cellgemma-e4b",
            "channel_preset": "tme31",
            "steps": n_steps,
            "limit": 4096,
            "assay": "direct",
        }
        np.savez_compressed(
            batch_npz,
            genes=np.array(genes),
            populations=np.array(populations),
            pair_ids=np.array(pair_ids),
            metadata=json.dumps(meta),
            **trajs,
        )

        # Write GSE254282-style outcome.tsv with GSM{gsm}:{pop} columns (raw counts).
        col_names: list[str] = []
        col_vectors: list[np.ndarray] = []
        for p_idx, pid in enumerate(pair_ids):
            aml_d, lv10_d = pid.split("__")
            gsm = GSE254282_H24[aml_d][GSE254282_LV10_DONORS.index(lv10_d)]
            for k, pop in enumerate(populations):
                col_names.append(f"GSM{gsm}:{pop}")
                col_vectors.append(raw_end[p_idx, k])

        outcome_tsv = tmp_dir / "outcome.tsv"
        with outcome_tsv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["Geneid", *col_names])
            for g_idx, gid in enumerate(genes):
                writer.writerow([gid, *[int(vec[g_idx]) for vec in col_vectors]])

        # Write day-zero samples.tsv matching GSE254282/inputs/samples.tsv format.
        samples_tsv = tmp_dir / "samples.tsv"
        with samples_tsv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["sample_id", "population", "donor", "time_hours"])
            writer.writerow(["GSM8037176", "lv10", "LV10_072", "0"])
            writer.writerow(["GSM8037177", "lv10", "LV10_2441", "0"])
            writer.writerow(["GSM8037178", "aml", "PAPZCL", "0"])
            writer.writerow(["GSM8037182", "aml", "PARCEV", "0"])

        return batch_npz, outcome_tsv, samples_tsv, trajs, genes, populations, pair_ids, endpoints

    def test_score_4pair_batch_aggregation_and_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (
                batch_npz,
                outcome_tsv,
                samples_tsv,
                trajs,
                genes,
                populations,
                pair_ids,
                endpoints,
            ) = self._make_synthetic_4pair_dataset(tmp_dir)

            report = score_batch_export(
                batch_npz,
                outcome_tsv,
                samples_tsv=samples_tsv,
                units="counts",
                top_k=20,
            )

            self.assertEqual(report["n_pairs"], 4)
            self.assertEqual(report["n_genes"], 60)
            self.assertEqual(report["n_populations"], 2)
            self.assertEqual(
                report["controls"],
                ["off", "scale99", "direct", "fixed", "sender_permutation"],
            )
            # Expected wins: aml wins 3/4, lv10 wins 2/4 -> total 5/8, both-pop pass = 2/4 (pairs 0, 1)
            self.assertEqual(report["overall_strict_gate_wins"], 5)
            self.assertEqual(report["total_pair_populations"], 8)
            self.assertEqual(report["pairs_all_populations_pass"], 2)
            self.assertFalse(report["strict_gate_pass"])

            aml_summary = report["per_population"][0]
            lv10_summary = report["per_population"][1]
            self.assertEqual(aml_summary["population"], "aml")
            self.assertEqual(lv10_summary["population"], "lv10")
            self.assertEqual(aml_summary["strict_gate_wins"], 3)
            self.assertEqual(lv10_summary["strict_gate_wins"], 2)
            for ctrl in ("off", "scale99", "direct", "fixed", "sender_permutation"):
                self.assertEqual(aml_summary["wins_vs_control"][ctrl], 3)
                self.assertEqual(lv10_summary["wins_vs_control"][ctrl], 2)

            # Cross-check exact aggregation against direct score_trajectories calls.
            direct_reports = [
                score_trajectories(
                    {m: arr[p] for m, arr in trajs.items()},
                    endpoints[p],
                    genes,
                    populations,
                    top_k=20,
                )
                for p in range(4)
            ]
            for pop_idx in range(2):
                expected_maes = [
                    dr["per_population"][pop_idx]["metrics"]["exchange"]["full_mae"]
                    for dr in direct_reports
                ]
                expected_sp = [
                    dr["per_population"][pop_idx]["metrics"]["exchange"]["top_500_delta_spearman"]
                    for dr in direct_reports
                ]
                expected_p20 = [
                    dr["per_population"][pop_idx]["metrics"]["exchange"]["precision_at_20"]
                    for dr in direct_reports
                ]
                agg = report["per_population"][pop_idx]["metrics"]["exchange"]
                self.assertAlmostEqual(agg["full_mae"]["mean"], float(np.mean(expected_maes)), places=12)
                self.assertAlmostEqual(agg["full_mae"]["min"], float(np.min(expected_maes)), places=12)
                self.assertAlmostEqual(agg["full_mae"]["max"], float(np.max(expected_maes)), places=12)
                self.assertAlmostEqual(
                    agg["top_500_delta_spearman"]["mean"], float(np.mean(expected_sp)), places=12
                )
                self.assertAlmostEqual(
                    agg["precision_at_20"]["mean"], float(np.mean(expected_p20)), places=12
                )

            md = format_batch_markdown(report)
            self.assertIn("Per-Population Win Counts vs Controls", md)
            self.assertIn("vs sender_permutation", md)
            self.assertIn("PAPZCL__LV10_072", md)

    def test_cli_score_batch_end_to_end_and_explicit_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            batch_npz, outcome_tsv, samples_tsv, _, _, _, pair_ids, _ = (
                self._make_synthetic_4pair_dataset(tmp_dir)
            )
            out_json = tmp_dir / "batch_report.json"
            out_md = tmp_dir / "batch_report.md"

            rc = main([
                "score-batch",
                str(batch_npz),
                str(outcome_tsv),
                "--samples-tsv",
                str(samples_tsv),
                "--top-k",
                "20",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["overall_strict_gate_wins"], 5)
            self.assertEqual(loaded["pair_ids"], pair_ids)
            self.assertIn("Multi-Pair Batch Score (4 pairs x 2 populations)", out_md.read_text(encoding="utf-8"))

            # Also verify explicit mapping JSON works without samples.tsv.
            mapping_json = tmp_dir / "mapping.json"
            mapping_json.write_text(
                json.dumps({
                    "PAPZCL__LV10_072": "GSM8037180",
                    "PAPZCL__LV10_2441": ["GSM8037181:aml", "GSM8037181:lv10"],
                    "PARCEV__LV10_072": {"aml": "GSM8037184:aml", "lv10": "GSM8037184:lv10"},
                    "PARCEV__LV10_2441": "GSM8037185",
                }),
                encoding="utf-8",
            )
            out_json2 = tmp_dir / "batch_report2.json"
            rc2 = main([
                "score-batch",
                str(batch_npz),
                str(outcome_tsv),
                "--mapping-json",
                str(mapping_json),
                "--top-k",
                "20",
                "--out-json",
                str(out_json2),
            ])
            self.assertEqual(rc2, 0)
            loaded2 = json.loads(out_json2.read_text(encoding="utf-8"))
            self.assertEqual(loaded2["overall_strict_gate_wins"], loaded["overall_strict_gate_wins"])

    def test_no_scipy_dependency(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; import benchmarks.replay_cellgemma_offline; "
                "assert not any(m == 'scipy' or m.startswith('scipy.') for m in sys.modules)",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
