"""Hybrid Mechanistic-Gated SpatialFormer replay evaluator (Phase 3c).

Combines:
  1. Mechanistic PairwiseLROperator (OmniPath heterotypic-minus-autocrine L-R -> signaling -> GRN)
  2. Pretrained SpatialFormer paired MLM deltas (cached from Modal GPU worker)
  3. Uncoupled homeostatic relaxation base (benchmarks/PROTOCOL.md)

A gene moves only when BOTH the mechanistic L-R pathway and SpatialFormer agree on
the sign of the heterotypic shift (dual-support zero-shot consensus gate).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import load_matrix_tsv
from simulator.pairwise_lr import PairwiseLRConfig, PairwiseLROperator, PriorGraphs

STUDY_CONFIG = {
    "GSE264477": {
        "species": "mouse",
        "units": "RPKM",
        "populations": ("CD8", "melanoma"),
        "patient_specific": False,
    },
    "GSE168405": {
        "species": "human",
        "units": "counts",
        "populations": ("epithelial", "stromal"),
        "patient_specific": True,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDY_CONFIG, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--sf-cache", type=Path, required=True, help="Cached SpatialFormer JSON from Modal worker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-out", type=Path, default=None)
    parser.add_argument("--model", default="hybrid_lr_sf")
    parser.add_argument("--step-scale", type=float, default=0.05)
    parser.add_argument("--z-threshold", type=float, default=1.0)
    args = parser.parse_args()

    cfg = STUDY_CONFIG[args.study]
    sheet = (
        Path(__file__).with_name(f"{args.study}.samples.tsv")
        if args.study == "GSE264477"
        else args.data_dir / "samples.tsv"
    )
    with sheet.open("r", encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))

    init_genes, init_ids, init_mat = load_matrix_tsv(args.data_dir / "initial.tsv", units=cfg["units"])
    out_genes, out_ids, out_mat = load_matrix_tsv(args.data_dir / "outcome.tsv", units=cfg["units"])
    if init_genes != out_genes:
        raise ValueError("Gene panel mismatch")

    sp = cfg["species"]
    priors = PriorGraphs.from_omnipath_tsvs(
        init_genes,
        args.prior_dir / f"omnipath_lr_{sp}.tsv",
        args.prior_dir / f"omnipath_sig_{sp}.tsv",
        args.prior_dir / f"omnipath_grn_{sp}.tsv",
        strict_signs=True,
    )
    op = PairwiseLROperator(
        priors,
        PairwiseLRConfig(subtract_autocrine=True, activity_threshold=0.0),
    )

    sf_res = json.loads(args.sf_cache.read_text(encoding="utf-8"))
    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    init_samples = [s for s in samples if s["role"] == "initial"]
    outcome_samples = [s for s in samples if s["role"] == "outcome"]
    pop0, pop1 = cfg["populations"]

    pop_medians: dict[tuple[str, str], np.ndarray] = {}
    for arm in sorted({s["arm"] for s in outcome_samples}):
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop and s["arm"] == arm
            ]
            if not matched:
                matched = [init_idx[s["sample_id"]] for s in init_samples if s["population"] == pop]
            pop_medians[arm, pop] = np.median(init_mat[matched], axis=0)

    keys = sorted({
        (s["arm"], s.get("patient", "") if cfg["patient_specific"] else "")
        for s in outcome_samples
    })
    start_vecs: dict[tuple[str, str, str], np.ndarray] = {}
    lr_drives: dict[str, np.ndarray] = {}
    for arm, pat in keys:
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop
                and (not pat or s.get("patient", "") == pat)
                and s["arm"] == arm
            ]
            if not matched:
                matched = [
                    init_idx[s["sample_id"]]
                    for s in init_samples
                    if s["population"] == pop and (not pat or s.get("patient", "") == pat)
                ]
            start_vecs[arm, pat, pop] = init_mat[matched].mean(axis=0)
        for rec, snd in ((pop0, pop1), (pop1, pop0)):
            pair_key = f"{arm}|{pat}|{rec}<-{arm}|{pat}|{snd}"
            lr_drives[pair_key] = op.pairwise_message(start_vecs[arm, pat, rec], start_vecs[arm, pat, snd])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_vectors: list[np.ndarray] = []
    max_hours = max(int(s["time_hours"]) for s in outcome_samples)
    gated_counts: list[int] = []

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["population", "arm", "hours", "model", "sample", "genes", "mae"])
        for s in outcome_samples:
            sid = s["sample_id"]
            pop = s["population"]
            arm = s["arm"]
            hours = int(s["time_hours"])
            pat = s.get("patient", "") if cfg["patient_specific"] else ""
            partner = pop1 if pop == pop0 else pop0
            pair_key = f"{arm}|{pat}|{pop}<-{arm}|{pat}|{partner}"

            lr_d = lr_drives[pair_key]
            sf_z = np.asarray(sf_res["pairs"][pair_key]["delta_z"], dtype=np.float64)

            time_frac = hours / max_hours
            x0 = start_vecs[arm, pat, pop]
            med = pop_medians[arm, pop]
            base = med + np.exp(-time_frac) * (x0 - med)

            # Dual-support sign consensus gate
            consensus = (
                (x0 > 0.0)
                & (lr_d != 0.0)
                & (np.abs(sf_z) >= args.z_threshold)
                & (np.sign(lr_d) == np.sign(sf_z))
            )
            gated_counts.append(int(consensus.sum()))
            drive = np.where(consensus, np.tanh(sf_z), 0.0)
            pred = np.clip(base + args.step_scale * time_frac * drive, 0.0, 20.0)
            pred_vectors.append(pred)

            truth = out_mat[out_idx[sid]]
            mae = float(np.mean(np.abs(pred - truth)))
            writer.writerow([pop, arm, hours, args.model, sid, len(init_genes), f"{mae:.8f}"])

    print(
        f"[{args.study}] Dual-support gated genes per sample: min={min(gated_counts)}, max={max(gated_counts)}",
        file=sys.stderr,
    )

    if args.predictions_out is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["Geneid", *(s["sample_id"] for s in outcome_samples)])
            for g_idx, gene in enumerate(init_genes):
                writer.writerow([gene, *(f"{p[g_idx]:.6f}" for p in pred_vectors)])


if __name__ == "__main__":
    main()
