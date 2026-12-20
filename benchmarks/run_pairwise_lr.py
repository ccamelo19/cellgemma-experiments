"""Evaluate the zero-shot PairwiseLROperator on GSE264477 or GSE168405 co-culture replay."""
from __future__ import annotations

import argparse
import csv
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
        "populations": ("CD8", "melanoma"),  # first_receives = CD8, second_receives = melanoma
        "steps": 2,
        "step_hours": {6: 1, 12: 2},
        "dt": 0.5,
        "patient_specific": False,
    },
    "GSE168405": {
        "species": "human",
        "units": "counts",
        "populations": ("epithelial", "stromal"),  # first_receives = epithelial, second_receives = stromal
        "steps": 2,
        "step_hours": {96: 2},
        "dt": 0.5,
        "patient_specific": True,
    },
}


def adjacency_for(dynamics: str) -> np.ndarray:
    if dynamics == "exchange":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    if dynamics == "first_receives":
        return np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    if dynamics == "second_receives":
        return np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    raise ValueError(f"Unknown dynamics: {dynamics}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDY_CONFIG, default="GSE264477")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with initial.tsv and outcome.tsv")
    parser.add_argument("--samples", type=Path, default=None, help="Sample sheet TSV (defaults to study sheet)")
    parser.add_argument("--prior-dir", type=Path, required=True, help="Directory with OmniPath TSVs")
    parser.add_argument("--output", type=Path, required=True, help="Output candidate score TSV")
    parser.add_argument("--predictions-out", type=Path, default=None, help="Optional predicted log1p matrix TSV")
    parser.add_argument("--model", default="pairwise_lr_v2", help="Model name for compare_replay.py")
    parser.add_argument("--dynamics", choices=("exchange", "first_receives", "second_receives"), default="exchange")
    parser.add_argument("--step-scale", type=float, default=0.05)
    parser.add_argument("--damping", type=float, default=0.5)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--saturation", type=float, default=1.0)
    parser.add_argument("--activity-threshold", type=float, default=0.05)
    parser.add_argument("--no-subtract-autocrine", action="store_true")
    parser.add_argument("--no-strict-signs", action="store_true")
    args = parser.parse_args()

    cfg = STUDY_CONFIG[args.study]
    sheet = args.samples or (
        Path(__file__).with_name(f"{args.study}.samples.tsv")
        if args.study == "GSE264477"
        else args.data_dir / "samples.tsv"
    )
    with sheet.open("r", encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))

    init_genes, init_ids, init_mat = load_matrix_tsv(args.data_dir / "initial.tsv", units=cfg["units"])
    out_genes, out_ids, out_mat = load_matrix_tsv(args.data_dir / "outcome.tsv", units=cfg["units"])
    if init_genes != out_genes:
        raise ValueError("Gene panel mismatch between initial.tsv and outcome.tsv")

    sp = cfg["species"]
    priors = PriorGraphs.from_omnipath_tsvs(
        init_genes,
        args.prior_dir / f"omnipath_lr_{sp}.tsv",
        args.prior_dir / f"omnipath_sig_{sp}.tsv",
        args.prior_dir / f"omnipath_grn_{sp}.tsv",
        strict_signs=not args.no_strict_signs,
    )
    print(
        f"[{args.study}/{sp}] Loaded priors on {len(init_genes)} genes: "
        f"{priors.lr_ligands.size} L-R edges, "
        f"{priors.sig_matrix.nnz} signaling edges, "
        f"{priors.grn_matrix.nnz} GRN edges",
        file=sys.stderr,
    )

    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    pop0, pop1 = cfg["populations"]

    op = PairwiseLROperator(
        priors,
        PairwiseLRConfig(
            signaling_hops=args.hops,
            signaling_damping=args.damping,
            step_scale=args.step_scale,
            saturation_scale=args.saturation,
            subtract_autocrine=not args.no_subtract_autocrine,
            activity_threshold=args.activity_threshold,
        ),
    )
    adj = adjacency_for(args.dynamics)

    outcome_samples = [s for s in samples if s["role"] == "outcome"]
    init_samples = [s for s in samples if s["role"] == "initial"]

    # Cache trajectories by (arm, patient) key using arm-specific starts (mouse) or patient starts (human)
    trajectories: dict[tuple[str, str], np.ndarray] = {}
    keys = sorted({
        (s["arm"], s.get("patient", "") if cfg["patient_specific"] else "")
        for s in outcome_samples
    })
    for arm, pat in keys:
        starts = []
        for pop in (pop0, pop1):
            # Match arm + patient if available; fall back to population-only (e.g. shared CD8 start in GSE264477)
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
            starts.append(init_mat[matched].mean(axis=0))
        trajectories[arm, pat] = op.rollout(np.stack(starts), adj, steps=cfg["steps"], dt=cfg["dt"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_vectors: list[np.ndarray] = []
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["population", "arm", "hours", "model", "sample", "genes", "mae"])
        for s in outcome_samples:
            sid = s["sample_id"]
            pop = s["population"]
            hours = int(s["time_hours"])
            pat = s.get("patient", "") if cfg["patient_specific"] else ""
            step_idx = cfg["step_hours"][hours]
            pop_idx = 0 if pop == pop0 else 1
            pred = trajectories[s["arm"], pat][step_idx, pop_idx]
            pred_vectors.append(pred)
            truth = out_mat[out_idx[sid]]
            mae = float(np.mean(np.abs(pred - truth)))
            writer.writerow([pop, s["arm"], hours, args.model, sid, len(init_genes), f"{mae:.8f}"])

    if args.predictions_out is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["Geneid", *(s["sample_id"] for s in outcome_samples)])
            for g_idx, gene in enumerate(init_genes):
                writer.writerow([gene, *(f"{p[g_idx]:.6f}" for p in pred_vectors)])


if __name__ == "__main__":
    main()
