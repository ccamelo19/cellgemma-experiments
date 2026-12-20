"""Freeze a persistence baseline, then score frozen predictions in a separate step."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_profiles(path, units):
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        _, *samples = next(reader)
        profiles = {sample: {} for sample in samples}
        if not profiles or len(samples) != len(profiles):
            raise ValueError("Expected unique profile IDs")
        genes = set()
        for gene, *values in reader:
            if not gene or gene in genes or len(values) != len(samples):
                raise ValueError(f"Invalid gene row {gene}")
            genes.add(gene)
            for sample, value in zip(samples, values):
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"Invalid expression for {sample}/{gene}")
                profiles[sample][gene] = number
    if not genes:
        raise ValueError("Empty expression matrix")
    for profile in profiles.values():
        total = sum(profile.values())
        if units == "counts" and total == 0:
            raise ValueError("Empty count profile")
        scale = 1_000_000 / total if units == "counts" else 1
        for gene, value in profile.items():
            profile[gene] = math.log1p(scale * value)
    return profiles


def sample_rows(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Repeated sample ID")
    return rows


def initial_groups(rows, profiles):
    groups = {}
    for row in rows:
        if row["role"] == "initial" and row["time_hours"] == "0":
            groups.setdefault((row["population"], row["arm"]), []).append(row["sample_id"])
    ids = {sample for samples in groups.values() for sample in samples}
    if ids != profiles.keys():
        raise ValueError("Initial matrix must contain exactly the initial samples")
    return groups


def freeze(initial, design, units):
    profiles = read_profiles(initial, units)
    groups = initial_groups(sample_rows(design), profiles)
    predictions = []
    for population, arm in sorted(groups):
        ids = groups[population, arm]
        values = {gene: mean(profiles[sample][gene] for sample in ids)
                  for gene in profiles[ids[0]]}
        predictions.append({"population": population, "arm": arm, "source_samples": ids,
                            "initial_expression": values, "predicted_expression": values})
    return {"model": "persistence", "units": units, "input_sha256": sha256(initial),
            "design_sha256": sha256(design), "predictions": predictions}


def evaluate(frozen, outcomes, design):
    if sha256(design) != frozen["design_sha256"]:
        raise ValueError("Design changed after freeze")
    profiles = read_profiles(outcomes, frozen["units"])
    rows = [row for row in sample_rows(design) if row["role"] == "outcome"]
    if {r["sample_id"] for r in rows} != profiles.keys():
        raise ValueError("Outcome matrix must contain exactly the outcome samples")
    prediction = {(r["population"], r["arm"]): r for r in frozen["predictions"]}
    scores = []
    for row in rows:
        population, arm, sample = row["population"], row["arm"], row["sample_id"]
        pred = prediction.get((population, arm)) or prediction[population, "shared"]
        values = pred["predicted_expression"]
        measured = profiles[sample]
        genes = measured.keys()
        if values.keys() != genes or pred["initial_expression"].keys() != genes:
            raise ValueError(f"Expected the entire measured gene panel for {sample}")
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite prediction for {sample}")
        scores.append({"sample_id": sample, "population": population, "arm": arm,
                       "time_hours": int(row["time_hours"]), "genes": len(genes),
                       "measured_genes": len(measured),
                       "mae_log1p": round(mean(abs(values[g] - measured[g]) for g in sorted(genes)), 8)})
    groups = {}
    for row in scores:
        key = row["population"], row["arm"], row["time_hours"]
        groups.setdefault(key, []).append(row["mae_log1p"])
    return {"by_sample": scores, "by_group": [
        {"population": p, "arm": a, "time_hours": t, "n_samples": len(errors),
         "mean_mae_log1p": round(mean(errors), 8)}
        for (p, a, t), errors in sorted(groups.items())
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    predict = stages.add_parser("freeze")
    predict.add_argument("initial", type=Path)
    predict.add_argument("design", type=Path)
    predict.add_argument("destination", type=Path)
    predict.add_argument("--units", choices=("RPKM", "counts"), required=True)
    score = stages.add_parser("score")
    score.add_argument("prediction", type=Path)
    score.add_argument("outcomes", type=Path)
    score.add_argument("design", type=Path)
    score.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        result = freeze(args.initial, args.design, args.units)
    else:
        result = evaluate(json.loads(args.prediction.read_text()), args.outcomes, args.design)
        result["prediction_sha256"] = sha256(args.prediction)
        result["outcome_sha256"] = sha256(args.outcomes)
    with args.destination.open("x") as handle:
        json.dump(result, handle, sort_keys=True, allow_nan=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
