"""Evaluate every frozen control on identical outcome samples."""
import csv
import io
import hashlib
from redact_design import redact
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean
from replay import read_profiles, sample_rows, sha256


def metrics(start, predicted, measured):
    if len(start) != len(measured) or len(predicted) != len(measured):
        raise ValueError("Incomplete panel")
    if not all(map(math.isfinite, start + predicted + measured)):
        raise ValueError("Invalid expression")
    x = [p - s for p, s in zip(predicted, start)]
    y = [m - s for m, s in zip(measured, start)]
    rho = None
    if len(set(x)) > 1 and len(set(y)) > 1:
        rho = correlation(x, y, method="ranked")
    agreement = mean((a > 0) == (b > 0) and (a < 0) == (b < 0) for a, b in zip(x, y))
    return mean(abs(a - b) for a, b in zip(predicted, measured)), agreement, rho


def score(frozen, design, outcome):
    filtered = io.StringIO()
    with design.open(newline="") as source:
        redact(source, filtered)
    if frozen["design"] != hashlib.sha256(filtered.getvalue().encode()).hexdigest():
        raise ValueError("Design mismatch")
    measured = read_profiles(outcome, frozen["units"])
    rows = [r for r in sample_rows(design) if r["role"] == "outcome"]
    if measured.keys() != frozen["samples"].keys() or measured.keys() != {r["sample_id"] for r in rows}:
        raise ValueError("Incomplete samples")
    results = []
    for row in rows:
        sample = row["sample_id"]
        if sorted(measured[sample]) != frozen["genes"]:
            raise ValueError("Panel mismatch")
        actual = [measured[sample][g] for g in frozen["genes"]]
        item = frozen["samples"][sample]
        expected = {"pooled", "independent", "direct", "exchange", "first_receives", "second_receives"}
        if row.get("patient"):
            expected.add("patient")
        if item["models"].keys() != expected:
            raise ValueError("Missing or unexpected model")
        for model, values in item["models"].items():
            error, direction, rho = metrics(item["start"], values, actual)
            results.append([row["population"], row["arm"], row["time_hours"], model,
                            sample, len(actual), round(error, 8), round(direction, 8),
                            round(rho, 8) if rho is not None else "NA"])
    return results


if __name__ == "__main__":
    prediction, design, outcome = map(Path, sys.argv[1:])
    results = score(json.loads(prediction.read_text()), design, outcome)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["population", "arm", "hours", "model", "sample", "genes", "mae", "sign", "rho"])
    writer.writerows(results)
    groups = defaultdict(list)
    for row in results:
        groups[tuple(row[:4])].append(row[6])
    print("prediction", sha256(prediction), "outcome", sha256(outcome), file=sys.stderr)
    for key, errors in sorted(groups.items()):
        print(*key, round(mean(errors), 8), min(errors), max(errors), file=sys.stderr)
