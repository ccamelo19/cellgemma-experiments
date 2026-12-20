"""Summarize archived single-agent errors with equal weight per condition."""
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

METRICS = Path(__file__).with_name("verified_metrics.json")
METHODS = ("raw", "zero", "mean_delta_global")


def condition_errors(archive):
    """Average MAEs across runs of a condition, never select its best run."""
    seen = set()
    panels = {}
    errors = defaultdict(list)
    for row in archive["by_group"]:
        key = tuple(row["condition"])
        identity = (key, row["source_file"], row["regime"])
        if identity in seen:
            raise ValueError("Repeated prediction group")
        seen.add(identity)
        shared = row["metrics"]["mean_delta_shared"]
        genes = tuple(shared["genes"])
        if not genes or len(set(genes)) != len(genes):
            raise ValueError("Invalid gene panel")
        scores = tuple(shared[m]["mae_ln"] for m in METHODS)
        if any(shared[m]["n"] != len(genes) for m in METHODS):
            raise ValueError("Inconsistent coverage")
        if not all(isfinite(v) and v >= 0 for v in scores):
            raise ValueError("Invalid error")
        panel = (genes, scores[1:])
        if panels.setdefault(key, panel) != panel:
            raise ValueError("Gene panel or reference changed within condition")
        errors[key].append(scores[0])
    if (not errors or len(errors) != archive["matched_conditions"]
            or len(seen) != archive["matched_groups"]):
        raise ValueError("Missing prediction groups or conditions")
    return {k: (len(panels[k][0]), mean(values), *panels[k][1]) for k, values in errors.items()}


def summarize(rows):
    _, model, zero, baseline = zip(*rows)
    return {
        "conditions": len(rows),
        "mae_ln": {m: round(mean(values), 6) for m, values in zip(METHODS, (model, zero, baseline))},
        "beats_zero": sum(a < b for a, b in zip(model, zero)),
        "beats_mean": sum(a < b for a, b in zip(model, baseline)),
        "beats_both": sum(a < min(b, c) for a, b, c in zip(model, zero, baseline)),
        "ties_best": sum(a == min(b, c) for a, b, c in zip(model, zero, baseline)),
    }


def report(archive):
    data = condition_errors(archive)
    rows = list(data.values())
    return {
        "matched_groups": archive["matched_groups"],
        "unmatched_groups": len(archive["unmatched_groups"]),
        "overall": summarize(rows),
        "by_panel_size": {n: summarize([r for r in rows if r[0] == n])
                          for n in sorted({r[0] for r in rows})},
        "by_cell_line": {line: summarize([v for k, v in data.items() if k[0] == line])
                         for line in sorted({k[0] for k in data})},
    }


if __name__ == "__main__":
    archive = json.loads(METRICS.read_text())["saved_single_agent_decoder_benchmark"]
    print(json.dumps(report(archive), indent=2, allow_nan=False))
