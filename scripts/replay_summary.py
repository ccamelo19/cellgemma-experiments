"""Check the two published CellGemma score reports and summarize the comparisons."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

REPORTS = Path(__file__).resolve().parents[1] / "benchmarks" / "reports"


def runs():
    """Extract full-precision errors, independently checking recorded decisions."""
    for limit in (2048, 4096):
        report = json.loads((REPORTS / f"cellgemma_{limit}.json").read_text())
        run, score = report["run"], report["score"]
        if run["limit"] != limit or score["n_genes"] != 36601:
            raise ValueError("Unexpected run or panel")
        rows = {}
        for entry in score["per_population"]:
            errors = {k: m["full_mae"] for k, m in entry["metrics"].items()}
            if not all(math.isfinite(x) and x >= 0 for x in errors.values()):
                raise ValueError("Expected finite, non-negative errors")
            best = min(score["controls"], key=errors.get)
            passed = errors["exchange"] < errors[best]
            if (best, passed) != (entry["best_control"], entry["strict_gate_pass"]):
                raise ValueError("Saved control or decision disagrees with errors")
            rows[entry["population"]] = errors
        if list(rows) != score["populations"] or len(rows) != 2:
            raise ValueError("Missing or reordered population")
        yield run, rows


def sensitivity():
    """Re-average archived CytoSig v2 errors under four duplicate handling choices."""
    report = json.loads((REPORTS / "GSE254282.json").read_text())
    duplicates = ("GSM8037185", "GSM8037188")
    for omitted in ((), duplicates[:1], duplicates[1:], duplicates):
        for population in ("aml", "lv10"):
            samples = [row for row in report["samples"] if row["population"] == population
                       and row["sample_id"].split(":")[0] not in omitted]
            if len(samples) != 8 - len(omitted):
                raise ValueError("Unexpected pairing count")
            methods = samples[0]["metrics"]
            errors = {k: mean(row["metrics"][k]["full_mae"] for row in samples) for k in methods}
            candidate = errors.pop("candidate")
            best = min(errors, key=errors.get)
            yield omitted, population, candidate, best, errors[best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true",
                        help="Also check the duplicate in the eight-pair CytoSig report")
    args = parser.parse_args()
    print("GSE254282  |  PAPZCL AML × LV10 072  |  24 h  |  36,601 features")
    print("Full-panel MAE in log1p CPM. Lower is better. A tie fails the strict test.")
    for run, rows in runs():
        print(f"\n{run['limit']:,} tokens · {run['channel_preset']} · "
              f"{run['truncated']}/{run['unique_calls']} generations truncated")
        print("Population      Day zero       Fixed     Two-way    Best control         Verdict")
        for name, errors in rows.items():
            best = min((k for k in errors if k != "exchange"), key=errors.get)
            result = "PASS" if errors["exchange"] < errors[best] else "FAIL"
            print(f"{name:<14} {errors['off']:10.6f}  {errors['fixed']:10.6f}  "
                  f"{errors['exchange']:10.6f}    {best:<7} {errors[best]:.6f}     {result}")
    print("\nBoth runs use the same donor pair. Settings changed alongside the token limit.")
    if args.sensitivity:
        print("\nCytoSig v2 · archived sample scores · duplicate sensitivity")
        print("Omitted                       Group    Two-way     Best control")
        for dropped, group, value, best, control in sensitivity():
            print(f"{', '.join(dropped) or 'None':<29} {group:<6} {value:.7f}   {best:<13} {control:.7f}")


if __name__ == "__main__":
    main()
