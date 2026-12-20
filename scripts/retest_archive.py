"""Rebuild saved prediction scores and check sensitivity to panel coverage."""
import argparse
import json
from pathlib import Path

from audit_saved_runs import decoder_benchmark
from validation_summary import METRICS, condition_errors, summarize


def retest(root, reference):
    validation = root / "validation"
    ranking = json.loads((validation / "tahoe_all_drugs_mhci_ranking.json").read_text())

    def rebuild(panel=None):
        return decoder_benchmark(root / "results", validation, ranking, fixed_panel=panel)

    scores = rebuild()
    # JSON serializes the original tuple-valued conditions as arrays.
    if json.loads(json.dumps(scores, allow_nan=False)) != reference:
        raise ValueError("Rebuilt scores differ from the archive. Check the inputs and revision.")
    common = set.intersection(*(set(row["metrics"]["mean_delta_shared"]["genes"])
                                for row in scores["by_group"]))
    if not common:
        raise ValueError("No common panel")
    original = condition_errors(scores)
    fixed = condition_errors(rebuild(common))
    if original.keys() != fixed.keys():
        raise ValueError("Condition coverage changed")
    reduced = [k for k, row in original.items() if row[0] > len(common)]
    return {
        "common_genes": sorted(common),
        "original": summarize(list(original.values())),
        "common": summarize(list(fixed.values())),
        "reduced_before": summarize([original[k] for k in reduced]) if reduced else None,
        "reduced_after": summarize([fixed[k] for k in reduced]) if reduced else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=METRICS.parents[1] / "experiments/tahoe_drug_screen")
    args = parser.parse_args()
    archive = json.loads(METRICS.read_text())["saved_single_agent_decoder_benchmark"]
    print(json.dumps(retest(args.root, archive), indent=2, allow_nan=False))
