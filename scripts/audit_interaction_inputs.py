"""Audit archived v4 inputs and generation completeness without loading a model."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_results.json"


def audit(data):
    groups = defaultdict(Counter)
    pairs = defaultdict(set)
    seen = set()
    totals = Counter()
    for row in data["trajectories"]:
        arm = row["arm"]
        pairs[arm].add(row["pair_idx"])
        key = (arm, row["pair_idx"], row["seed"])
        if key in seen or [h["turn"] for h in row["history"]] != [1, 2, 3]:
            raise ValueError(f"Duplicate trajectory or incomplete turn sequence {key}")
        seen.add(key)
        complete = True
        for h in row["history"]:
            t, x = h["tcell"], h["tumor"]
            signals = set(t["signals_in"])
            counts = Counter(
                turns=1,
                ifng_input=int("IFNG" in signals),
                tgfb1_il10_input=int({"TGFB1", "IL10"} <= signals),
                tcell_truncated=int(t["truncated"]),
                tumor_truncated=int(x["truncated"]),
                skipped=sum(cell["gen_tokens"] == 0 for cell in (t, x)),
                both_complete=int(all(cell["gen_tokens"] > 0 and not cell["truncated"]
                                      for cell in (t, x))),
            )
            complete = complete and bool(counts["both_complete"])
            groups[arm, h["turn"]].update(counts)
            totals.update(counts)
        totals["complete_trajectories"] += int(complete)

    if len(groups) != len(data["summary"]) or not groups:
        raise ValueError("Unexpected summary coverage")
    for summary in data["summary"]:
        key = summary["arm"], summary["turn"]
        c = groups.pop(key)
        for label, field in [("engaged_pct", "ifng_input"), ("escape_pct", "tgfb1_il10_input")]:
            if summary[label] != round(100 * c[field] / c["turns"], 1):
                raise ValueError(f"Input frequency disagrees with {key} {label}")
        if summary["n_pairs"] != c["turns"]:
            raise ValueError(f"Unexpected trajectory count for {key}")
    return dict(totals, trajectories=len(seen), pairs_per_arm={a: len(v) for a, v in pairs.items()})


if __name__ == "__main__":
    print(json.dumps(audit(json.loads(DATA.read_text())), indent=2))
