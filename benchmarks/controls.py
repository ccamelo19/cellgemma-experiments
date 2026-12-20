"""Freeze numerical controls using only initial expression and public design."""
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

from replay import initial_groups, read_profiles, sample_rows, sha256
from synthetic import State, exact


def predict(initial, design, units):
    profiles = read_profiles(initial, units)
    rows = sample_rows(design)
    groups = initial_groups(rows, profiles)
    patients = {r["sample_id"]: r.get("patient") for r in rows}
    populations = sorted({key[0] for key in groups})
    if len(populations) != 2:
        raise ValueError("Expected two populations")
    horizon = max(int(r["time_hours"]) for r in rows)
    genes = sorted(next(iter(profiles.values())))
    outputs = {}
    for row in rows:
        if row["role"] != "outcome":
            continue
        sample = row["sample_id"]
        arm = row["arm"]
        t = int(row["time_hours"]) / horizon
        if not 0 < t <= 1:
            raise ValueError("Invalid observation time")
        starts = {}
        pooled = {}
        for pop in populations:
            ids = groups.get((pop, arm)) or groups[pop, "shared"]
            matched = [i for i in ids if patients[i] == patients[sample]]
            if not matched:
                raise ValueError(f"Missing baseline for {sample}")
            pooled[pop] = [mean(profiles[i][g] for i in ids) for g in genes]
            starts[pop] = [mean(profiles[i][g] for i in matched) for g in genes]
        target = row["population"]
        index = populations.index(target)
        start = starts[target]
        own = groups.get((target, arm)) or groups[target, "shared"]
        center = [median(profiles[i][g] for i in own) for g in genes]
        models = {"pooled": pooled[target],
                  "independent": [x + (y - x) * (1 - math.exp(-t)) for x, y in zip(start, center)]}
        if patients[sample]:
            models["patient"] = start
        pairs = list(zip(*(starts[p] for p in populations)))
        models["direct"] = [(a + b) / 2 for a, b in pairs]
        for name, forward, reverse in (("exchange", 1, 1), ("first_receives", 1, 0),
                                       ("second_receives", 0, 1)):
            if (forward, reverse)[index] == 0:
                models[name] = start
                continue
            models[name] = [exact(State(a, b, 1, forward, reverse), t)[index] for a, b in pairs]
        outputs[sample] = {"start": start, "models": models}
    return {"genes": genes, "samples": outputs, "populations": populations,
            "units": units, "design": sha256(design), "initial": sha256(initial)}


if __name__ == "__main__":
    result = predict(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    json.dump(result, sys.stdout, allow_nan=False, sort_keys=True)
