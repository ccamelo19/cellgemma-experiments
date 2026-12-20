"""Split a GEO-accession-keyed JSON matrix after verifying exact sample coverage."""
import argparse
import csv
import json
from pathlib import Path


def split_profiles(sample_sheet, profiles):
    samples = list(sample_sheet)
    ids = {row["sample_id"] for row in samples}
    if len(ids) != len(samples) or ids != profiles.keys():
        raise ValueError("Expected one sheet row and one profile per sample")
    inputs, outcomes = {}, {}
    for row in samples:
        sample_id = row["sample_id"]
        role = row["role"]
        time = int(row["time_hours"])
        if role == "initial" and time == 0:
            inputs[sample_id] = profiles[sample_id]
        elif role == "outcome" and time > 0:
            outcomes[sample_id] = profiles[sample_id]
        else:
            raise ValueError(f"Invalid time or role for {sample_id}")
    if not inputs or not outcomes:
        raise ValueError("Both initial and outcome profiles are required")
    return inputs, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sheet", "profiles", "initial", "outcomes"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = (args.sheet, args.profiles, args.initial, args.outcomes)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Use separate paths for every input and output")
    with args.sheet.open(newline="") as sheet:
        parts = split_profiles(csv.DictReader(sheet, delimiter="\t"),
                               json.loads(args.profiles.read_text()))
    for path, part in zip((args.initial, args.outcomes), parts):
        path.write_text(json.dumps(part, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
