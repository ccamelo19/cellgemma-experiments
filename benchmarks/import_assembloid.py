"""Aggregate GSE168405 counts by sample and broad population, then split timepoints."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

POPULATION = {f"EpS{i}": "epithelial" for i in range(1, 6)}
POPULATION.update({f"SS{i}": "stromal" for i in range(1, 6)})


def import_counts(counts, metadata, destination):
    with gzip.open(metadata, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    cells = {r["Cell"]: r for r in rows}
    if len(cells) != len(rows):
        raise ValueError("Repeated cell in metadata")
    grouped = defaultdict(list)
    excluded = Counter()
    tables = {"Day0": [], "Day4": []}
    with gzip.open(counts, "rt", newline="") as handle:
        reader = csv.reader(handle)
        _, *header = next(reader)
        if len(header) != len(cells) or set(header) != cells.keys():
            raise ValueError("Count columns and metadata must match exactly")
        for idx, cell_id in enumerate(header, 1):
            row = cells[cell_id]
            stage, cluster = row["Treatment"], row["Cluster"]
            if stage not in (*tables, "Day4+dasatinib") or cluster not in (*POPULATION, "TP"):
                raise ValueError(f"Unknown treatment or cluster: {stage}, {cluster}")
            if stage not in tables or cluster == "TP":
                excluded[stage, cluster] += 1
                continue
            key = stage, row["Patient"], row["SampleName"], POPULATION[cluster]
            grouped[key].append(idx)
        ordered = sorted(grouped)
        ids = {key: f"{key[2]}:{key[3]}" for key in ordered}
        if len(set(ids.values())) != len(ids):
            raise ValueError("Sample and population must uniquely identify a profile")
        genes = set()
        for row in reader:
            if len(row) != len(header) + 1 or not row[0] or row[0] in genes:
                raise ValueError("Invalid or duplicate gene row")
            genes.add(row[0])
            values = [0, *map(int, row[1:])]
            if min(values) < 0:
                raise ValueError("Negative count")
            totals = {key: sum(values[i] for i in grouped[key]) for key in ordered}
            for stage, table in tables.items():
                table.append([row[0], *(totals[key] for key in ordered if key[0] == stage)])
    if not genes or any(not any(key[0] == stage for key in ordered) for stage in tables):
        raise ValueError("Expected genes and samples at both timepoints")
    destination.mkdir(parents=True, exist_ok=False)
    for stage, role in (("Day0", "initial"), ("Day4", "outcome")):
        keys = [key for key in ordered if key[0] == stage]
        with (destination / f"{role}.tsv").open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["Geneid", *(ids[key] for key in keys)])
            writer.writerows(tables[stage])
    with (destination / "samples.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["sample_id", "population", "arm", "time_hours", "patient", "n_cells", "role"])
        for stage, patient, sample, population in ordered:
            writer.writerow([ids[stage, patient, sample, population], population, "standard",
                             0 if stage == "Day0" else 96, patient,
                             len(grouped[stage, patient, sample, population]),
                             "initial" if stage == "Day0" else "outcome"])
    summary = {"genes": len(genes), "profiles": len(grouped),
               "excluded_cells": {f"{stage}/{cluster}": n for (stage, cluster), n in sorted(excluded.items())}}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("counts", "metadata", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import_counts(args.counts, args.metadata, args.destination)
