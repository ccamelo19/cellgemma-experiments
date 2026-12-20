"""Verify and partition the GSE264477 GEO processed RPKM matrix."""
import argparse
import csv
import gzip
import hashlib
import math
from pathlib import Path


def column_for(sample):
    cell = {"melanoma": "C", "CD8": "T"}[sample["population"]]
    antigen = "A" if sample["arm"] == "OVA" else ""
    return f"{cell}{sample['time_hours']}{antigen}s{sample['replicate_label']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sheet = Path(__file__).with_name("GSE264477.samples.tsv")
    with sheet.open(newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))
    labels = [column_for(sample) for sample in samples]
    output_rows = {"initial": [], "outcome": []}
    with gzip.open(args.matrix, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if len(set(labels)) != 22 or len(header) != 23 or set(header) != {"Geneid", *labels}:
            raise ValueError("Unexpected GEO sample columns")
        seen = set()
        for row in reader:
            gene = row["Geneid"]
            if not gene or gene in seen or None in row:
                raise ValueError(f"Invalid or repeated gene row: {gene}")
            seen.add(gene)
            for role in output_rows:
                values = [row[label] for label, sample in zip(labels, samples) if sample["role"] == role]
                if not all(math.isfinite(float(v)) and float(v) >= 0 for v in values):
                    raise ValueError(f"Invalid RPKM for {gene}")
                output_rows[role].append([gene, *values])
    if not seen:
        raise ValueError("Empty expression matrix")
    args.destination.mkdir(parents=True, exist_ok=False)
    for role, rows in output_rows.items():
        with (args.destination / f"{role}.tsv").open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["Geneid", *(s["sample_id"] for s in samples if s["role"] == role)])
            writer.writerows(rows)
    print(f"{len(seen)} genes, {len(labels)} samples")
    print(hashlib.sha256(args.matrix.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
