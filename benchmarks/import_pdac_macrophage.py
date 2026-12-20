"""Partition GSE359667 (mouse PDAC mT3 + BMDM macrophage direct & transwell co-culture)
into zero-leakage initial.tsv, outcome.tsv, and samples.tsv."""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

SAMPLE_SPEC = [
    # Initial monocultures (t=0)
    ("BMDM_Macrophages_alone_rep1", "macrophage", "shared", "initial", 0),
    ("BMDM_Macrophages_alone_rep2", "macrophage", "shared", "initial", 0),
    ("BMDM_Macrophages_alone_rep3", "macrophage", "shared", "initial", 0),
    ("MT3_alone_rep1", "pdac", "shared", "initial", 0),
    ("MT3_alone_rep2", "pdac", "shared", "initial", 0),
    ("MT3_alone_rep3", "pdac", "shared", "initial", 0),
    # Outcome: direct co-culture
    ("Co-culture_Macrophages_rep1", "macrophage", "direct", "outcome", 24),
    ("Co-culture_Macrophages_rep2", "macrophage", "direct", "outcome", 24),
    ("Co-culture_Macrophages_rep3", "macrophage", "direct", "outcome", 24),
    ("Co-culture_MT3_rep1", "pdac", "direct", "outcome", 24),
    ("Co-culture_MT3_rep2", "pdac", "direct", "outcome", 24),
    ("Co-culture_MT3_rep3", "pdac", "direct", "outcome", 24),
    # Outcome: transwell (soluble paracrine only)
    ("Transwell_Macrophage_rep1", "macrophage", "transwell", "outcome", 24),
    ("Transwell_Macrophage_rep2", "macrophage", "transwell", "outcome", 24),
    ("Transwell_Macrophage_rep3", "macrophage", "transwell", "outcome", 24),
    ("Transwell_MT3_rep1", "pdac", "transwell", "outcome", 24),
    ("Transwell_MT3_rep2", "pdac", "transwell", "outcome", 24),
    ("Transwell_MT3_rep3", "pdac", "transwell", "outcome", 24),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to GSE359667_rawcounts_tems.csv.gz")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_cols = [s[0] for s in SAMPLE_SPEC if s[3] == "initial"]
    out_cols = [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"]

    with gzip.open(args.input, "rt", encoding="utf-8", newline="") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        col_idx = {name: i for i, name in enumerate(header)}
        missing = [c for c in init_cols + out_cols if c not in col_idx]
        if missing:
            raise ValueError(f"Missing columns in GSE359667 matrix: {missing}")

        with (
            (args.out_dir / "initial.tsv").open("w", encoding="utf-8", newline="") as fi,
            (args.out_dir / "outcome.tsv").open("w", encoding="utf-8", newline="") as fo,
        ):
            wi = csv.writer(fi, delimiter="\t", lineterminator="\n")
            wo = csv.writer(fo, delimiter="\t", lineterminator="\n")
            wi.writerow(["Geneid", *init_cols])
            wo.writerow(["Geneid", *out_cols])
            n_genes = 0
            for row in reader:
                gene = row[0].strip()
                if not gene:
                    continue
                wi.writerow([gene, *(row[col_idx[c]] for c in init_cols)])
                wo.writerow([gene, *(row[col_idx[c]] for c in out_cols)])
                n_genes += 1

    with (args.out_dir / "samples.tsv").open("w", encoding="utf-8", newline="") as fs:
        ws = csv.writer(fs, delimiter="\t", lineterminator="\n")
        ws.writerow(["sample_id", "population", "arm", "role", "time_hours"])
        for sid, pop, arm, role, hrs in SAMPLE_SPEC:
            ws.writerow([sid, pop, arm, role, hrs])

    print(f"Partitioned GSE359667: {n_genes} genes, {len(init_cols)} initial, {len(out_cols)} outcome -> {args.out_dir}")


if __name__ == "__main__":
    main()
