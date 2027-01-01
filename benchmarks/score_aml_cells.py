"""Attribute mixed 24 h barcodes using fixed day-zero reference directions."""
import argparse
import csv
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import mmread

from import_aml import DAY_ZERO, H24

RAW = "364eb065fd42716cb32e8c09a8e278f5cbe36ad6d23a25c22a74cd90ad23d344"
PIN = "074d20396d5ca0d9458d876990932847d88134639d0044b9902dc89c55934dfb"


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {path}")


def load(folder, gsm, panel):
    def path(kind):
        p, = folder.glob(f"GSM{gsm}_*_{kind}.gz")
        return p

    with gzip.open(path("features.tsv"), "rt") as f:
        if list(csv.reader(f, delimiter="\t")) != panel:
            raise ValueError("Panel mismatch")
    with gzip.open(path("barcodes.tsv"), "rt") as f:
        cells = [line.strip() for line in f]
    with gzip.open(path("matrix.mtx"), "rb") as f:
        counts = mmread(f, spmatrix=False).tocsc()
    if (not all(cells) or len(set(cells)) != len(cells)
            or counts.shape != (len(panel), len(cells))
            or counts.dtype.kind not in "iu" or np.any(counts.data < 0)
            or np.any(counts.sum(axis=0) <= 0)):
        raise ValueError("Invalid library")
    return counts


def unit(x):
    return x / np.linalg.norm(x)


def classify(counts, refs):
    # Cosine of square-root counts, cell norm cancels in comparison.
    scores = counts.sqrt().T @ np.stack(refs, axis=1)
    if np.any(scores[:, 0] == scores[:, 1]):
        raise ValueError("Ambiguous tie")
    return scores.argmax(axis=1)


def main(root, archive):
    bundle = root / "cytosig_v2/forecast.npz"
    check(bundle, PIN)
    with np.load(bundle) as f:
        meta = json.loads(str(f["metadata"]))
    inputs = root / "inputs"
    for name in ("initial.tsv", "inputs.json"):
        check(inputs / name, meta["source_sha256"][name])
    details = json.loads((inputs / "inputs.json").read_text())
    panel = details["features"]
    for name, src in details["files"].items():
        check(root / "day0" / name, src["sha256"])
    with (inputs / "initial.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        names = next(reader)[1:]
        counts = np.array([row[1:] for row in reader], dtype=float).T
    refs = {d: unit(np.mean([unit(np.sqrt(counts[names.index(f"GSM{i}")]))
                             for i in ids], axis=0)) for d, ids in DAY_ZERO.items()}
    groups = (sorted(H24), sorted(set(DAY_ZERO) - set(H24)))
    validation = {}
    for k, group in enumerate(groups):
        for d in group:
            centers = [unit(np.mean([refs[x] for x in g if x != d], axis=0)) for g in groups]
            for i in DAY_ZERO[d]:
                labels = classify(load(root / "day0", i, panel), centers)
                validation[i] = [int((labels == k).sum()), len(labels)]
                print(i, validation[i], flush=True)
    (root / "validation.json").write_text(json.dumps(validation))
    if archive is None:
        return
    if any(correct <= n/2 for correct, n in validation.values()):
        raise ValueError("Failed day-zero majority assignment")
    check(archive, RAW)
    folder = root / "heldout"
    folder.mkdir(mode=0o700)
    profiles = {}
    sizes = {}
    with tarfile.open(archive, "r:") as tar:
        for aml, ids in H24.items():
            for tcell, gsm in zip(groups[1], ids, strict=True):
                for member in tar.getmembers():
                    if member.name.startswith(f"GSM{gsm}_"):
                        if not member.isfile() or Path(member.name).name != member.name:
                            raise ValueError("Unexpected archive member")
                        tar.extract(member, folder, filter="data")
                raw = load(folder, gsm, panel)
                labels = classify(raw, [refs[aml], refs[tcell]])
                for k, pop in enumerate(("aml", "lv10")):
                    key = f"GSM{gsm}:{pop}"
                    sizes[key] = int((labels == k).sum())
                    if not sizes[key]:
                        raise ValueError("Missing population")
                    profiles[key] = np.asarray(raw[:, labels == k].sum(axis=1)).ravel()
                print(gsm, "complete", flush=True)
    with (folder / "outcome.tsv").open("x") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["Geneid", *profiles])
        for feature, row in zip(panel, zip(*profiles.values()), strict=True):
            writer.writerow([feature[0], *row])
    (folder / "sizes.json").write_text(json.dumps(sizes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    main(args.root, args.archive)
