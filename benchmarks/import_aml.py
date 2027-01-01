"""GSE254282 day-zero import only. Never enumerate or open 24 h libraries.

Supply extracted GEO 10x files in one flat directory outside git. Keep each
day-zero replicate separate. Counts remain unnormalized until log1p CPM.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread

# GEO series sample titles. PARCHW replicate 1 follows both co-cultures.
DAY_ZERO = {
    "LV10_072": (8037176,), "LV10_2441": (8037177,),
    "PAPZCL": (8037178, 8037179), "PARCEV": (8037182, 8037183),
    "PARCHW": (8037189, 8037186), "PATISD": (8037190, 8037191),
}
# In LV10_072, LV10_2441 order. Metadata only.
H24 = {"PAPZCL": (8037180, 8037181), "PARCEV": (8037184, 8037185),
       "PARCHW": (8037187, 8037188), "PATISD": (8037192, 8037193)}


def read_start(folder, gsm, sources):
    def source(suffix):
        matches = list(folder.glob(f"GSM{gsm}_*_{suffix}.gz"))
        if len(matches) != 1 or matches[0].is_symlink():
            raise ValueError(f"Expected one regular GSM{gsm} {suffix} file")
        path = matches[0]
        with path.open("rb") as f:
            sources[path.name] = dict(bytes=path.stat().st_size,
                                      sha256=hashlib.file_digest(f, "sha256").hexdigest())
        return path

    with gzip.open(source("features.tsv"), "rt") as f:
        features = list(csv.reader(f, delimiter="\t"))
    if not features or any(len(r) != 3 or not r[0] or not r[1] or
                           r[2] != "Gene Expression" for r in features):
        raise ValueError("Expected 10x gene expression features")
    if len({r[0] for r in features}) != len(features):
        raise ValueError("Repeated feature ID")
    with gzip.open(source("barcodes.tsv"), "rt") as f:
        barcodes = [line.strip() for line in f]
    if not all(barcodes) or len(set(barcodes)) != len(barcodes):
        raise ValueError("Invalid barcode panel")
    with gzip.open(source("matrix.mtx"), "rb") as f:
        matrix = mmread(f, spmatrix=False)
    if (matrix.shape != (len(features), len(barcodes)) or
            matrix.dtype.kind not in "iu" or not hasattr(matrix, "tocoo") or
            np.any(matrix.data < 0) or matrix.sum() <= 0):
        raise ValueError("Invalid count matrix")
    return features, np.asarray(matrix.sum(axis=1, dtype=np.int64)).ravel()


def import_initial(folder, dest):
    panel = None
    sources, profiles, samples = {}, {}, []
    for donor, ids in DAY_ZERO.items():
        for number in ids:
            features, counts = read_start(folder, number, sources)
            if panel is None:
                panel = features
            if features != panel:
                raise ValueError("Mismatched feature panel or order")
            sample = f"GSM{number}"
            profiles[sample] = counts
            samples.append((sample, "aml" if donor in H24 else "lv10", donor, 0))
    dest.mkdir(mode=0o700)
    with (dest / "initial.tsv").open("x") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["Geneid", *profiles])
        for feature, values in zip(panel, zip(*profiles.values()), strict=True):
            writer.writerow([feature[0], *values])
    with (dest / "samples.tsv").open("x") as f:
        csv.writer(f, delimiter="\t").writerows([
            ("sample_id", "population", "donor", "time_hours"), *samples])
    # Preserve stable IDs for scoring even when multiple IDs share a symbol.
    (dest / "inputs.json").write_text(json.dumps(dict(features=panel, files=sources)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    import_initial(args.folder, args.dest)
