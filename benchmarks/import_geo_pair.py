"""Universal NCBI GEO expression matrix adapter for CellGemma intake & holdout split.

Wraps ``benchmarks/intake_pair.py`` to ingest common NCBI GEO supplementary
expression tables (``.tsv``, ``.tsv.gz``, ``.csv``, ``.csv.gz``, ``.txt``,
``.txt.gz``) with:
  - Quoted headers and fields
  - Leading/trailing comment lines starting with ``#`` or ``!`` (e.g. GEO series
    matrix metadata headers and ``!series_matrix_table_begin/end`` markers)
  - Automatic or explicit gene ID and symbol columns (including R ``write.csv``
    unnamed first columns)
  - Ensembl version stripping (e.g. ``ENSG00000141510.16`` -> ``ENSG00000141510``)
  - Optional mouse-to-human uppercase symbol mapping (``--species mouse|human``)

Splits a single GEO matrix cleanly into:
  1. Frozen ``day0.json.gz`` (via ``intake_pair.intake_pair()``, using ONLY
     ``--t0-pop-a-cols`` and ``--t0-pop-b-cols``) compatible with
     ``simulator.cellgemma_loop.prepare_channels()`` and
     ``notebooks/build_feedback.py --bundle``.
  2. Optional held-out ``endpoint.npz`` (ONLY when ``--holdout-pop-a-cols``,
     ``--holdout-pop-b-cols``, and ``--holdout-out`` are provided), written to a
     separate directory with its own SHA-256 and aligned gene panel for
     ``benchmarks/score_cellgemma.score_trajectories()``.

Pure NumPy and Python stdlib only (no scipy dependency).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.intake_pair import (
    SYMBOL_COLUMN_CANDIDATES,
    VALID_UNITS,
    _open_text,
    _parse_csv_list,
    _to_finite_nonneg_float,
    intake_pair,
    normalize_population,
)

VALID_SPECIES = ("human", "mouse")
ENSEMBL_VERSION_RE = re.compile(r"^(ENS[A-Z]*[GTP]\d+)\.\d+$", re.IGNORECASE)


def strip_ensembl_version(identifier: str) -> tuple[str, bool]:
    """Strip ``.version`` suffix from Ensembl gene/transcript/protein IDs."""
    text = identifier.strip()
    match = ENSEMBL_VERSION_RE.match(text)
    if match:
        return match.group(1).upper(), True
    return text, False


def map_symbol_for_species(symbol: str, species: str) -> str:
    """Normalize gene symbol according to species (uppercase mapping for mouse)."""
    if species not in VALID_SPECIES:
        raise ValueError(f"Unsupported species '{species}'; expected one of {VALID_SPECIES}")
    cleaned, _ = strip_ensembl_version(symbol)
    if species == "mouse":
        return cleaned.upper()
    return cleaned


def _iter_non_comment_lines(handle: io.TextIOBase) -> Iterator[tuple[int, str]]:
    """Yield ``(1-indexed physical line number, line)`` skipping blank and ``#``/``!`` lines."""
    for line_num, line in enumerate(handle, start=1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("!"):
            continue
        yield line_num, line


def _detect_geo_delimiter(path: Path, explicit: str | None = None) -> str:
    if explicit is not None:
        return "\t" if explicit == "\\t" else explicit
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".csv"):
        return ","
    if name.endswith(".tsv") or name.endswith(".tab"):
        return "\t"
    with _open_text(path) as handle:
        for _, line in _iter_non_comment_lines(handle):
            if "\t" in line:
                return "\t"
            if "," in line:
                return ","
            break
    return "\t"


def _parse_geo_table(
    input_path: Path,
    t0_cols_a: Sequence[str],
    t0_cols_b: Sequence[str],
    holdout_cols_a: Sequence[str] = (),
    holdout_cols_b: Sequence[str] = (),
    id_col: str | None = None,
    symbol_col: str | None = None,
    delimiter: str | None = None,
    species: str = "human",
) -> dict[str, Any]:
    if not t0_cols_a or not t0_cols_b:
        raise ValueError("Both --t0-pop-a-cols and --t0-pop-b-cols are required")
    if species not in VALID_SPECIES:
        raise ValueError(f"Unsupported species '{species}'; expected one of {VALID_SPECIES}")

    has_holdout = bool(holdout_cols_a) or bool(holdout_cols_b)
    if has_holdout and (not holdout_cols_a or not holdout_cols_b):
        raise ValueError("Holdout export requires both --holdout-pop-a-cols and --holdout-pop-b-cols")

    for label, cols in (
        ("--t0-pop-a-cols", t0_cols_a),
        ("--t0-pop-b-cols", t0_cols_b),
        ("--holdout-pop-a-cols", holdout_cols_a),
        ("--holdout-pop-b-cols", holdout_cols_b),
    ):
        if len(set(cols)) != len(cols):
            raise ValueError(f"Duplicate sample column in {label}")

    t0_overlap = set(t0_cols_a) & set(t0_cols_b)
    if t0_overlap:
        raise ValueError(f"t0 sample columns overlap between pop A and pop B: {sorted(t0_overlap)}")

    if has_holdout:
        ho_overlap = set(holdout_cols_a) & set(holdout_cols_b)
        if ho_overlap:
            raise ValueError(
                f"Holdout sample columns overlap between pop A and pop B: {sorted(ho_overlap)}"
            )
        leakage = (set(t0_cols_a) | set(t0_cols_b)) & (set(holdout_cols_a) | set(holdout_cols_b))
        if leakage:
            raise ValueError(
                f"Sample column(s) appear in both t0 and holdout (leakage): {sorted(leakage)}"
            )

    sep = _detect_geo_delimiter(input_path, delimiter)

    comment_lines_skipped = 0
    ensembl_versions_stripped = 0

    with _open_text(input_path) as handle:
        filtered_lines: list[str] = []
        line_numbers: list[int] = []
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.lstrip()
            if not stripped:
                continue
            if stripped.startswith("#") or stripped.startswith("!"):
                comment_lines_skipped += 1
                continue
            filtered_lines.append(raw_line)
            line_numbers.append(line_num)

    if not filtered_lines:
        raise ValueError(f"No data rows found in GEO matrix: {input_path}")

    reader = csv.reader(filtered_lines, delimiter=sep)
    header = [col.strip() for col in next(reader)]
    if len(header) < 2:
        raise ValueError(f"Expected at least 2 columns in {input_path}, got {len(header)}")

    col_to_idx: dict[str, int] = {}
    for idx, name in enumerate(header):
        if name and name not in col_to_idx:
            col_to_idx[name] = idx

    if id_col is not None:
        if id_col not in col_to_idx:
            raise ValueError(f"--id-col '{id_col}' not found in header {header}")
        id_idx = col_to_idx[id_col]
    else:
        id_idx = 0

    requested_cols = [*t0_cols_a, *t0_cols_b, *holdout_cols_a, *holdout_cols_b]
    missing = [c for c in requested_cols if c not in col_to_idx]
    if missing:
        raise ValueError(f"Sample column(s) not found in header: {missing} (available: {header})")

    idx_t0_a = [col_to_idx[c] for c in t0_cols_a]
    idx_t0_b = [col_to_idx[c] for c in t0_cols_b]
    idx_ho_a = [col_to_idx[c] for c in holdout_cols_a]
    idx_ho_b = [col_to_idx[c] for c in holdout_cols_b]
    sample_indices = set(idx_t0_a) | set(idx_t0_b) | set(idx_ho_a) | set(idx_ho_b)

    if symbol_col is not None:
        if symbol_col not in col_to_idx:
            raise ValueError(f"--symbol-col '{symbol_col}' not found in header {header}")
        sym_idx = col_to_idx[symbol_col]
    else:
        sym_idx = id_idx
        for idx, name in enumerate(header):
            if idx != id_idx and idx not in sample_indices and name.lower() in SYMBOL_COLUMN_CANDIDATES:
                sym_idx = idx
                break

    expected_len = len(header)
    raw_ids: list[str] = []
    mapped_symbols: list[str] = []
    t0_rows: list[list[str]] = []
    ho_rows_a: list[list[float]] = []
    ho_rows_b: list[list[float]] = []

    for row_idx, row in enumerate(reader):
        phys_line = line_numbers[row_idx + 1] if (row_idx + 1) < len(line_numbers) else row_idx + 2
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != expected_len:
            raise ValueError(
                f"Line {phys_line} has {len(row)} columns, expected {expected_len}"
            )
        fid_clean, stripped_id = strip_ensembl_version(row[id_idx])
        if stripped_id:
            ensembl_versions_stripped += 1
        if not fid_clean:
            raise ValueError(f"Empty feature ID at line {phys_line}")

        sym_raw = row[sym_idx]
        if sym_idx != id_idx:
            sym_no_ver, stripped_sym = strip_ensembl_version(sym_raw)
            if stripped_sym:
                ensembl_versions_stripped += 1
            sym_clean = map_symbol_for_species(sym_no_ver, species)
        else:
            sym_clean = map_symbol_for_species(fid_clean, species)

        # Validate t0 cells early so errors report the original GEO physical line number
        t0_vals_a = [
            _to_finite_nonneg_float(row[i].strip(), f"line {phys_line} col '{header[i]}'")
            for i in idx_t0_a
        ]
        t0_vals_b = [
            _to_finite_nonneg_float(row[i].strip(), f"line {phys_line} col '{header[i]}'")
            for i in idx_t0_b
        ]

        raw_ids.append(fid_clean)
        mapped_symbols.append(sym_clean)
        t0_rows.append([
            fid_clean,
            sym_clean,
            *(repr(v) for v in t0_vals_a),
            *(repr(v) for v in t0_vals_b),
        ])

        if has_holdout:
            ho_rows_a.append([
                _to_finite_nonneg_float(row[i].strip(), f"line {phys_line} col '{header[i]}'")
                for i in idx_ho_a
            ])
            ho_rows_b.append([
                _to_finite_nonneg_float(row[i].strip(), f"line {phys_line} col '{header[i]}'")
                for i in idx_ho_b
            ])

    if not raw_ids:
        raise ValueError(f"No gene rows found in GEO matrix: {input_path}")

    return {
        "t0_rows": t0_rows,
        "ho_mat_a": np.asarray(ho_rows_a, dtype=np.float64).T if has_holdout else None,
        "ho_mat_b": np.asarray(ho_rows_b, dtype=np.float64).T if has_holdout else None,
        "comment_lines_skipped": comment_lines_skipped,
        "ensembl_versions_stripped": ensembl_versions_stripped,
        "detected_delimiter": sep,
    }


def import_geo_pair(
    input_path: Path,
    pop_a: str,
    pop_b: str,
    t0_pop_a_cols: Sequence[str],
    t0_pop_b_cols: Sequence[str],
    units: str,
    out_path: Path,
    species: str = "human",
    holdout_pop_a_cols: Sequence[str] = (),
    holdout_pop_b_cols: Sequence[str] = (),
    holdout_out: Path | None = None,
    vocab_path: Path | None = None,
    priors_dir: Path | None = None,
    qc_out: Path | None = None,
    id_col: str | None = None,
    symbol_col: str | None = None,
    delimiter: str | None = None,
) -> dict[str, Any]:
    """Import a GEO expression matrix into frozen ``day0.json.gz`` and optional ``endpoint.npz``."""
    if not input_path.is_file():
        raise FileNotFoundError(f"GEO input file not found: {input_path}")
    if units not in VALID_UNITS:
        raise ValueError(f"Unsupported units '{units}'; expected one of {VALID_UNITS}")
    if species not in VALID_SPECIES:
        raise ValueError(f"Unsupported species '{species}'; expected one of {VALID_SPECIES}")

    has_holdout_cols = bool(holdout_pop_a_cols) or bool(holdout_pop_b_cols)
    if has_holdout_cols and holdout_out is None:
        raise ValueError("--holdout-out directory is required when holdout columns are specified")
    if holdout_out is not None and not has_holdout_cols:
        raise ValueError("--holdout-pop-a-cols and --holdout-pop-b-cols are required when --holdout-out is set")
    if holdout_out is not None and holdout_out.resolve() == out_path.parent.resolve():
        raise ValueError(
            "--holdout-out must be a separate directory from --out's parent directory "
            "to prevent t=0 and endpoint co-location"
        )

    geo_input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()

    parsed = _parse_geo_table(
        input_path=input_path,
        t0_cols_a=t0_pop_a_cols,
        t0_cols_b=t0_pop_b_cols,
        holdout_cols_a=holdout_pop_a_cols,
        holdout_cols_b=holdout_pop_b_cols,
        id_col=id_col,
        symbol_col=symbol_col,
        delimiter=delimiter,
        species=species,
    )

    # Write a clean t0-only TSV in a temporary directory and delegate to intake_pair
    # so day0.json.gz is 100% compatible with cellgemma_loop and build_feedback.py
    # and never touches holdout columns.
    with tempfile.TemporaryDirectory() as tmp_dir:
        t0_tsv = Path(tmp_dir) / "t0_clean.tsv"
        with t0_tsv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["feature_id", "symbol", *t0_pop_a_cols, *t0_pop_b_cols])
            writer.writerows(parsed["t0_rows"])

        payload, qc = intake_pair(
            input_path=t0_tsv,
            pop_a=pop_a,
            pop_b=pop_b,
            units=units,
            out_path=out_path,
            cols_a=list(t0_pop_a_cols),
            cols_b=list(t0_pop_b_cols),
            vocab_path=vocab_path,
            priors_dir=priors_dir,
            qc_out=None,
            id_col="feature_id",
            symbol_col="symbol",
            delimiter="\t",
        )

    qc["geo_adapter"] = {
        "geo_input_path": str(input_path),
        "geo_input_sha256": geo_input_sha256,
        "species": species,
        "ortholog_mapping": "uppercase" if species == "mouse" else "none",
        "ensembl_versions_stripped": parsed["ensembl_versions_stripped"],
        "comment_lines_skipped": parsed["comment_lines_skipped"],
        "detected_delimiter": parsed["detected_delimiter"],
    }

    if qc_out is not None:
        qc_out.parent.mkdir(parents=True, exist_ok=True)
        qc_out.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")

    holdout_info: dict[str, Any] | None = None
    if holdout_out is not None:
        holdout_out.mkdir(parents=True, exist_ok=True)
        prof_a = normalize_population(parsed["ho_mat_a"], units, f"{pop_a} (holdout)")
        prof_b = normalize_population(parsed["ho_mat_b"], units, f"{pop_b} (holdout)")
        endpoint_cpm_log = np.stack([prof_a, prof_b], axis=0)

        endpoint_path = holdout_out / "endpoint.npz"
        endpoint_meta = {
            "source_file": input_path.name,
            "geo_input_sha256": geo_input_sha256,
            "units": units,
            "species": species,
            "populations": payload["labels"],
            "holdout_cols": [list(holdout_pop_a_cols), list(holdout_pop_b_cols)],
            "gene_count": len(payload["ids"]),
        }
        np.savez_compressed(
            endpoint_path,
            cpm_log=endpoint_cpm_log,
            genes=np.asarray(payload["ids"], dtype=str),
            symbols=np.asarray(payload["symbols"], dtype=str),
            populations=np.asarray(payload["labels"], dtype=str),
            metadata=np.asarray(json.dumps(endpoint_meta, separators=(",", ":")), dtype=str),
        )
        endpoint_sha256 = hashlib.sha256(endpoint_path.read_bytes()).hexdigest()

        sha_path = holdout_out / "endpoint.sha256"
        sha_path.write_text(f"{endpoint_sha256}  {endpoint_path.name}\n", encoding="utf-8")

        holdout_info = {
            "endpoint_path": str(endpoint_path),
            "endpoint_sha256": endpoint_sha256,
            "sha256_file": str(sha_path),
            "populations": payload["labels"],
            "holdout_cols": {
                payload["labels"][0]: list(holdout_pop_a_cols),
                payload["labels"][1]: list(holdout_pop_b_cols),
            },
            "gene_count": len(payload["ids"]),
            "cpm_sum_check": {
                payload["labels"][0]: float(np.expm1(endpoint_cpm_log[0]).sum()),
                payload["labels"][1]: float(np.expm1(endpoint_cpm_log[1]).sum()),
            },
        }
        (holdout_out / "endpoint_qc.json").write_text(
            json.dumps(holdout_info, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "payload": payload,
        "qc": qc,
        "holdout": holdout_info,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input GEO matrix (.tsv, .tsv.gz, .csv, .csv.gz, .txt, .txt.gz)",
    )
    parser.add_argument("--pop-a", required=True, type=str, help="Label for population A")
    parser.add_argument(
        "--t0-pop-a-cols",
        required=True,
        type=str,
        help="Comma-separated t=0 sample columns for population A",
    )
    parser.add_argument("--pop-b", required=True, type=str, help="Label for population B")
    parser.add_argument(
        "--t0-pop-b-cols",
        required=True,
        type=str,
        help="Comma-separated t=0 sample columns for population B",
    )
    parser.add_argument(
        "--units",
        required=True,
        choices=VALID_UNITS,
        help="Input expression units before CPM normalization",
    )
    parser.add_argument(
        "--species",
        default="human",
        choices=VALID_SPECIES,
        help="Species of input symbols ('mouse' applies uppercase symbol mapping)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path for frozen day0.json.gz bundle",
    )
    parser.add_argument(
        "--holdout-pop-a-cols",
        default="",
        type=str,
        help="Optional comma-separated held-out endpoint columns for population A",
    )
    parser.add_argument(
        "--holdout-pop-b-cols",
        default="",
        type=str,
        help="Optional comma-separated held-out endpoint columns for population B",
    )
    parser.add_argument(
        "--holdout-out",
        default=None,
        type=Path,
        help="Separate output directory for held-out endpoint.npz and SHA-256",
    )
    parser.add_argument(
        "--vocab",
        default=None,
        type=Path,
        help="Optional decoder vocabulary JSON (e.g. mean_delta_global.json)",
    )
    parser.add_argument(
        "--priors-dir",
        default=None,
        type=Path,
        help="Optional directory with CytoSig/OmniPath TSV priors for coverage reporting",
    )
    parser.add_argument(
        "--qc-out",
        default=None,
        type=Path,
        help="Optional output path for t=0 JSON QC summary",
    )
    parser.add_argument("--id-col", default=None, type=str, help="Optional feature ID column name")
    parser.add_argument("--symbol-col", default=None, type=str, help="Optional gene symbol column name")
    parser.add_argument("--delimiter", default=None, type=str, help="Optional delimiter override")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = import_geo_pair(
        input_path=args.input,
        pop_a=args.pop_a,
        pop_b=args.pop_b,
        t0_pop_a_cols=_parse_csv_list(args.t0_pop_a_cols),
        t0_pop_b_cols=_parse_csv_list(args.t0_pop_b_cols),
        units=args.units,
        out_path=args.out,
        species=args.species,
        holdout_pop_a_cols=_parse_csv_list(args.holdout_pop_a_cols),
        holdout_pop_b_cols=_parse_csv_list(args.holdout_pop_b_cols),
        holdout_out=args.holdout_out,
        vocab_path=args.vocab,
        priors_dir=args.priors_dir,
        qc_out=args.qc_out,
        id_col=args.id_col,
        symbol_col=args.symbol_col,
        delimiter=args.delimiter,
    )
    qc = result["qc"]
    ch = qc["channels"]
    print(
        f"Wrote {qc['output_path']} (SHA-256 {qc['bundle_sha256'][:12]}...): "
        f"{qc['gene_count']} genes, {qc['mapped_symbol_count']} mapped symbols, "
        f"channels {ch['present_count']}/{ch['total']} "
        f"[{args.species}, {qc['labels'][0]} x {qc['labels'][1]}]"
    )
    if result["holdout"] is not None:
        ho = result["holdout"]
        print(
            f"Wrote holdout {ho['endpoint_path']} "
            f"(SHA-256 {ho['endpoint_sha256'][:12]}...)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
