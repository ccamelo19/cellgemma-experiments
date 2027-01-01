"""Universal t=0 two-population expression intake for CellGemma feedback bundles.

Ingests any two-population baseline expression dataset (TSV/CSV gene-by-sample
matrix or JSON mapping ``population -> {gene: value}``), validates finite
nonnegative expression, averages replicates in linear CPM space, guarantees
``np.allclose(np.expm1(cpm_log).sum(1), 1e6)``, canonicalizes gene symbols,
computes SHA-256 hashes, and emits a ``day0.json.gz`` bundle plus structured QC.

Pure NumPy and Python stdlib only (no scipy dependency).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator.cellgemma_loop import CHANNELS
from simulator.pairwise_cytosig import CYTOSIG_LIGAND_ALIASES

VALID_UNITS = ("counts", "tpm", "rpkm", "cpm", "log1p_cpm")
SYMBOL_COLUMN_CANDIDATES = ("symbol", "gene_symbol", "gene_name", "hgnc_symbol", "genesymbol")


def _parse_csv_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _is_json_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".json") or name.endswith(".json.gz")


def _detect_delimiter(path: Path, explicit: str | None = None) -> str:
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
        first_line = handle.readline()
    if "\t" in first_line:
        return "\t"
    if "," in first_line:
        return ","
    return "\t"


def _to_finite_nonneg_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Non-numeric expression value ({value!r}) at {context}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric expression value ({value!r}) at {context}") from exc
    if not np.isfinite(num):
        raise ValueError(f"Non-finite expression value ({num!r}) at {context}")
    if num < 0.0:
        raise ValueError(f"Negative expression value ({num!r}) at {context}")
    return num


def _disambiguate_ids(raw_ids: Sequence[str]) -> list[str]:
    counts: dict[str, int] = {}
    unique_ids: list[str] = []
    for rid in raw_ids:
        seen = counts.get(rid, 0) + 1
        counts[rid] = seen
        unique_ids.append(rid if seen == 1 else f"{rid}#{seen}")
    return unique_ids


def _load_tabular(
    path: Path,
    cols_a: Sequence[str],
    cols_b: Sequence[str],
    id_col: str | None = None,
    symbol_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, list[str], list[str]]:
    if not cols_a or not cols_b:
        raise ValueError("Tabular inputs require both --cols-a and --cols-b")
    if len(set(cols_a)) != len(cols_a):
        raise ValueError("Duplicate sample column in --cols-a")
    if len(set(cols_b)) != len(cols_b):
        raise ValueError("Duplicate sample column in --cols-b")
    overlap = set(cols_a) & set(cols_b)
    if overlap:
        raise ValueError(f"Sample columns overlap between pop A and pop B: {sorted(overlap)}")

    sep = _detect_delimiter(path, delimiter)
    with _open_text(path) as handle:
        reader = csv.reader(handle, delimiter=sep)
        try:
            header = [col.strip() for col in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"Empty input file: {path}") from exc

        if len(header) < 2:
            raise ValueError(f"Expected at least 2 columns in {path}, got {len(header)}")

        col_to_idx: dict[str, int] = {}
        for idx, name in enumerate(header):
            if name not in col_to_idx:
                col_to_idx[name] = idx

        if id_col is not None:
            if id_col not in col_to_idx:
                raise ValueError(f"--id-col '{id_col}' not found in header {header}")
            id_idx = col_to_idx[id_col]
        else:
            id_idx = 0

        missing = [c for c in (*cols_a, *cols_b) if c not in col_to_idx]
        if missing:
            raise ValueError(f"Sample column(s) not found in header: {missing} (available: {header})")

        idx_a = [col_to_idx[c] for c in cols_a]
        idx_b = [col_to_idx[c] for c in cols_b]
        sample_indices = set(idx_a) | set(idx_b)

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

        raw_ids: list[str] = []
        raw_symbols: list[str] = []
        rows_a: list[list[float]] = []
        rows_b: list[list[float]] = []
        expected_len = len(header)

        for row_num, row in enumerate(reader, start=2):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != expected_len:
                raise ValueError(
                    f"Row {row_num} has {len(row)} columns, expected {expected_len}"
                )
            fid = row[id_idx].strip()
            if not fid:
                raise ValueError(f"Empty feature ID at row {row_num}")
            sym = row[sym_idx].strip()
            raw_ids.append(fid)
            raw_symbols.append(sym)
            rows_a.append([
                _to_finite_nonneg_float(row[i].strip(), f"row {row_num} col '{header[i]}'")
                for i in idx_a
            ])
            rows_b.append([
                _to_finite_nonneg_float(row[i].strip(), f"row {row_num} col '{header[i]}'")
                for i in idx_b
            ])

    if not raw_ids:
        raise ValueError(f"No gene rows found in {path}")

    ids = _disambiguate_ids(raw_ids)
    # Transpose to (n_replicates, n_genes)
    mat_a = np.asarray(rows_a, dtype=np.float64).T
    mat_b = np.asarray(rows_b, dtype=np.float64).T
    return ids, raw_symbols, mat_a, mat_b, list(cols_a), list(cols_b)


def _extract_json_replicates(
    data: Mapping[str, Any],
    keys: Sequence[str],
    genes_list: Sequence[str] | None,
) -> tuple[list[dict[str, float]], list[str]]:
    replicates: list[dict[str, float]] = []
    rep_names: list[str] = []

    for key in keys:
        if key not in data:
            raise ValueError(f"Key '{key}' not found in JSON input (available keys: {sorted(data.keys())})")
        entry = data[key]

        if isinstance(entry, Mapping):
            if not entry:
                raise ValueError(f"Empty expression mapping for '{key}'")
            # Check whether nested replicate dicts {rep_name: {gene: val}} or flat {gene: val}
            first_val = next(iter(entry.values()))
            if isinstance(first_val, Mapping):
                for sub_key, sub_map in entry.items():
                    if not isinstance(sub_map, Mapping) or not sub_map:
                        raise ValueError(f"Invalid replicate entry '{key}.{sub_key}'")
                    parsed = {
                        str(g).strip(): _to_finite_nonneg_float(v, f"'{key}.{sub_key}.{g}'")
                        for g, v in sub_map.items()
                    }
                    replicates.append(parsed)
                    rep_names.append(f"{key}:{sub_key}")
            else:
                parsed = {
                    str(g).strip(): _to_finite_nonneg_float(v, f"'{key}.{g}'")
                    for g, v in entry.items()
                }
                replicates.append(parsed)
                rep_names.append(key)
        elif isinstance(entry, list):
            if not entry:
                raise ValueError(f"Empty list for '{key}'")
            if isinstance(entry[0], Mapping):
                for idx, sub_map in enumerate(entry):
                    if not isinstance(sub_map, Mapping) or not sub_map:
                        raise ValueError(f"Invalid replicate dict at '{key}[{idx}]'")
                    parsed = {
                        str(g).strip(): _to_finite_nonneg_float(v, f"'{key}[{idx}].{g}'")
                        for g, v in sub_map.items()
                    }
                    replicates.append(parsed)
                    rep_names.append(f"{key}#{idx + 1}")
            elif genes_list is not None:
                if len(entry) != len(genes_list):
                    raise ValueError(
                        f"Length mismatch for '{key}': got {len(entry)}, expected {len(genes_list)}"
                    )
                parsed = {
                    str(g).strip(): _to_finite_nonneg_float(v, f"'{key}[{idx}]'")
                    for idx, (g, v) in enumerate(zip(genes_list, entry))
                }
                replicates.append(parsed)
                rep_names.append(key)
            else:
                raise ValueError(
                    f"List entry for '{key}' requires either replicate dicts or a top-level 'genes' list"
                )
        else:
            raise ValueError(f"Unsupported JSON entry type for '{key}': {type(entry).__name__}")

    return replicates, rep_names


def _load_json(
    path: Path,
    pop_a: str,
    pop_b: str,
    cols_a: Sequence[str],
    cols_b: Sequence[str],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, list[str], list[str]]:
    with _open_text(path) as handle:
        data = json.load(handle)
    if not isinstance(data, Mapping) or not data:
        raise ValueError(f"Expected non-empty JSON object in {path}")

    keys_a = list(cols_a) if cols_a else [pop_a]
    keys_b = list(cols_b) if cols_b else [pop_b]
    if len(set(keys_a)) != len(keys_a):
        raise ValueError("Duplicate sample key in --cols-a")
    if len(set(keys_b)) != len(keys_b):
        raise ValueError("Duplicate sample key in --cols-b")
    overlap = set(keys_a) & set(keys_b)
    if overlap:
        raise ValueError(f"Sample keys overlap between pop A and pop B: {sorted(overlap)}")

    genes_list = data.get("genes") if isinstance(data.get("genes"), list) else None
    reps_a, names_a = _extract_json_replicates(data, keys_a, genes_list)
    reps_b, names_b = _extract_json_replicates(data, keys_b, genes_list)

    ordered_genes: list[str] = []
    seen_genes: set[str] = set()
    if genes_list is not None:
        for g in genes_list:
            gs = str(g).strip()
            if not gs:
                raise ValueError("Empty gene name in JSON 'genes' list")
            if gs not in seen_genes:
                seen_genes.add(gs)
                ordered_genes.append(gs)
    for rep in (*reps_a, *reps_b):
        for g in rep:
            if not g:
                raise ValueError("Empty gene key in JSON expression mapping")
            if g not in seen_genes:
                seen_genes.add(g)
                ordered_genes.append(g)

    if not ordered_genes:
        raise ValueError(f"No genes found in {path}")

    mat_a = np.asarray(
        [[rep.get(g, 0.0) for g in ordered_genes] for rep in reps_a],
        dtype=np.float64,
    )
    mat_b = np.asarray(
        [[rep.get(g, 0.0) for g in ordered_genes] for rep in reps_b],
        dtype=np.float64,
    )
    ids = _disambiguate_ids(ordered_genes)
    return ids, ordered_genes, mat_a, mat_b, names_a, names_b


def normalize_population(replicates: np.ndarray, units: str, pop_name: str) -> np.ndarray:
    """Validate and average replicates into a single ``log1p(CPM)`` vector summing to 1e6 in linear space."""
    if units not in VALID_UNITS:
        raise ValueError(f"Unsupported units '{units}'; expected one of {VALID_UNITS}")
    arr = np.asarray(replicates, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Population '{pop_name}' expression matrix is empty: shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Population '{pop_name}' contains non-finite values")
    if np.any(arr < 0.0):
        raise ValueError(f"Population '{pop_name}' contains negative values")

    if units == "log1p_cpm":
        with np.errstate(over="ignore"):
            linear = np.expm1(arr)
        if not np.isfinite(linear).all():
            raise ValueError(f"Population '{pop_name}' overflowed expm1() under units='log1p_cpm'")
    else:
        linear = arr

    row_sums = linear.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"Population '{pop_name}' contains an all-zero replicate profile")

    cpm_reps = linear * (1e6 / row_sums)
    mean_cpm = cpm_reps.mean(axis=0)
    total = float(mean_cpm.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Population '{pop_name}' collapsed to an all-zero profile")
    norm_cpm = mean_cpm * (1e6 / total)
    cpm_log = np.log1p(norm_cpm)
    if not np.allclose(np.expm1(cpm_log).sum(), 1e6):
        raise ValueError(f"Normalization check failed for population '{pop_name}'")
    return cpm_log


def canonicalize_symbols(
    raw_symbols: Sequence[str],
    vocab: set[str] | None = None,
) -> tuple[list[str], list[str], int]:
    """Uppercase symbols; mark duplicates and unmapped entries as ``""``."""
    upper = [s.strip().upper() for s in raw_symbols]
    counts = Counter(s for s in upper if s)
    duplicate_syms = sorted(s for s, c in counts.items() if c > 1)
    duplicate_feature_count = sum(c for c in counts.values() if c > 1)
    mapped: list[str] = []
    for sym in upper:
        if not sym or counts[sym] != 1:
            mapped.append("")
        elif vocab is not None and sym not in vocab:
            mapped.append("")
        else:
            mapped.append(sym)
    return mapped, duplicate_syms, duplicate_feature_count


def _load_vocab(vocab_path: Path) -> tuple[set[str], str]:
    raw_bytes = vocab_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    obj = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(obj, Mapping):
        vocab = {str(k).strip().upper() for k in obj.keys() if str(k).strip()}
    elif isinstance(obj, list):
        vocab = {str(k).strip().upper() for k in obj if str(k).strip()}
    else:
        raise ValueError(f"Unsupported vocabulary JSON format in {vocab_path}")
    if not vocab:
        raise ValueError(f"Empty vocabulary in {vocab_path}")
    return vocab, sha


def _channel_strength(ligand_expr: float, receptor_expr: float) -> float:
    return float((ligand_expr / (1.0 + ligand_expr)) * (receptor_expr / (1.0 + receptor_expr)))


def _channel_qc(
    symbols: Sequence[str],
    cpm_log: np.ndarray,
    pop_a: str,
    pop_b: str,
) -> dict[str, Any]:
    sym_to_idx = {s: i for i, s in enumerate(symbols) if s}
    missing_genes: set[str] = set()
    details: list[dict[str, Any]] = []
    present_count = 0

    for lig, rec in CHANNELS:
        l_idx = sym_to_idx.get(lig)
        r_idx = sym_to_idx.get(rec)
        if l_idx is None:
            missing_genes.add(lig)
        if r_idx is None:
            missing_genes.add(rec)
        present = (l_idx is not None) and (r_idx is not None)
        if present:
            present_count += 1
            la, lb = float(cpm_log[0, l_idx]), float(cpm_log[1, l_idx])
            ra, rb = float(cpm_log[0, r_idx]), float(cpm_log[1, r_idx])
            s_a_to_b = _channel_strength(la, rb)
            s_b_to_a = _channel_strength(lb, ra)
            s_b_self = _channel_strength(lb, rb)
            s_a_self = _channel_strength(la, ra)
            net_a_to_b = max(0.0, s_a_to_b - s_b_self)
            net_b_to_a = max(0.0, s_b_to_a - s_a_self)
        else:
            la = float(cpm_log[0, l_idx]) if l_idx is not None else None
            lb = float(cpm_log[1, l_idx]) if l_idx is not None else None
            ra = float(cpm_log[0, r_idx]) if r_idx is not None else None
            rb = float(cpm_log[1, r_idx]) if r_idx is not None else None
            s_a_to_b = s_b_to_a = net_a_to_b = net_b_to_a = None

        details.append({
            "ligand": lig,
            "receptor": rec,
            "ligand_present": l_idx is not None,
            "receptor_present": r_idx is not None,
            "present": present,
            "ligand_expr": {pop_a: la, pop_b: lb},
            "receptor_expr": {pop_a: ra, pop_b: rb},
            "strength_a_to_b": s_a_to_b,
            "strength_b_to_a": s_b_to_a,
            "net_heterotypic_a_to_b": net_a_to_b,
            "net_heterotypic_b_to_a": net_b_to_a,
        })

    return {
        "total": len(CHANNELS),
        "present_count": present_count,
        "complete": present_count == len(CHANNELS),
        "missing_genes": sorted(missing_genes),
        "details": details,
    }


def _find_prior_file(priors_dir: Path, preferred: Sequence[str], globs: Sequence[str]) -> Path | None:
    for name in preferred:
        candidate = priors_dir / name
        if candidate.is_file():
            return candidate
    for pattern in globs:
        matches = sorted(p for p in priors_dir.glob(pattern) if p.is_file())
        if matches:
            return matches[0]
    return None


def _compute_priors_coverage(symbols: Sequence[str], priors_dir: Path) -> dict[str, Any]:
    if not priors_dir.exists() or not priors_dir.is_dir():
        raise FileNotFoundError(f"Priors directory not found: {priors_dir}")

    mapped_set = {s for s in symbols if s}
    cytosig_path = _find_prior_file(
        priors_dir,
        ("cytosig_centroid.tsv", "cytosig.tsv", "CytoSig_centroid.tsv"),
        ("*cytosig*.tsv",),
    )
    lr_path = _find_prior_file(
        priors_dir,
        ("omnipath_lr_human.tsv", "omnipath_lr.tsv", "omnipath_lr_mouse.tsv", "ligrecextra.tsv"),
        ("*omnipath*lr*.tsv", "*ligrec*.tsv"),
    )

    lig_to_receptors: dict[str, set[str]] = {}
    lr_summary: dict[str, Any] = {"file": None}
    if lr_path is not None:
        total_edges = 0
        matched_edges = 0
        matched_ligs: set[str] = set()
        matched_recs: set[str] = set()
        seen_edges: set[tuple[str, str]] = set()
        with lr_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row or None in row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if not src or not tgt or src == tgt:
                    continue
                if (src, tgt) in seen_edges:
                    continue
                seen_edges.add((src, tgt))
                total_edges += 1
                lig_to_receptors.setdefault(src, set()).add(tgt)
                if src in mapped_set and tgt in mapped_set:
                    matched_edges += 1
                    matched_ligs.add(src)
                    matched_recs.add(tgt)
        lr_summary = {
            "file": str(lr_path),
            "total_edges": total_edges,
            "matched_edges": matched_edges,
            "matched_ligands": len(matched_ligs),
            "matched_receptors": len(matched_recs),
        }

    cytosig_summary: dict[str, Any] = {"file": None}
    if cytosig_path is not None:
        with cytosig_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            header = [c.strip() for c in next(reader, [])]
            # Handle optional leading gene-column header if len(row) == len(header)
            first_data = next(reader, None)
            if first_data is None:
                cytokines: list[str] = []
                total_targets = 0
                matched_targets = 0
            else:
                if len(first_data) == len(header):
                    cytokines = header[1:]
                else:
                    cytokines = header
                total_targets = 0
                matched_targets = 0
                for row in (first_data, *reader):
                    if not row:
                        continue
                    gene = row[0].strip().upper()
                    if not gene:
                        continue
                    total_targets += 1
                    if gene in mapped_set:
                        matched_targets += 1

        active_cytokines: list[str] = []
        if lr_path is not None:
            for c_name in cytokines:
                lig_syms = CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),))
                found = False
                for l_sym in lig_syms:
                    if l_sym not in mapped_set:
                        continue
                    if any(r_sym in mapped_set and r_sym != l_sym for r_sym in lig_to_receptors.get(l_sym, ())):
                        found = True
                        break
                if found:
                    active_cytokines.append(c_name)

        cytosig_summary = {
            "file": str(cytosig_path),
            "total_cytokines": len(cytokines),
            "total_target_genes": total_targets,
            "matched_target_genes": matched_targets,
            "cytokines_with_lr_edges": len(active_cytokines) if lr_path is not None else None,
            "active_cytokines": active_cytokines if lr_path is not None else None,
        }

    return {
        "priors_dir": str(priors_dir),
        "omnipath_lr": lr_summary,
        "cytosig": cytosig_summary,
    }


def intake_pair(
    input_path: Path,
    pop_a: str,
    pop_b: str,
    units: str,
    out_path: Path,
    cols_a: Sequence[str] = (),
    cols_b: Sequence[str] = (),
    vocab_path: Path | None = None,
    priors_dir: Path | None = None,
    qc_out: Path | None = None,
    id_col: str | None = None,
    symbol_col: str | None = None,
    delimiter: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a CellGemma day-zero bundle (``.json.gz``) and structured QC report."""
    pop_a = pop_a.strip()
    pop_b = pop_b.strip()
    if not pop_a or not pop_b:
        raise ValueError("--pop-a and --pop-b must be non-empty")
    if pop_a == pop_b:
        raise ValueError(f"--pop-a and --pop-b must be distinct (both are '{pop_a}')")
    if units not in VALID_UNITS:
        raise ValueError(f"Unsupported units '{units}'; expected one of {VALID_UNITS}")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    input_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()

    if _is_json_path(input_path):
        ids, raw_symbols, mat_a, mat_b, donors_a, donors_b = _load_json(
            input_path, pop_a, pop_b, cols_a, cols_b
        )
    else:
        ids, raw_symbols, mat_a, mat_b, donors_a, donors_b = _load_tabular(
            input_path, cols_a, cols_b, id_col=id_col, symbol_col=symbol_col, delimiter=delimiter
        )

    prof_a = normalize_population(mat_a, units, pop_a)
    prof_b = normalize_population(mat_b, units, pop_b)
    cpm_log = np.stack([prof_a, prof_b], axis=0)

    vocab_set: set[str] | None = None
    vocab_sha256: str | None = None
    if vocab_path is not None:
        vocab_set, vocab_sha256 = _load_vocab(vocab_path)

    symbols, duplicate_syms, duplicate_feature_count = canonicalize_symbols(raw_symbols, vocab_set)

    payload: dict[str, Any] = {
        "ids": ids,
        "symbols": symbols,
        "cpm_log": cpm_log.tolist(),
        "donors": [donors_a, donors_b],
        "labels": [pop_a, pop_b],
        "units": units,
        "source_file": input_path.name,
        "input_sha256": input_sha256,
        "vocabulary_sha256": vocab_sha256,
    }

    compressed = gzip.compress(
        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        mtime=0,
    )
    bundle_sha256 = hashlib.sha256(compressed).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compressed)

    mapped_count = sum(1 for s in symbols if s)
    priors_coverage = _compute_priors_coverage(symbols, priors_dir) if priors_dir is not None else None

    qc: dict[str, Any] = {
        "input_path": str(input_path),
        "output_path": str(out_path),
        "units": units,
        "labels": [pop_a, pop_b],
        "donors": [donors_a, donors_b],
        "replicate_counts": {pop_a: len(donors_a), pop_b: len(donors_b)},
        "input_sha256": input_sha256,
        "bundle_sha256": bundle_sha256,
        "vocabulary_sha256": vocab_sha256,
        "gene_count": len(ids),
        "mapped_symbol_count": mapped_count,
        "unmapped_symbol_count": len(ids) - mapped_count,
        "duplicate_symbol_count": duplicate_feature_count,
        "duplicate_symbols": duplicate_syms,
        "cpm_sum_check": {
            pop_a: float(np.expm1(cpm_log[0]).sum()),
            pop_b: float(np.expm1(cpm_log[1]).sum()),
        },
        "zero_expression_fraction": {
            pop_a: float(np.mean(cpm_log[0] == 0.0)),
            pop_b: float(np.mean(cpm_log[1] == 0.0)),
        },
        "channels": _channel_qc(symbols, cpm_log, pop_a, pop_b),
        "priors_coverage": priors_coverage,
    }

    if qc_out is not None:
        qc_out.parent.mkdir(parents=True, exist_ok=True)
        qc_out.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")

    return payload, qc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input TSV/CSV matrix or JSON expression file")
    parser.add_argument("--pop-a", required=True, type=str, help="Label for population A")
    parser.add_argument("--cols-a", default="", type=str, help="Comma-separated sample columns/keys for population A")
    parser.add_argument("--pop-b", required=True, type=str, help="Label for population B")
    parser.add_argument("--cols-b", default="", type=str, help="Comma-separated sample columns/keys for population B")
    parser.add_argument(
        "--units",
        required=True,
        choices=VALID_UNITS,
        help="Input expression units before CPM normalization",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output path for day0.json.gz bundle")
    parser.add_argument(
        "--vocab",
        default=None,
        type=Path,
        help="Optional decoder vocabulary JSON (e.g. mean_delta_global.json); if omitted, maps all unique symbols",
    )
    parser.add_argument(
        "--priors-dir",
        default=None,
        type=Path,
        help="Optional directory with CytoSig/OmniPath TSV priors for coverage reporting",
    )
    parser.add_argument("--qc-out", default=None, type=Path, help="Optional output path for JSON QC summary")
    parser.add_argument("--id-col", default=None, type=str, help="Optional feature ID column name for TSV/CSV")
    parser.add_argument("--symbol-col", default=None, type=str, help="Optional gene symbol column name for TSV/CSV")
    parser.add_argument("--delimiter", default=None, type=str, help="Optional column delimiter override for tabular files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _, qc = intake_pair(
        input_path=args.input,
        pop_a=args.pop_a,
        pop_b=args.pop_b,
        units=args.units,
        out_path=args.out,
        cols_a=_parse_csv_list(args.cols_a),
        cols_b=_parse_csv_list(args.cols_b),
        vocab_path=args.vocab,
        priors_dir=args.priors_dir,
        qc_out=args.qc_out,
        id_col=args.id_col,
        symbol_col=args.symbol_col,
        delimiter=args.delimiter,
    )
    ch = qc["channels"]
    print(
        f"Wrote {qc['output_path']} (SHA-256 {qc['bundle_sha256'][:12]}...): "
        f"{qc['gene_count']} genes, {qc['mapped_symbol_count']} mapped symbols, "
        f"channels {ch['present_count']}/{ch['total']} "
        f"({qc['labels'][0]} x {qc['labels'][1]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
