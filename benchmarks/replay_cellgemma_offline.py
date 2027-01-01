"""Offline CellGemma generation audit and multi-pair batch scorer.

Pure NumPy + Python stdlib only (no ``scipy`` dependency).

Capabilities:
  1. ``audit_generations(npz_path)``: inspects ``metadata["generations"]`` in a
     frozen CellGemma ``.npz`` export (or JSON cache) for token counts, signed
     ``+/-GENE`` word statistics, duplicate loops, conflicting-sign genes, first
     duplicate word index, and ``unique_word_ratio``.
  2. ``score_batch_export(batch_npz, outcome_tsv, ...)``: scores a ``P``-pair
     batch export (shape ``(P, steps+1, n_pop, G)``) against a held-out outcome
     TSV by reusing ``benchmarks.score_cellgemma.score_trajectories`` on every
     pair and aggregating per-population metrics and win counts across pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.score_cellgemma import (  # noqa: E402
    CONTROLS,
    OPTIONAL_TRAJECTORIES,
    REQUIRED_TRAJECTORIES,
    TOP_K_GENES,
    score_trajectories,
)

# Canonical GSE254282 24h co-culture GSM IDs (LV10_072, LV10_2441 order).
GSE254282_LV10_DONORS: tuple[str, str] = ("LV10_072", "LV10_2441")
GSE254282_H24: dict[str, tuple[int, int]] = {
    "PAPZCL": (8037180, 8037181),
    "PARCEV": (8037184, 8037185),
    "PARCHW": (8037187, 8037188),
    "PATISD": (8037192, 8037193),
}

CANONICAL_MODES: tuple[str, ...] = (
    "off",
    "fixed",
    "direct",
    "scale99",
    "sender_permutation",
    "one_way",
    "exchange",
)
REPORT_CONTROL_ORDER: tuple[str, ...] = (
    "off",
    "scale99",
    "direct",
    "fixed",
    "sender_permutation",
    "one_way",
)
AGGREGATED_METRICS: tuple[str, ...] = (
    "full_mae",
    "top_500_mae",
    "delta_spearman",
    "top_500_delta_spearman",
    "sign_agreement",
    "top_500_sign_agreement",
    "precision_at_20",
)


def _parse_metadata_json(raw_meta: Any, path: Path) -> dict[str, Any]:
    if isinstance(raw_meta, np.ndarray):
        raw_meta = raw_meta.item() if raw_meta.ndim == 0 else raw_meta.tolist()
    if isinstance(raw_meta, bytes):
        raw_meta = raw_meta.decode("utf-8")
    if isinstance(raw_meta, str):
        parsed = json.loads(raw_meta)
    elif isinstance(raw_meta, Mapping):
        parsed = dict(raw_meta)
    else:
        raise ValueError(f"Unsupported metadata format in {path}")
    if not isinstance(parsed, dict):
        raise ValueError(f"Metadata JSON in {path} must decode to an object")
    return parsed


def _fmt_num(value: float | None, digits: int = 5) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def _fmt_int(value: int | None) -> str:
    if value is None:
        return "NA"
    return str(value)


# ---------------------------------------------------------------------------
# 1. Generation & Repetition Audit
# ---------------------------------------------------------------------------


def analyze_generation_entry(key: str, entry: Mapping[str, Any] | str) -> dict[str, Any]:
    """Analyze a single CellGemma generation record for repetition and conflicts."""
    if isinstance(entry, str):
        text = entry
        total_tokens: int | None = None
        truncated = False
    elif isinstance(entry, Mapping):
        raw_text = entry.get("text", "")
        if not isinstance(raw_text, str):
            raise ValueError(f"Generation '{key}' has non-string text")
        text = raw_text
        raw_tokens = entry.get("tokens")
        total_tokens = int(raw_tokens) if raw_tokens is not None else None
        truncated = bool(entry.get("truncated", False))
    else:
        raise TypeError(f"Generation '{key}' must be a mapping or string")

    words = text.split()
    total_words = len(words)
    unique_words = len(set(words))
    word_duplicate_count = total_words - unique_words
    unique_word_ratio: float | None = (
        float(unique_words / total_words) if total_words > 0 else None
    )

    seen_words: set[str] = set()
    first_duplicate_word_index: int | None = None
    first_duplicate_word: str | None = None
    for idx, word in enumerate(words):
        if word in seen_words:
            first_duplicate_word_index = idx
            first_duplicate_word = word
            break
        seen_words.add(word)

    plus_genes: set[str] = set()
    minus_genes: set[str] = set()
    all_signed_genes: list[str] = []
    signed_words: list[str] = []
    unsigned_word_count = 0

    for word in words:
        if len(word) > 1 and word[0] in ("+", "-"):
            sign = word[0]
            gene = word[1:].upper()
            signed_words.append(f"{sign}{gene}")
            all_signed_genes.append(gene)
            if sign == "+":
                plus_genes.add(gene)
            else:
                minus_genes.add(gene)
        else:
            unsigned_word_count += 1

    total_signed_words = len(signed_words)
    unique_signed_words = len(set(signed_words))
    unique_gene_symbols = len(plus_genes | minus_genes)
    conflicting_genes = sorted(plus_genes & minus_genes)

    seen_genes: set[str] = set()
    first_duplicate_gene_index: int | None = None
    first_duplicate_gene: str | None = None
    for idx, gene in enumerate(all_signed_genes):
        if gene in seen_genes:
            first_duplicate_gene_index = idx
            first_duplicate_gene = gene
            break
        seen_genes.add(gene)

    return {
        "key": str(key),
        "short_key": str(key)[:10],
        "total_tokens": total_tokens,
        "truncated": truncated,
        "total_words": total_words,
        "total_signed_words": total_signed_words,
        "unsigned_words": unsigned_word_count,
        "unique_words": unique_words,
        "unique_signed_words": unique_signed_words,
        "unique_gene_symbols": unique_gene_symbols,
        "duplicate_count": word_duplicate_count,
        "gene_duplicate_count": total_signed_words - unique_gene_symbols,
        "conflicting_sign_gene_count": len(conflicting_genes),
        "conflicting_sign_genes_sample": conflicting_genes[:10],
        "first_duplicate_word_index": first_duplicate_word_index,
        "first_duplicate_word": first_duplicate_word,
        "first_duplicate_gene_index": first_duplicate_gene_index,
        "first_duplicate_gene": first_duplicate_gene,
        "unique_word_ratio": unique_word_ratio,
    }


def _load_generations_from_path(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                raise ValueError(f"NPZ export {path} is missing 'metadata'")
            meta = _parse_metadata_json(archive["metadata"], path)
        generations = meta.get("generations")
        if not isinstance(generations, Mapping):
            raise ValueError(f"NPZ export {path} metadata is missing a 'generations' mapping")
        return dict(generations), meta
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"JSON file {path} must contain an object")
        if "generations" in raw and isinstance(raw["generations"], Mapping):
            return dict(raw["generations"]), dict(raw)
        return dict(raw), {}
    raise ValueError(f"Unsupported input format {path.suffix!r} (expected .npz or .json)")


def audit_generations(npz_path: str | Path) -> dict[str, Any]:
    """Audit all unique generations stored in a frozen CellGemma ``.npz`` export."""
    path = Path(npz_path)
    generations, meta = _load_generations_from_path(path)

    records = [analyze_generation_entry(str(k), v) for k, v in generations.items()]
    token_values = [r["total_tokens"] for r in records if r["total_tokens"] is not None]
    ratios = [r["unique_word_ratio"] for r in records if r["unique_word_ratio"] is not None]
    first_dup_indices = [
        r["first_duplicate_word_index"]
        for r in records
        if r["first_duplicate_word_index"] is not None
    ]

    summary = {
        "n_generations": len(records),
        "n_truncated": sum(1 for r in records if r["truncated"]),
        "n_with_duplicates": sum(1 for r in records if r["duplicate_count"] > 0),
        "n_with_conflicting_signs": sum(
            1 for r in records if r["conflicting_sign_gene_count"] > 0
        ),
        "max_tokens": max(token_values) if token_values else None,
        "total_tokens": sum(token_values) if token_values else None,
        "total_signed_words": sum(r["total_signed_words"] for r in records),
        "total_duplicates": sum(r["duplicate_count"] for r in records),
        "total_conflicting_sign_genes": sum(
            r["conflicting_sign_gene_count"] for r in records
        ),
        "min_unique_word_ratio": float(min(ratios)) if ratios else None,
        "earliest_first_duplicate_word_index": (
            min(first_dup_indices) if first_dup_indices else None
        ),
    }

    return {
        "source": str(path),
        "model": meta.get("model"),
        "limit": meta.get("limit"),
        "channel_preset": meta.get("channel_preset"),
        "summary": summary,
        "generations": records,
    }


def format_audit_markdown(report: Mapping[str, Any]) -> str:
    """Format a generation audit report as a Markdown diagnostic table."""
    s = report["summary"]
    header_parts = [f"Source: `{Path(str(report['source'])).name}`"]
    if report.get("limit") is not None:
        header_parts.append(f"limit={report['limit']}")
    if report.get("channel_preset") is not None:
        header_parts.append(f"preset={report['channel_preset']}")
    lines = [
        " | ".join(header_parts),
        "",
        (
            f"Summary: **{s['n_generations']}** unique generation(s), "
            f"**{s['n_truncated']}** truncated, "
            f"**{s['n_with_duplicates']}** with duplicate words "
            f"(total duplicates={s['total_duplicates']}), "
            f"**{s['n_with_conflicting_signs']}** with conflicting +/- signs "
            f"(total conflicting genes={s['total_conflicting_sign_genes']}), "
            f"min unique_word_ratio={_fmt_num(s['min_unique_word_ratio'], 4)}, "
            f"earliest 1st dup idx={_fmt_int(s['earliest_first_duplicate_word_index'])}."
        ),
        "",
        "| Key | Tokens | Trunc | +/- Words | Unique Genes | Duplicates | Conflict +/- | 1st Dup Idx | 1st Dup Word | Unique Ratio |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in report["generations"]:
        trunc = "YES" if r["truncated"] else "no"
        first_word = r["first_duplicate_word"] if r["first_duplicate_word"] is not None else "-"
        lines.append(
            f"| `{r['short_key']}` "
            f"| {_fmt_int(r['total_tokens'])} "
            f"| {trunc} "
            f"| {r['total_signed_words']} "
            f"| {r['unique_gene_symbols']} "
            f"| {r['duplicate_count']} "
            f"| {r['conflicting_sign_gene_count']} "
            f"| {_fmt_int(r['first_duplicate_word_index'])} "
            f"| {first_word} "
            f"| {_fmt_num(r['unique_word_ratio'], 4)} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Multi-Pair Batch Scorer
# ---------------------------------------------------------------------------


def transform_log1p(raw: np.ndarray, units: str = "counts") -> np.ndarray:
    """Transform ``(n_samples, n_genes)`` expression matrix into ``log1p`` space."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Expression matrix must be finite, non-negative, and 2D")
    if units == "counts":
        totals = arr.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError("Non-positive library size in counts matrix")
        return np.log1p(arr * (1e6 / totals))
    if units == "RPKM":
        return np.log1p(arr)
    if units in ("log1p", "none"):
        return arr.copy()
    raise ValueError(f"Unsupported units {units!r} (expected 'counts', 'RPKM', or 'log1p')")


def load_outcome_tsv(
    path: str | Path,
    units: str = "counts",
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load a ``Geneid x samples`` TSV into ``(genes, {col_name: 1D log1p array})``."""
    tsv_path = Path(path)
    genes: list[str] = []
    rows: list[list[float]] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Outcome TSV {tsv_path} is empty") from exc
        if len(header) < 2:
            raise ValueError(f"Outcome TSV {tsv_path} must have Geneid + >=1 sample columns")
        sample_cols = [c.strip() for c in header[1:]]
        if len(set(sample_cols)) != len(sample_cols):
            raise ValueError(f"Duplicate sample columns in {tsv_path}")
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"Row length mismatch in {tsv_path}: expected {len(header)}, got {len(row)}"
                )
            genes.append(row[0].strip())
            rows.append([float(v) for v in row[1:]])
    if not genes or len(set(genes)) != len(genes):
        raise ValueError(f"Outcome TSV {tsv_path} has missing or duplicate Geneid entries")
    mat = np.asarray(rows, dtype=np.float64).T
    transformed = transform_log1p(mat, units=units)
    return genes, {col: transformed[idx] for idx, col in enumerate(sample_cols)}


def _load_batch_npz(
    path: Path,
) -> tuple[dict[str, np.ndarray], list[str], list[str], list[str], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        missing_traj = [k for k in REQUIRED_TRAJECTORIES if k not in archive.files]
        if missing_traj:
            raise ValueError(f"Batch export {path} is missing trajectories: {missing_traj}")

        trajectories = {k: np.asarray(archive[k], dtype=np.float64) for k in REQUIRED_TRAJECTORIES}
        for k in OPTIONAL_TRAJECTORIES:
            if k in archive.files:
                trajectories[k] = np.asarray(archive[k], dtype=np.float64)

        meta: dict[str, Any] = {}
        if "metadata" in archive.files:
            meta = _parse_metadata_json(archive["metadata"], path)

        if "genes" in archive.files:
            genes = [str(g) for g in archive["genes"].tolist()]
        elif isinstance(meta.get("ids"), list):
            genes = [str(g) for g in meta["ids"]]
        elif isinstance(meta.get("genes"), list):
            genes = [str(g) for g in meta["genes"]]
        else:
            raise ValueError(f"Batch export {path} is missing 'genes' (or metadata.ids)")

        if "populations" in archive.files:
            populations = [str(p) for p in archive["populations"].tolist()]
        elif isinstance(meta.get("populations"), list):
            populations = [str(p) for p in meta["populations"]]
        elif isinstance(meta.get("labels"), list):
            populations = [str(p) for p in meta["labels"]]
        else:
            raise ValueError(f"Batch export {path} is missing 'populations' (or metadata.labels)")

        pair_ids: list[str] = []
        if "pair_ids" in archive.files:
            pair_ids = [str(p) for p in archive["pair_ids"].tolist()]
        elif "pairs" in archive.files:
            pair_ids = [str(p) for p in archive["pairs"].tolist()]
        elif isinstance(meta.get("pair_ids"), list):
            pair_ids = [str(p) for p in meta["pair_ids"]]
        elif isinstance(meta.get("pairs"), list):
            for item in meta["pairs"]:
                if isinstance(item, str):
                    pair_ids.append(item)
                elif isinstance(item, Mapping):
                    if "pair_id" in item:
                        pair_ids.append(str(item["pair_id"]))
                    elif "donors" in item and isinstance(item["donors"], list):
                        pair_ids.append("__".join(str(d) for d in item["donors"]))
                    else:
                        raise ValueError(f"Unsupported pair entry in {path} metadata: {item!r}")
                else:
                    raise ValueError(f"Unsupported pair entry in {path} metadata: {item!r}")
        elif isinstance(meta.get("donors"), list) and meta["donors"] and isinstance(meta["donors"][0], list):
            pair_ids = ["__".join(str(d) for d in pair) for pair in meta["donors"]]
        else:
            raise ValueError(f"Batch export {path} is missing 'pair_ids' / 'pairs'")

    n_pairs = len(pair_ids)
    n_pop = len(populations)
    n_genes = len(genes)
    if n_pairs < 1 or len(set(pair_ids)) != n_pairs:
        raise ValueError("pair_ids must be non-empty and unique")
    for mode, arr in trajectories.items():
        if arr.ndim != 4 or arr.shape[0] != n_pairs or arr.shape[2:] != (n_pop, n_genes) or arr.shape[1] < 2:
            raise ValueError(
                f"Batch trajectory '{mode}' must have shape ({n_pairs}, steps+1, {n_pop}, {n_genes}) "
                f"with steps >= 1, got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Batch trajectory '{mode}' contains nonfinite values")

    return trajectories, genes, populations, pair_ids, meta


def _parse_samples_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return [{k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k is not None} for row in reader]


def _resolve_pair_columns(
    pair_ids: Sequence[str],
    populations: Sequence[str],
    outcome_cols: set[str],
    samples_tsv: str | Path | None = None,
    pair_mapping: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Map each ``pair_id`` to ordered outcome column names matching ``populations``."""
    pop_list = [str(p) for p in populations]
    samples_rows = _parse_samples_tsv(Path(samples_tsv)) if samples_tsv is not None else []

    # Index any outcome rows present in samples.tsv.
    samples_by_pair: dict[tuple[str, str], str] = {}
    samples_by_donors: dict[tuple[str, str, str], str] = {}
    known_donors_by_pop: dict[str, set[str]] = {}
    for row in samples_rows:
        pop = row.get("population", "")
        donor = row.get("donor", "")
        if pop and donor:
            known_donors_by_pop.setdefault(pop.lower(), set()).add(donor)
        sid = row.get("sample_id", "")
        if not sid or sid not in outcome_cols:
            continue
        pid = row.get("pair_id", "")
        if pid and pop:
            samples_by_pair[(pid, pop.lower())] = sid
        patient = row.get("patient", "") or row.get("aml_donor", "")
        partner = row.get("tcell", "") or row.get("lv10_donor", "") or row.get("partner", "")
        if patient and partner and pop:
            samples_by_donors[(patient, partner, pop.lower())] = sid

    resolved: dict[str, list[str]] = {}
    for pair_id in pair_ids:
        cols: list[str] | None = None

        # 1. Explicit pair_mapping
        if pair_mapping is not None and pair_id in pair_mapping:
            spec = pair_mapping[pair_id]
            if isinstance(spec, str):
                cols = [f"{spec}:{p}" for p in pop_list]
            elif isinstance(spec, Mapping):
                cols = [str(spec[p]) for p in pop_list]
            elif isinstance(spec, Sequence):
                cols = [str(c) for c in spec]
            else:
                raise ValueError(f"Unsupported mapping specification for {pair_id!r}: {spec!r}")

        # 2. Direct "{pair_id}:{pop}" columns in outcome.tsv
        if cols is None:
            direct_cols = [f"{pair_id}:{p}" for p in pop_list]
            if all(c in outcome_cols for c in direct_cols):
                cols = direct_cols

        # 3. Outcome rows from samples.tsv
        if cols is None and samples_rows:
            if all((pair_id, p.lower()) in samples_by_pair for p in pop_list):
                cols = [samples_by_pair[(pair_id, p.lower())] for p in pop_list]
            elif "__" in pair_id:
                d0, d1 = pair_id.split("__", 1)
                if all((d0, d1, p.lower()) in samples_by_donors for p in pop_list):
                    cols = [samples_by_donors[(d0, d1, p.lower())] for p in pop_list]

        # 4. Canonical GSE254282 AML_DONOR__LV10_DONOR -> GSM{gsm}:{pop}
        if cols is None and "__" in pair_id:
            d0, d1 = pair_id.split("__", 1)
            aml_donor, lv10_donor = None, None
            if d0 in GSE254282_H24 and d1 in GSE254282_LV10_DONORS:
                aml_donor, lv10_donor = d0, d1
            elif d1 in GSE254282_H24 and d0 in GSE254282_LV10_DONORS:
                aml_donor, lv10_donor = d1, d0
            if aml_donor is not None and lv10_donor is not None:
                if known_donors_by_pop:
                    aml_known = known_donors_by_pop.get("aml", set())
                    lv10_known = known_donors_by_pop.get("lv10", set())
                    if (aml_known and aml_donor not in aml_known) or (
                        lv10_known and lv10_donor not in lv10_known
                    ):
                        raise ValueError(
                            f"Pair {pair_id!r} donors not found in samples.tsv"
                        )
                lv_idx = GSE254282_LV10_DONORS.index(lv10_donor)
                gsm = GSE254282_H24[aml_donor][lv_idx]
                candidate_cols = [f"GSM{gsm}:{p.lower()}" for p in pop_list]
                if all(c in outcome_cols for c in candidate_cols):
                    cols = candidate_cols

        if cols is None:
            raise ValueError(
                f"Could not map pair {pair_id!r} (populations={pop_list}) to outcome columns"
            )
        if len(cols) != len(pop_list):
            raise ValueError(
                f"Mapped {len(cols)} columns for pair {pair_id!r}, expected {len(pop_list)}"
            )
        missing_cols = [c for c in cols if c not in outcome_cols]
        if missing_cols:
            raise ValueError(
                f"Mapped outcome columns missing for pair {pair_id!r}: {missing_cols}"
            )
        resolved[pair_id] = cols

    return resolved


def _agg_stats(values: Sequence[float | None]) -> dict[str, Any]:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return {"mean": None, "min": None, "max": None, "n_valid": 0}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_valid": int(arr.size),
    }


def score_batch_export(
    batch_npz: str | Path,
    outcome_tsv: str | Path,
    *,
    samples_tsv: str | Path | None = None,
    pair_mapping: Mapping[str, Any] | None = None,
    units: str = "counts",
    top_k: int = TOP_K_GENES,
) -> dict[str, Any]:
    """Score a multi-pair CellGemma batch export against a held-out outcome TSV."""
    batch_path = Path(batch_npz)
    outcome_path = Path(outcome_tsv)

    batch_trajs, genes, populations, pair_ids, meta = _load_batch_npz(batch_path)
    out_genes, out_profiles = load_outcome_tsv(outcome_path, units=units)

    if out_genes == genes:
        gene_reorder = None
    else:
        out_index = {g: i for i, g in enumerate(out_genes)}
        missing_genes = [g for g in genes if g not in out_index]
        if missing_genes:
            raise ValueError(
                f"Outcome TSV {outcome_path} is missing {len(missing_genes)} gene(s), "
                f"e.g. {missing_genes[:5]}"
            )
        gene_reorder = np.array([out_index[g] for g in genes], dtype=np.int64)

    resolved_cols = _resolve_pair_columns(
        pair_ids=pair_ids,
        populations=populations,
        outcome_cols=set(out_profiles.keys()),
        samples_tsv=samples_tsv,
        pair_mapping=pair_mapping,
    )

    accessions = {col.split(":")[0] for cols in resolved_cols.values() for col in cols}
    warnings = []
    if {"GSM8037185", "GSM8037188"} <= accessions:
        warnings.append(
            "GSM8037185 and GSM8037188 have identical count matrices and barcodes. "
            "The nominal pairs below include both labels. Report sensitivity to dropping "
            "each label and both together before interpreting the aggregate."
        )

    per_pair_reports: list[dict[str, Any]] = []
    for p_idx, pair_id in enumerate(pair_ids):
        pair_trajs = {mode: arr[p_idx] for mode, arr in batch_trajs.items()}
        cols = resolved_cols[pair_id]
        ep_rows = []
        for col in cols:
            vec = out_profiles[col]
            if gene_reorder is not None:
                vec = vec[gene_reorder]
            ep_rows.append(vec)
        endpoint = np.stack(ep_rows, axis=0)
        pair_report = score_trajectories(
            pair_trajs,
            endpoint,
            genes,
            populations,
            top_k=top_k,
        )
        per_pair_reports.append({
            "pair_id": pair_id,
            "outcome_columns": cols,
            **pair_report,
        })

    active_controls = list(per_pair_reports[0]["controls"])
    ordered_controls = [c for c in REPORT_CONTROL_ORDER if c in active_controls]
    for c in active_controls:
        if c not in ordered_controls:
            ordered_controls.append(c)
    eval_modes = [m for m in CANONICAL_MODES if m in (*active_controls, "exchange")]

    per_population_summary: list[dict[str, Any]] = []
    overall_strict_wins = 0
    overall_wins_vs_control = {c: 0 for c in ordered_controls}

    for pop_idx, pop in enumerate(populations):
        pop_entries = [pr["per_population"][pop_idx] for pr in per_pair_reports]
        metrics_by_mode: dict[str, dict[str, Any]] = {}
        for mode in eval_modes:
            metrics_by_mode[mode] = {
                metric_name: _agg_stats(
                    [entry["metrics"][mode].get(metric_name) for entry in pop_entries]
                )
                for metric_name in AGGREGATED_METRICS
            }

        strict_wins = sum(1 for entry in pop_entries if entry["strict_gate_pass"])
        overall_strict_wins += strict_wins

        wins_vs_control: dict[str, int] = {}
        delta_vs_control: dict[str, dict[str, Any]] = {}
        for ctrl in ordered_controls:
            deltas = [float(entry["deltas_vs_controls"][ctrl]) for entry in pop_entries]
            w = sum(1 for d in deltas if d < 0.0)
            wins_vs_control[ctrl] = w
            overall_wins_vs_control[ctrl] += w
            delta_vs_control[ctrl] = _agg_stats(deltas)

        delta_vs_best = _agg_stats([entry["delta_vs_best_control"] for entry in pop_entries])

        per_population_summary.append({
            "population": pop,
            "n_pairs": len(pair_ids),
            "strict_gate_wins": strict_wins,
            "wins_vs_control": wins_vs_control,
            "delta_vs_control": delta_vs_control,
            "delta_vs_best_control": delta_vs_best,
            "metrics": metrics_by_mode,
        })

    pairs_all_pass = sum(1 for pr in per_pair_reports if pr["strict_gate_pass"])
    total_pair_pops = len(pair_ids) * len(populations)

    return {
        "warnings": warnings,
        "batch_npz": str(batch_path),
        "outcome_tsv": str(outcome_path),
        "units": units,
        "n_pairs": len(pair_ids),
        "n_genes": len(genes),
        "n_populations": len(populations),
        "populations": list(populations),
        "pair_ids": list(pair_ids),
        "controls": ordered_controls,
        "top_k": min(int(top_k), len(genes)),
        "strict_gate_pass": bool(overall_strict_wins == total_pair_pops),
        "strict_gate_status": "PASS" if overall_strict_wins == total_pair_pops else "FAIL",
        "overall_strict_gate_wins": int(overall_strict_wins),
        "total_pair_populations": int(total_pair_pops),
        "pairs_all_populations_pass": int(pairs_all_pass),
        "overall_wins_vs_control": overall_wins_vs_control,
        "per_population": per_population_summary,
        "per_pair": per_pair_reports,
        "metadata_summary": {
            k: meta[k]
            for k in ("model", "channel_preset", "steps", "limit", "assay")
            if k in meta
        },
    }


def _fmt_mean_range(stat: Mapping[str, Any], digits: int = 5) -> str:
    if stat.get("mean") is None:
        return "NA"
    return (
        f"{stat['mean']:.{digits}f} "
        f"[{stat['min']:.{digits}f}, {stat['max']:.{digits}f}]"
    )


def format_batch_markdown(report: Mapping[str, Any]) -> str:
    """Format a multi-pair batch scoring report as Markdown tables."""
    controls = list(report["controls"])
    n_pairs = report["n_pairs"]
    lines = [
        f"## Multi-Pair Batch Score ({n_pairs} pairs x {report['n_populations']} populations)",
        "",
        (
            f"Strict Gate: **{report['strict_gate_status']}** "
            f"({report['overall_strict_gate_wins']}/{report['total_pair_populations']} "
            f"pair-populations beat all controls; "
            f"{report['pairs_all_populations_pass']}/{n_pairs} pairs passed both populations)"
        ),
        "",
        *(f"> **Data warning** · {w}\n" for w in report.get("warnings", [])),
        "### Per-Population Aggregated Metrics (Mean [Min, Max])",
        "",
        "| Population | Mode | Full MAE | Top-500 MAE | Top-500 Spearman | P@20 | Sign Agree |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pop_entry in report["per_population"]:
        pop = pop_entry["population"]
        for mode in CANONICAL_MODES:
            if mode not in pop_entry["metrics"]:
                continue
            m = pop_entry["metrics"][mode]
            lines.append(
                f"| {pop} | {mode} "
                f"| {_fmt_mean_range(m['full_mae'], 5)} "
                f"| {_fmt_mean_range(m['top_500_mae'], 5)} "
                f"| {_fmt_mean_range(m['top_500_delta_spearman'], 4)} "
                f"| {_fmt_mean_range(m['precision_at_20'], 4)} "
                f"| {_fmt_num(m['sign_agreement']['mean'], 4)} |"
            )

    ctrl_headers = " | ".join(f"vs {c}" for c in controls)
    ctrl_align = "|".join("---:" for _ in controls)
    lines.extend([
        "",
        "### Per-Population Win Counts vs Controls",
        "",
        f"| Population | Strict Wins | {ctrl_headers} | Mean Δ vs Best [Min, Max] |",
        f"|---|---:|{ctrl_align}|---:|",
    ])
    for pop_entry in report["per_population"]:
        win_cells = " | ".join(
            f"{pop_entry['wins_vs_control'][c]}/{n_pairs}" for c in controls
        )
        lines.append(
            f"| {pop_entry['population']} "
            f"| {pop_entry['strict_gate_wins']}/{n_pairs} "
            f"| {win_cells} "
            f"| {_fmt_mean_range(pop_entry['delta_vs_best_control'], 5)} |"
        )

    lines.extend([
        "",
        "### Per-Pair Detail",
        "",
        "| Pair | Population | Exchange MAE | Best Control | Δ vs Best | Top-500 Spearman | P@20 | Status |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ])
    for pr in report["per_pair"]:
        pid = pr["pair_id"]
        for entry in pr["per_population"]:
            ex = entry["metrics"]["exchange"]
            status = "PASS" if entry["strict_gate_pass"] else "FAIL"
            lines.append(
                f"| {pid} | {entry['population']} "
                f"| {_fmt_num(ex['full_mae'], 5)} "
                f"| {entry['best_control']} "
                f"| {_fmt_num(entry['delta_vs_best_control'], 5)} "
                f"| {_fmt_num(ex.get('top_500_delta_spearman'), 4)} "
                f"| {_fmt_num(ex.get('precision_at_20'), 4)} "
                f"| {status} |"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline CellGemma generation audit and multi-pair batch scorer."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser(
        "audit",
        help="Audit unique generations in a frozen CellGemma .npz export (or JSON cache).",
    )
    p_audit.add_argument("npz_path", type=Path, help="Frozen CellGemma .npz export or JSON cache")
    p_audit.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    p_audit.add_argument("--out-md", type=Path, default=None, help="Optional Markdown output path")

    p_batch = sub.add_parser(
        "score-batch",
        help="Score a P-pair CellGemma batch .npz export against a held-out outcome TSV.",
    )
    p_batch.add_argument("batch_npz", type=Path, help="Batch trajectory export (.npz)")
    p_batch.add_argument("outcome_tsv", type=Path, help="Held-out outcome expression TSV")
    p_batch.add_argument(
        "--samples-tsv",
        type=Path,
        default=None,
        help="Optional samples.tsv for donor/pair column resolution",
    )
    p_batch.add_argument(
        "--mapping-json",
        type=Path,
        default=None,
        help="Optional JSON mapping {pair_id: [col0, col1] | {pop: col} | prefix}",
    )
    p_batch.add_argument(
        "--units",
        choices=("counts", "RPKM", "log1p"),
        default="counts",
        help="Outcome TSV expression units before log1p transform (default: counts)",
    )
    p_batch.add_argument(
        "--top-k",
        type=int,
        default=TOP_K_GENES,
        help=f"Top changing genes for MAE/Spearman (default: {TOP_K_GENES})",
    )
    p_batch.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path")
    p_batch.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        report = audit_generations(args.npz_path)
        md = format_audit_markdown(report)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md + "\n", encoding="utf-8")
        print(md)
        return 0

    if args.command == "score-batch":
        mapping = None
        if args.mapping_json is not None:
            mapping = json.loads(args.mapping_json.read_text(encoding="utf-8"))
        report = score_batch_export(
            args.batch_npz,
            args.outcome_tsv,
            samples_tsv=args.samples_tsv,
            pair_mapping=mapping,
            units=args.units,
            top_k=args.top_k,
        )
        md = format_batch_markdown(report)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md + "\n", encoding="utf-8")
        print(md)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
