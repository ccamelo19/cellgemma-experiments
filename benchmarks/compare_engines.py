"""Head-to-head engine comparison and zero-leakage dual-engine consensus scorer.

Compares frozen controls and candidate predictors on the exact same frozen
``t=0`` baseline and held-out endpoint expression profiles using
``benchmarks.score_cellgemma.score_profile`` and ``_load_export_npz`` for exact
metric consistency:

  Controls:
    - ``off`` (persistence / no interaction)
    - ``scale99`` (``0.99 * start`` global shrinkage)
    - ``direct`` (midpoint between own start and partner start)
    - ``fixed`` (fixed-sender rollout)
    - ``sender_permutation`` (when present in the CellGemma export)

  Candidates:
    - ``cellgemma_raw`` (raw ``exchange`` trajectory final state)
    - ``cellgemma_expr_gated`` (strictly zero-leakage post-gate: sets
      ``delta = 0`` wherever ``start <= min_expr_gate``, default ``0.5`` log1p
      CPM, eliminating silent-gene hallucinations)
    - ``cytosig_v3`` (optional; loaded from ``--cytosig-npz`` or run directly
      from ``start`` via ``PairwiseCytoSigOperator`` with
      ``edge_aggregation="expressed_mean", response_threshold=0.05,
      soft_threshold=True``)
    - ``dual_strict_consensus`` (strictly zero-leakage: takes
      ``0.5 * (d_cyto + d_cg_gated)`` ONLY on genes where BOTH
      ``d_cyto != 0`` and ``d_cg_gated != 0`` and
      ``sign(d_cyto) == sign(d_cg_gated)``, else ``0.0``)
    - ``dual_blend`` (strictly zero-leakage fixed 50/50 average
      ``0.5 * (d_cyto + d_cg_gated)`` across all genes, clipped ``>= 0``)

Pure NumPy + Python stdlib only (no ``scipy`` dependency).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score_cellgemma import (
    trajectory_predictions,
    TOP_K_GENES,
    _extract_endpoint_arrays,
    _load_endpoint,
    _load_export_npz,
    _parse_metadata_json,
    score_profile,
)
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

DEFAULT_MIN_EXPR_GATE = 0.5
BASE_CONTROLS: tuple[str, ...] = ("off", "scale99", "direct", "fixed")
CANDIDATE_ORDER: tuple[str, ...] = (
    "cellgemma_raw",
    "cellgemma_expr_gated",
    "cytosig_v3",
    "dual_strict_consensus",
    "dual_blend",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _decode_str(val.item())
    return str(val)


def _decode_str_list(arr: Any) -> list[str]:
    if isinstance(arr, np.ndarray):
        return [_decode_str(v) for v in arr.tolist()]
    return [_decode_str(v) for v in arr]


def apply_expression_gate(
    pred: np.ndarray,
    start: np.ndarray,
    min_expr_gate: float = DEFAULT_MIN_EXPR_GATE,
) -> np.ndarray:
    """Apply strictly zero-leakage expression gate on predicted deltas.

    Sets ``delta = 0`` wherever ``start <= min_expr_gate`` (in log1p CPM space)
    and clips resulting expression at ``>= 0.0``. Uses ONLY ``start`` and
    ``pred`` (zero endpoint information).
    """
    p = np.asarray(pred, dtype=np.float64)
    s = np.asarray(start, dtype=np.float64)
    if p.shape != s.shape:
        raise ValueError(f"pred shape {p.shape} does not match start shape {s.shape}")
    if not (np.isfinite(p).all() and np.isfinite(s).all()):
        raise ValueError("pred and start must contain only finite values")
    delta = p - s
    gated_delta = np.where(s > float(min_expr_gate), delta, 0.0)
    return np.maximum(0.0, s + gated_delta)


def compute_dual_strict_consensus(
    start: np.ndarray,
    pred_cytosig: np.ndarray,
    pred_cg_gated: np.ndarray,
) -> np.ndarray:
    """Strictly zero-leakage dual-engine strict directional consensus.

    Takes ``0.5 * (d_cyto + d_cg_gated)`` ONLY on genes where BOTH
    ``d_cyto != 0`` and ``d_cg_gated != 0`` and
    ``sign(d_cyto) == sign(d_cg_gated)``, else ``0.0`` (clipped ``>= 0.0``).
    """
    s = np.asarray(start, dtype=np.float64)
    cy = np.asarray(pred_cytosig, dtype=np.float64)
    cg = np.asarray(pred_cg_gated, dtype=np.float64)
    if not (s.shape == cy.shape == cg.shape):
        raise ValueError(f"Shape mismatch: start={s.shape}, cytosig={cy.shape}, cg_gated={cg.shape}")
    if not (np.isfinite(s).all() and np.isfinite(cy).all() and np.isfinite(cg).all()):
        raise ValueError("Inputs to dual_strict_consensus must be finite")
    d_cyto = cy - s
    d_cg = cg - s
    agree = (d_cyto != 0.0) & (d_cg != 0.0) & (np.sign(d_cyto) == np.sign(d_cg))
    d_strict = np.where(agree, 0.5 * (d_cyto + d_cg), 0.0)
    return np.maximum(0.0, s + d_strict)


def compute_dual_blend(
    start: np.ndarray,
    pred_cytosig: np.ndarray,
    pred_cg_gated: np.ndarray,
) -> np.ndarray:
    """Strictly zero-leakage fixed 50/50 blend across all genes, clipped ``>= 0.0``."""
    s = np.asarray(start, dtype=np.float64)
    cy = np.asarray(pred_cytosig, dtype=np.float64)
    cg = np.asarray(pred_cg_gated, dtype=np.float64)
    if not (s.shape == cy.shape == cg.shape):
        raise ValueError(f"Shape mismatch: start={s.shape}, cytosig={cy.shape}, cg_gated={cg.shape}")
    if not (np.isfinite(s).all() and np.isfinite(cy).all() and np.isfinite(cg).all()):
        raise ValueError("Inputs to dual_blend must be finite")
    d_cyto = cy - s
    d_cg = cg - s
    return np.maximum(0.0, s + 0.5 * (d_cyto + d_cg))


def load_cellgemma_export(
    path: Path,
) -> tuple[dict[str, np.ndarray], list[str], list[str], list[str], dict[str, Any]]:
    """Load frozen CellGemma export using ``score_cellgemma._load_export_npz``.

    Returns ``(trajectories, genes, symbols, populations, metadata)``.
    """
    trajectories, genes, populations = _load_export_npz(path)
    meta: dict[str, Any] = {}
    symbols: list[str] | None = None
    with np.load(path, allow_pickle=False) as archive:
        if "metadata" in archive.files:
            meta = _parse_metadata_json(archive["metadata"], path)
        if "symbols" in archive.files:
            symbols = _decode_str_list(archive["symbols"])
        elif isinstance(meta.get("symbols"), list):
            symbols = _decode_str_list(meta["symbols"])

    if symbols is None or len(symbols) != len(genes):
        symbols = list(genes)
    else:
        symbols = [s if s.strip() else g for s, g in zip(symbols, genes)]
    return trajectories, genes, symbols, populations, meta


def _resolve_prior_files(
    priors_dir: Path,
    *,
    cytosig_tsv: Path | None = None,
    lr_tsv: Path | None = None,
    species: str = "human",
) -> tuple[Path, Path]:
    if cytosig_tsv is not None:
        c_path = cytosig_tsv
    else:
        c_candidates = (
            priors_dir / "signature.centroid",
            priors_dir / "cytosig_centroid.tsv",
            priors_dir / "cytosig.tsv",
        )
        c_path = next((p for p in c_candidates if p.is_file()), c_candidates[0])
    if not c_path.is_file():
        raise FileNotFoundError(f"CytoSig centroid file not found in {priors_dir} (checked {c_path})")

    if lr_tsv is not None:
        l_path = lr_tsv
    else:
        l_candidates = (
            priors_dir / f"omnipath_lr_{species}.tsv",
            priors_dir / "omnipath_lr_human.tsv",
            priors_dir / "omnipath_lr.tsv",
        )
        l_path = next((p for p in l_candidates if p.is_file()), l_candidates[0])
    if not l_path.is_file():
        raise FileNotFoundError(f"OmniPath L-R file not found in {priors_dir} (checked {l_path})")
    return c_path, l_path


def run_cytosig_v3_from_priors(
    start: np.ndarray,
    symbols: Sequence[str],
    priors_dir: Path,
    *,
    cytosig_tsv: Path | None = None,
    lr_tsv: Path | None = None,
    species: str = "human",
    n_steps: int = 4,
    dt: float = 1.0,
    step_scale: float = 0.25,
    response_threshold: float = 0.05,
    soft_threshold: bool = True,
    edge_aggregation: str = "expressed_mean",
) -> np.ndarray:
    """Run ``PairwiseCytoSigOperator`` directly from frozen ``start`` profiles."""
    s = np.asarray(start, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] < 2:
        raise ValueError(f"Expected 2D start matrix with >= 2 populations, got {s.shape}")
    if s.shape[1] != len(symbols):
        raise ValueError(f"start gene count ({s.shape[1]}) != len(symbols) ({len(symbols)})")

    c_path, l_path = _resolve_prior_files(
        priors_dir, cytosig_tsv=cytosig_tsv, lr_tsv=lr_tsv, species=species
    )
    priors = CytoSigPriors.from_files(symbols, c_path, l_path)
    config = PairwiseCytoSigConfig(
        step_scale=step_scale,
        response_threshold=response_threshold,
        soft_threshold=soft_threshold,
        edge_aggregation=edge_aggregation,
    )
    operator = PairwiseCytoSigOperator(priors, config)
    n_pop = s.shape[0]
    adj = (np.ones((n_pop, n_pop), dtype=np.float64) - np.eye(n_pop, dtype=np.float64)) / float(
        n_pop - 1
    )
    return operator.rollout(s, adj, n_steps=n_steps, dt=dt)


def load_cytosig_prediction(
    path: Path,
    genes: Sequence[str],
    populations: Sequence[str],
    expected_start: np.ndarray | None = None,
) -> np.ndarray:
    """Load a saved CytoSig prediction ``.npz`` and validate/align to panel."""
    gene_list = [str(g) for g in genes]
    pop_list = [str(p) for p in populations]
    with np.load(path, allow_pickle=False) as archive:
        raw = {k: archive[k] for k in archive.files}

    meta: dict[str, Any] = {}
    if "metadata" in raw:
        meta = _parse_metadata_json(raw["metadata"], path)

    pred: np.ndarray | None = None
    start_arr: np.ndarray | None = None
    for key in ("predicted", "candidate", "exchange", "final"):
        if key in raw:
            arr = np.asarray(raw[key], dtype=np.float64)
            if arr.ndim == 3:
                start_arr = arr[0]
                pred = arr[-1]
            elif arr.ndim == 2:
                pred = arr
            else:
                raise ValueError(f"Unsupported '{key}' array shape in {path}: {arr.shape}")
            break
    if pred is None:
        raise ValueError(f"CytoSig export {path} missing 'predicted'/'candidate'/'exchange' array")

    if start_arr is None and "start" in raw:
        start_arr = np.asarray(raw["start"], dtype=np.float64)

    # Population alignment if populations are provided in the file
    file_pops: list[str] | None = None
    if "populations" in raw:
        file_pops = _decode_str_list(raw["populations"])
    elif isinstance(meta.get("populations"), list):
        file_pops = _decode_str_list(meta["populations"])
    elif isinstance(meta.get("labels"), list):
        file_pops = _decode_str_list(meta["labels"])

    if file_pops is not None and file_pops != pop_list:
        pop_map = {p: idx for idx, p in enumerate(file_pops)}
        if not all(p in pop_map for p in pop_list):
            raise ValueError(
                f"CytoSig export {path} populations {file_pops} do not match {pop_list}"
            )
        p_idx = [pop_map[p] for p in pop_list]
        pred = pred[p_idx]
        if start_arr is not None:
            start_arr = start_arr[p_idx]

    # Gene alignment if genes are provided in the file
    file_genes: list[str] | None = None
    if "genes" in raw:
        file_genes = _decode_str_list(raw["genes"])
    elif isinstance(meta.get("genes"), list):
        file_genes = _decode_str_list(meta["genes"])
    elif isinstance(meta.get("ids"), list):
        file_genes = _decode_str_list(meta["ids"])

    if file_genes is not None and file_genes != gene_list:
        g_map = {g: idx for idx, g in enumerate(file_genes)}
        if not all(g in g_map for g in gene_list):
            raise ValueError(f"CytoSig export {path} gene panel does not match CellGemma export")
        g_idx = [g_map[g] for g in gene_list]
        pred = pred[:, g_idx]
        if start_arr is not None:
            start_arr = start_arr[:, g_idx]

    expected_shape = (len(pop_list), len(gene_list))
    if pred.shape != expected_shape:
        raise ValueError(f"CytoSig prediction shape {pred.shape} != expected {expected_shape}")
    if not np.isfinite(pred).all():
        raise ValueError(f"CytoSig prediction in {path} contains nonfinite values")

    if expected_start is not None and start_arr is not None:
        if start_arr.shape != expected_shape or not np.allclose(
            start_arr, expected_start, rtol=0.0, atol=1e-9
        ):
            raise ValueError(
                f"CytoSig export {path} initial state does not match CellGemma frozen t=0 start"
            )
    return pred


def _transform_tsv_units(raw: np.ndarray, units: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if units == "log1p":
        return arr
    if units == "RPKM":
        if np.any(arr < 0.0):
            raise ValueError("Negative RPKM values in endpoint TSV")
        return np.log1p(arr)
    if units == "counts":
        if np.any(arr < 0.0):
            raise ValueError("Negative count values in endpoint TSV")
        totals = arr.sum(axis=1, keepdims=True)
        if np.any(totals <= 0.0):
            raise ValueError("Non-positive library size in endpoint TSV counts matrix")
        return np.log1p(arr * (1e6 / totals))
    raise ValueError(f"Unsupported endpoint units: {units!r} (expected 'counts', 'RPKM', or 'log1p')")


def _parse_endpoint_cols(raw_cols: Sequence[str] | None) -> list[str] | None:
    if not raw_cols:
        return None
    parsed: list[str] = []
    for item in raw_cols:
        for part in str(item).split(","):
            s = part.strip()
            if s:
                parsed.append(s)
    return parsed or None


def load_endpoint(
    path: Path,
    genes: Sequence[str],
    populations: Sequence[str],
    *,
    endpoint_cols: Sequence[str] | None = None,
    endpoint_units: str = "counts",
) -> np.ndarray:
    """Load held-out endpoint expression as ``float64[n_pop, n_genes]`` in log1p space.

    Supports ``.npz``, ``.json`` (delegating to ``score_cellgemma`` loaders),
    and Geneid-by-sample ``.tsv`` files (such as ``GSE254282/heldout/outcome.tsv``).
    """
    gene_list = [str(g) for g in genes]
    pop_list = [str(p) for p in populations]
    suffix = path.suffix.lower()
    if suffix in (".npz", ".json"):
        raw = _load_endpoint(path)
        return _extract_endpoint_arrays(raw, pop_list, gene_list)

    if suffix in (".tsv", ".txt"):
        cols_req = _parse_endpoint_cols(endpoint_cols)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"Endpoint TSV {path} is empty") from exc
            if len(header) < 2:
                raise ValueError(f"Endpoint TSV {path} must have Geneid + sample columns")
            sample_cols = header[1:]

            if cols_req is not None:
                if len(cols_req) != len(pop_list):
                    raise ValueError(
                        f"Expected {len(pop_list)} --endpoint-cols for {pop_list}, got {len(cols_req)}"
                    )
                missing_cols = [c for c in cols_req if c not in sample_cols]
                if missing_cols:
                    raise ValueError(
                        f"Endpoint columns {missing_cols} not found in {path}; available: {sample_cols}"
                    )
                col_indices = [sample_cols.index(c) + 1 for c in cols_req]
            elif all(p in sample_cols for p in pop_list):
                col_indices = [sample_cols.index(p) + 1 for p in pop_list]
            elif len(sample_cols) == len(pop_list):
                col_indices = [i + 1 for i in range(len(pop_list))]
            else:
                raise ValueError(
                    f"Endpoint TSV {path} has {len(sample_cols)} columns ({sample_cols}); "
                    f"specify --endpoint-cols for populations {pop_list}"
                )

            tsv_genes: list[str] = []
            values: list[list[float]] = []
            for row in reader:
                if not row:
                    continue
                tsv_genes.append(row[0])
                values.append([float(row[idx]) for idx in col_indices])

        mat = np.asarray(values, dtype=np.float64).T  # (n_pop, n_tsv_genes)
        mat = _transform_tsv_units(mat, endpoint_units)
        if tsv_genes != gene_list:
            g_map = {g: idx for idx, g in enumerate(tsv_genes)}
            missing_genes = [g for g in gene_list if g not in g_map]
            if missing_genes:
                raise ValueError(
                    f"Endpoint TSV {path} is missing {len(missing_genes)} genes "
                    f"(first: {missing_genes[:3]})"
                )
            order = [g_map[g] for g in gene_list]
            mat = mat[:, order]
        if not np.isfinite(mat).all():
            raise ValueError(f"Endpoint TSV {path} contains nonfinite values")
        return mat

    raise ValueError(
        f"Unsupported endpoint file format: {path.suffix} (expected .npz, .json, or .tsv)"
    )


def compare_engines(
    trajectories: Mapping[str, np.ndarray],
    endpoint: Mapping[str, Any] | np.ndarray,
    genes: Sequence[str],
    populations: Sequence[str],
    *,
    cytosig_pred: np.ndarray | None = None,
    min_expr_gate: float = DEFAULT_MIN_EXPR_GATE,
    top_k: int = TOP_K_GENES,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare controls, CellGemma raw/gated, CytoSig v3, and dual-engine consensus.

    Scores every predictor using ``benchmarks.score_cellgemma.score_profile`` on
    the exact same frozen ``t=0`` baseline and held-out endpoint.
    """
    gene_list = [str(g) for g in genes]
    pop_list = [str(p) for p in populations]
    if not gene_list or len(set(gene_list)) != len(gene_list):
        raise ValueError("genes must be non-empty and unique")
    if len(pop_list) < 2 or len(set(pop_list)) != len(pop_list):
        raise ValueError("populations must have at least two unique entries")

    n_pop, n_genes = len(pop_list), len(gene_list)
    starts, preds = trajectory_predictions(trajectories, n_pop, n_genes)
    actual = _extract_endpoint_arrays(endpoint, pop_list, gene_list)
    active_controls = list(BASE_CONTROLS)
    active_controls.extend(m for m in ("sender_permutation", "one_way") if m in preds)
    cg_raw = preds.pop("exchange")
    cg_gated = apply_expression_gate(cg_raw, starts, min_expr_gate=min_expr_gate)
    active_candidates = ["cellgemma_raw", "cellgemma_expr_gated"]
    preds["cellgemma_raw"] = cg_raw
    preds["cellgemma_expr_gated"] = cg_gated

    # Candidates 3, 4, 5: CytoSig v3 & zero-leakage dual-engine consensus / blend
    cyto_arr: np.ndarray | None = None
    if cytosig_pred is not None:
        cyto_arr = np.asarray(cytosig_pred, dtype=np.float64)
        if cyto_arr.shape != (n_pop, n_genes):
            raise ValueError(
                f"cytosig_pred shape {cyto_arr.shape} != expected {(n_pop, n_genes)}"
            )
        if not np.isfinite(cyto_arr).all():
            raise ValueError("cytosig_pred contains nonfinite values")
        dual_strict = compute_dual_strict_consensus(starts, cyto_arr, cg_gated)
        dual_blend = compute_dual_blend(starts, cyto_arr, cg_gated)
        preds["cytosig_v3"] = cyto_arr
        preds["dual_strict_consensus"] = dual_strict
        preds["dual_blend"] = dual_blend
        active_candidates.extend(["cytosig_v3", "dual_strict_consensus", "dual_blend"])

    eval_modes = [*active_controls, *active_candidates]
    per_population: list[dict[str, Any]] = []

    for i, pop in enumerate(pop_list):
        metrics: dict[str, dict[str, Any]] = {}
        changed_counts: dict[str, int] = {}
        for mode in eval_modes:
            metrics[mode] = score_profile(preds[mode][i], actual[i], starts[i], top_k=top_k)
            changed_counts[mode] = int(np.count_nonzero(preds[mode][i] - starts[i]))

        best_control = min(active_controls, key=lambda m: metrics[m]["full_mae"])
        best_control_mae = metrics[best_control]["full_mae"]
        off_mae = metrics["off"]["full_mae"]

        candidate_summary: dict[str, dict[str, Any]] = {}
        for cand in active_candidates:
            c_mae = metrics[cand]["full_mae"]
            strict_pass = all(c_mae < metrics[ctrl]["full_mae"] for ctrl in active_controls)
            candidate_summary[cand] = {
                "full_mae": float(c_mae),
                "best_control": best_control,
                "delta_vs_best_control": float(c_mae - best_control_mae),
                "delta_vs_off": float(c_mae - off_mae),
                "strict_gate_pass": bool(strict_pass),
                "n_changed_genes": changed_counts[cand],
            }

        d_cg_raw = cg_raw[i] - starts[i]
        d_cg_gated = cg_gated[i] - starts[i]
        gated_out = int(np.count_nonzero((d_cg_raw != 0.0) & (starts[i] <= float(min_expr_gate))))
        diagnostics: dict[str, Any] = {
            "min_expr_gate": float(min_expr_gate),
            "cellgemma_raw_changed_genes": changed_counts["cellgemma_raw"],
            "cellgemma_gated_out_genes": gated_out,
            "cellgemma_retained_genes": changed_counts["cellgemma_expr_gated"],
            "n_changed_genes": changed_counts,
        }
        if cyto_arr is not None:
            d_cyto = cyto_arr[i] - starts[i]
            both_active = (d_cyto != 0.0) & (d_cg_gated != 0.0)
            agree_mask = both_active & (np.sign(d_cyto) == np.sign(d_cg_gated))
            diagnostics["cytosig_v3_changed_genes"] = changed_counts["cytosig_v3"]
            diagnostics["dual_active_overlap_genes"] = int(np.count_nonzero(both_active))
            diagnostics["dual_strict_consensus_genes"] = int(np.count_nonzero(agree_mask))
            diagnostics["dual_blend_changed_genes"] = changed_counts["dual_blend"]

        per_population.append({
            "population": pop,
            "best_control": best_control,
            "best_control_mae": float(best_control_mae),
            "metrics": metrics,
            "candidate_summary": candidate_summary,
            "diagnostics": diagnostics,
        })

    # Overall wins per candidate (populations strictly beating all controls)
    candidate_wins: dict[str, dict[str, Any]] = {}
    for cand in active_candidates:
        wins = sum(
            1 for entry in per_population if entry["candidate_summary"][cand]["strict_gate_pass"]
        )
        candidate_wins[cand] = {
            "wins": int(wins),
            "total_populations": int(n_pop),
            "strict_gate_pass": bool(wins == n_pop),
            "strict_gate_status": "PASS" if wins == n_pop else "FAIL",
        }

    report: dict[str, Any] = {
        "n_genes": n_genes,
        "n_populations": n_pop,
        "populations": pop_list,
        "top_k": min(int(top_k), n_genes),
        "min_expr_gate": float(min_expr_gate),
        "controls": active_controls,
        "candidates": active_candidates,
        "modes": eval_modes,
        "candidate_wins": candidate_wins,
        "per_population": per_population,
    }
    if metadata is not None:
        report["metadata"] = dict(metadata)
    return report


def _fmt_num(value: float | None, digits: int = 5, signed: bool = False) -> str:
    if value is None:
        return "NA"
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return format(value, spec)


def format_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Render a head-to-head comparison report as crisp Markdown tables."""
    controls = list(report["controls"])
    candidates = list(report["candidates"])
    modes = [*controls, *candidates]
    control_set = set(controls)

    lines: list[str] = [
        "# Head-to-Head Engine Comparison & Zero-Leakage Consensus",
        "",
        f"- **Populations:** {', '.join(report['populations'])}",
        f"- **Gene Panel:** {report['n_genes']:,} (Top-K = {report['top_k']})",
        f"- **Zero-Leakage Expression Gate (`min_expr_gate`):** `{report['min_expr_gate']:.2f}` log1p CPM",
    ]
    meta = report.get("metadata") or {}
    if meta.get("cellgemma_npz"):
        lines.append(f"- **CellGemma Export:** `{meta['cellgemma_npz']}`")
    if meta.get("cytosig_source"):
        lines.append(f"- **CytoSig v3 Source:** `{meta['cytosig_source']}`")
    if meta.get("endpoint"):
        lines.append(f"- **Held-Out Endpoint:** `{meta['endpoint']}`")
    if meta.get("cellgemma_truncated"):
        lines.append(
            f"- **CellGemma Truncation Flag:** WARNING — `{meta['cellgemma_truncated']}` generation(s) truncated"
        )

    lines.extend([
        "",
        "## Per-Population Metrics",
        "",
        "| Population | Mode | Role | Full MAE | Top-500 MAE | Delta Spearman | Top-500 Spearman | Sign Agree | Top-500 Sign | P@20 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for entry in report["per_population"]:
        pop = entry["population"]
        for mode in modes:
            if mode not in entry["metrics"]:
                continue
            m = entry["metrics"][mode]
            role = "control" if mode in control_set else "candidate"
            lines.append(
                f"| {pop} | `{mode}` | {role} "
                f"| {_fmt_num(m['full_mae'], 5)} "
                f"| {_fmt_num(m['top_500_mae'], 5)} "
                f"| {_fmt_num(m['delta_spearman'], 4)} "
                f"| {_fmt_num(m.get('top_500_delta_spearman'), 4)} "
                f"| {_fmt_num(m['sign_agreement'], 4)} "
                f"| {_fmt_num(m.get('top_500_sign_agreement'), 4)} "
                f"| {_fmt_num(m.get('precision_at_20'), 4)} |"
            )

    lines.extend([
        "",
        "## Candidate Summary vs. Controls (Lower MAE Is Better)",
        "",
        "| Population | Candidate | Best Control | Cand - Off | Cand - Best Ctrl | Changed Genes | Strict Gate |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for entry in report["per_population"]:
        pop = entry["population"]
        for cand in candidates:
            s = entry["candidate_summary"][cand]
            status = "PASS" if s["strict_gate_pass"] else "FAIL"
            lines.append(
                f"| {pop} | `{cand}` | `{s['best_control']}` "
                f"| {_fmt_num(s['delta_vs_off'], 5, signed=True)} "
                f"| {_fmt_num(s['delta_vs_best_control'], 5, signed=True)} "
                f"| {s['n_changed_genes']} | {status} |"
            )

    lines.extend([
        "",
        "## Zero-Leakage Gate & Consensus Diagnostics",
        "",
        "| Population | CG Raw Changed | Gated Out (start <= gate) | CG Gated Retained | CytoSig v3 Changed | Dual Active Overlap | Strict Consensus Genes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for entry in report["per_population"]:
        d = entry["diagnostics"]
        cyto_n = d.get("cytosig_v3_changed_genes", "NA")
        ov_n = d.get("dual_active_overlap_genes", "NA")
        sc_n = d.get("dual_strict_consensus_genes", "NA")
        lines.append(
            f"| {entry['population']} "
            f"| {d['cellgemma_raw_changed_genes']} "
            f"| {d['cellgemma_gated_out_genes']} "
            f"| {d['cellgemma_retained_genes']} "
            f"| {cyto_n} | {ov_n} | {sc_n} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cellgemma_npz", type=Path, help="Frozen CellGemma trajectory export (.npz)")
    parser.add_argument(
        "endpoint",
        type=Path,
        help="Held-out endpoint expression (.npz, .json, or Geneid x samples .tsv)",
    )
    parser.add_argument(
        "--cytosig-npz",
        type=Path,
        default=None,
        help="Optional saved CytoSig v3 prediction export (.npz)",
    )
    parser.add_argument(
        "--priors-dir",
        type=Path,
        default=None,
        help="Optional priors directory to run PairwiseCytoSigOperator (v3) directly from frozen start",
    )
    parser.add_argument(
        "--cytosig-tsv",
        type=Path,
        default=None,
        help="Optional explicit CytoSig centroid matrix path when using --priors-dir",
    )
    parser.add_argument(
        "--lr-tsv",
        type=Path,
        default=None,
        help="Optional explicit OmniPath L-R table path when using --priors-dir",
    )
    parser.add_argument(
        "--species",
        default="human",
        help="Species for OmniPath L-R lookup in --priors-dir (default: human)",
    )
    parser.add_argument(
        "--endpoint-cols",
        nargs="+",
        default=None,
        help="Column names in .tsv endpoint matching export populations (space- or comma-separated)",
    )
    parser.add_argument(
        "--endpoint-units",
        choices=("counts", "RPKM", "log1p"),
        default="counts",
        help="Units of .tsv endpoint matrix before log1p transform (default: counts)",
    )
    parser.add_argument(
        "--min-expr-gate",
        type=float,
        default=DEFAULT_MIN_EXPR_GATE,
        help="Zero-leakage baseline expression floor in log1p CPM for cellgemma_expr_gated (default: 0.5)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K_GENES,
        help="Top changing genes for Top-K MAE/Spearman/Sign metrics (default: 500)",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown output path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.cytosig_npz is not None and args.priors_dir is not None:
        parser.error("Specify at most one of --cytosig-npz or --priors-dir")

    trajectories, genes, symbols, populations, cg_meta = load_cellgemma_export(args.cellgemma_npz)
    starts = trajectories["exchange"][0]
    endpoint_arr = load_endpoint(
        args.endpoint,
        genes,
        populations,
        endpoint_cols=args.endpoint_cols,
        endpoint_units=args.endpoint_units,
    )

    cytosig_pred: np.ndarray | None = None
    cytosig_source: str | None = None
    if args.cytosig_npz is not None:
        cytosig_pred = load_cytosig_prediction(
            args.cytosig_npz, genes, populations, expected_start=starts
        )
        cytosig_source = str(args.cytosig_npz)
    elif args.priors_dir is not None:
        cytosig_pred = run_cytosig_v3_from_priors(
            starts,
            symbols,
            args.priors_dir,
            cytosig_tsv=args.cytosig_tsv,
            lr_tsv=args.lr_tsv,
            species=args.species,
        )
        cytosig_source = f"PairwiseCytoSigOperator(v3) from {args.priors_dir}"

    provenance: dict[str, Any] = {
        "cellgemma_npz": str(args.cellgemma_npz),
        "cellgemma_sha256": _file_sha256(args.cellgemma_npz),
        "endpoint": str(args.endpoint),
        "endpoint_sha256": _file_sha256(args.endpoint),
        "endpoint_cols": _parse_endpoint_cols(args.endpoint_cols),
        "endpoint_units": args.endpoint_units if args.endpoint.suffix.lower() in (".tsv", ".txt") else "log1p",
        "cellgemma_truncated": int(cg_meta.get("truncated", 0) or 0),
    }
    if cytosig_source is not None:
        provenance["cytosig_source"] = cytosig_source
    if args.cytosig_npz is not None:
        provenance["cytosig_sha256"] = _file_sha256(args.cytosig_npz)

    report = compare_engines(
        trajectories,
        endpoint_arr,
        genes,
        populations,
        cytosig_pred=cytosig_pred,
        min_expr_gate=args.min_expr_gate,
        top_k=args.top_k,
        metadata=provenance,
    )
    md = format_comparison_markdown(report)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
