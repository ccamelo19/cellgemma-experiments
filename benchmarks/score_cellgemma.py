"""Frozen CellGemma trajectory scorer using pure NumPy and Python stdlib.

Scores a frozen Colab trajectory export (``.npz`` containing ``off``, ``fixed``,
and ``exchange`` trajectories along with top-level ``genes``/``populations`` or
Colab ``metadata`` JSON containing ``ids``/``labels``, plus optional trajectories
such as ``sender_permutation``) against held-out endpoint expression profiles.

No ``scipy`` dependency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

TOP_K_GENES = 500
REQUIRED_TRAJECTORIES = ("off", "fixed", "exchange")
OPTIONAL_TRAJECTORIES = ("sender_permutation", "first_receives", "second_receives")
CONTROLS = ("off", "fixed", "direct", "scale99")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-indexed tie-averaged ranks for a 1D finite float array."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Expected a 1D array for ranking")
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_x[end] == sorted_x[start]:
            end += 1
        # Average of 1-indexed positions [start + 1 .. end].
        avg_rank = 0.5 * ((start + 1) + end)
        ranks_sorted[start:end] = avg_rank
        start = end
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pure NumPy tie-averaged Spearman rank correlation.

    Returns ``None`` if either vector is constant or has fewer than 2 elements.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Spearman inputs must be 1D arrays of equal shape")
    if a.size < 2:
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite values in Spearman input")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    if denom == 0.0:
        return None
    corr = float(np.dot(da, db) / denom)
    return float(np.clip(corr, -1.0, 1.0))


def score_profile(
    pred: np.ndarray,
    actual: np.ndarray,
    start: np.ndarray,
    top_k: int = TOP_K_GENES,
) -> dict[str, Any]:
    """Score a single predicted expression profile against endpoint and start.

    Computes:
      - ``full_mae``: full-panel mean absolute error.
      - ``top_500_mae``: MAE on the ``top_k`` genes with largest ``|actual - start|``.
      - ``delta_spearman``: tie-averaged Spearman correlation on ``Δx = x - x(0)``.
      - ``sign_agreement``: exact three-way sign agreement on ``Δx = x - x(0)``.
      - ``top_500_delta_spearman``: tie-averaged Spearman on ``top_k`` changing genes.
      - ``top_500_sign_agreement``: exact three-way sign agreement on ``top_k`` changing genes.
      - ``precision_at_20``: directional precision among top-20 genes with largest
        ``|pred - start|`` (``None`` if fewer than 1 gene changed).
    """
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(actual, dtype=np.float64)
    s = np.asarray(start, dtype=np.float64)
    if p.ndim != 1 or p.shape != y.shape or p.shape != s.shape or p.size == 0:
        raise ValueError("pred, actual, and start must be non-empty 1D arrays of equal shape")
    if not (np.isfinite(p).all() and np.isfinite(y).all() and np.isfinite(s).all()):
        raise ValueError("Nonfinite value in profile")

    pred_delta = p - s
    actual_delta = y - s
    abs_err = np.abs(p - y)

    k = min(int(top_k), p.size)
    if k <= 0:
        raise ValueError("top_k must be positive")
    if k == p.size:
        top_idx = np.arange(p.size)
    else:
        abs_delta = np.abs(actual_delta)
        top_idx = np.argsort(-abs_delta, kind="mergesort")[:k]

    changed = np.flatnonzero(pred_delta != 0.0)
    if changed.size < 1:
        precision_at_20: float | None = None
    else:
        top20_changed = changed[np.argsort(-np.abs(pred_delta[changed]), kind="mergesort")[:20]]
        hits = (np.sign(pred_delta[top20_changed]) == np.sign(actual_delta[top20_changed])) & (
            pred_delta[top20_changed] != 0.0
        )
        precision_at_20 = float(np.mean(hits))

    return {
        "full_mae": float(abs_err.mean()),
        "top_500_mae": float(abs_err[top_idx].mean()),
        "top_k": k,
        "delta_spearman": spearman_corr(pred_delta, actual_delta),
        "sign_agreement": float(np.mean(np.sign(pred_delta) == np.sign(actual_delta))),
        "top_500_delta_spearman": spearman_corr(pred_delta[top_idx], actual_delta[top_idx]),
        "top_500_sign_agreement": float(
            np.mean(np.sign(pred_delta[top_idx]) == np.sign(actual_delta[top_idx]))
        ),
        "precision_at_20": precision_at_20,
    }


def _extract_endpoint_arrays(
    endpoint: Mapping[str, Any] | np.ndarray,
    populations: Sequence[str],
    genes: Sequence[str],
) -> np.ndarray:
    """Validate and return endpoint matrix with shape ``(n_pop, n_genes)``."""
    n_pop = len(populations)
    n_genes = len(genes)

    if isinstance(endpoint, np.ndarray):
        arr = np.asarray(endpoint, dtype=np.float64)
    elif isinstance(endpoint, Mapping):
        if "genes" in endpoint:
            ep_genes = [str(g) for g in endpoint["genes"]]
            if ep_genes != list(genes):
                raise ValueError("Endpoint gene panel does not match trajectory export")
        if "populations" in endpoint:
            ep_pops = [str(p) for p in endpoint["populations"]]
            if ep_pops != list(populations):
                raise ValueError("Endpoint populations do not match trajectory export")
        for key in ("endpoint", "expression", "profiles", "y", "cpm_log"):
            if key in endpoint:
                arr = np.asarray(endpoint[key], dtype=np.float64)
                break
        else:
            # Allow dict mapping population name -> 1D vector.
            if all(pop in endpoint for pop in populations):
                arr = np.stack([np.asarray(endpoint[pop], dtype=np.float64) for pop in populations])
            else:
                raise ValueError(
                    "Endpoint mapping must contain an array key "
                    "('endpoint', 'expression', 'profiles', 'y', 'cpm_log') "
                    "or population keys"
                )
    else:
        raise TypeError("endpoint must be a numpy ndarray or mapping")

    if arr.shape != (n_pop, n_genes):
        raise ValueError(f"Expected endpoint shape {(n_pop, n_genes)}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Endpoint contains nonfinite values")
    return arr


def trajectory_predictions(trajectories, n_pop, n_genes):
    """Build the same matched endpoints for the single, batch and engine scorers."""
    for mode in REQUIRED_TRAJECTORIES:
        if mode not in trajectories:
            raise ValueError(f"Missing required trajectory '{mode}'")

    has_sender_perm = (
        "sender_permutation" in trajectories
        and trajectories["sender_permutation"] is not None
    )
    modes_to_parse = list(REQUIRED_TRAJECTORIES)
    if has_sender_perm:
        modes_to_parse.append("sender_permutation")

    one_way = ("first_receives", "second_receives")
    if any(trajectories.get(key) is not None for key in one_way):
        if n_pop != 2 or any(trajectories.get(key) is None for key in one_way):
            raise ValueError("One-way scoring requires both directions and two populations")
        modes_to_parse.extend(one_way)

    parsed: dict[str, np.ndarray] = {}
    for mode in modes_to_parse:
        arr = np.asarray(trajectories[mode], dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (n_pop, n_genes) or arr.shape[0] < 2:
            raise ValueError(
                f"Trajectory '{mode}' must have shape (steps+1, {n_pop}, {n_genes}) "
                f"with steps >= 1, got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Trajectory '{mode}' contains nonfinite values")
        parsed[mode] = arr

    starts = parsed["exchange"][0]
    for mode in modes_to_parse:
        if mode == "exchange":
            continue
        if parsed[mode].shape != parsed["exchange"].shape:
            raise ValueError(f"Trajectory '{mode}' has a different number of steps")
        if not np.allclose(parsed[mode][0], starts, rtol=0.0, atol=1e-12):
            raise ValueError(f"Trajectory '{mode}' initial state does not match 'exchange'")

    # Direct midpoint control: for each population i, average of own start and
    # mean of all other populations' starts (reduces to (x_i + x_partner) / 2 for n_pop == 2).
    direct = np.empty_like(starts)
    for i in range(n_pop):
        other_mean = np.delete(starts, i, axis=0).mean(axis=0)
        direct[i] = 0.5 * (starts[i] + other_mean)

    # Phase 6 global shrinkage control: 0.99 * starts.
    scale99 = 0.99 * starts

    final_preds: dict[str, np.ndarray] = {
        "off": parsed["off"][-1],
        "fixed": parsed["fixed"][-1],
        "direct": direct,
        "scale99": scale99,
        "exchange": parsed["exchange"][-1],
    }
    if has_sender_perm:
        final_preds["sender_permutation"] = parsed["sender_permutation"][-1]
    if "first_receives" in parsed:
        # Score only each enabled receiver. The other population stayed at t=0.
        for i, key in enumerate(one_way):
            if not np.allclose(parsed[key][:, 1-i], starts[1-i], rtol=0.0, atol=1e-12):
                raise ValueError(f"Trajectory '{key}' changed the disabled receiver")
        final_preds["one_way"] = np.stack([parsed[key][-1, i] for i, key in enumerate(one_way)])
    return starts, final_preds


def score_trajectories(
    trajectories: Mapping[str, np.ndarray],
    endpoint: Mapping[str, Any] | np.ndarray,
    genes: Sequence[str],
    populations: Sequence[str],
    top_k: int = TOP_K_GENES,
) -> dict[str, Any]:
    """Score frozen CellGemma trajectories against held-out endpoint profiles.

    Parameters
    ----------
    trajectories:
        Mapping containing ``"off"``, ``"fixed"``, and ``"exchange"`` arrays of
        shape ``(n_steps + 1, n_pop, n_genes)`` where index ``0`` is the initial
        state and index ``-1`` is the final predicted state.
    endpoint:
        Held-out endpoint expression array of shape ``(n_pop, n_genes)``, or a
        mapping containing it (optionally with ``genes`` and ``populations`` for
        panel validation).
    genes:
        Ordered gene names of length ``n_genes``.
    populations:
        Ordered population names of length ``n_pop`` (must have ``n_pop >= 2``).
    top_k:
        Number of largest changing genes (by ``|endpoint - start|``) for the
        ``top_500_mae`` metric. Defaults to ``500``.

    Returns
    -------
    dict
        Structured report with per-population metrics for ``exchange``, ``off``
        (persistence), ``fixed`` (fixed-sender), ``direct`` (midpoint),
        ``scale99`` (``0.99 * start``), optional ``sender_permutation`` and paired ``one_way``, plus
        Tier 2B diagnostics and strict-gate PASS/FAIL status.
    """
    gene_list = [str(g) for g in genes]
    pop_list = [str(p) for p in populations]
    if not gene_list or len(set(gene_list)) != len(gene_list):
        raise ValueError("genes must be non-empty and unique")
    if len(pop_list) < 2 or len(set(pop_list)) != len(pop_list):
        raise ValueError("populations must have at least two unique entries")

    n_pop, n_genes = len(pop_list), len(gene_list)
    starts, final_preds = trajectory_predictions(trajectories, n_pop, n_genes)
    actual = _extract_endpoint_arrays(endpoint, pop_list, gene_list)
    has_sender_perm = "sender_permutation" in final_preds
    active_controls = list(CONTROLS)
    active_controls.extend(m for m in ("sender_permutation", "one_way") if m in final_preds)
    eval_modes = (*active_controls, "exchange")

    per_population: list[dict[str, Any]] = []
    wins = 0
    for i, pop in enumerate(pop_list):
        metrics = {
            mode: score_profile(final_preds[mode][i], actual[i], starts[i], top_k=top_k)
            for mode in eval_modes
        }
        exchange_mae = metrics["exchange"]["full_mae"]
        best_control = min(active_controls, key=lambda m: metrics[m]["full_mae"])
        best_control_mae = metrics[best_control]["full_mae"]
        delta_vs_best = exchange_mae - best_control_mae
        strict_pass = all(exchange_mae < metrics[m]["full_mae"] for m in active_controls)
        if strict_pass:
            wins += 1

        exchange_vs_sender_perm = (
            float(exchange_mae - metrics["sender_permutation"]["full_mae"])
            if has_sender_perm
            else None
        )

        per_population.append({
            "population": pop,
            "metrics": metrics,
            "best_control": best_control,
            "delta_vs_best_control": float(delta_vs_best),
            "deltas_vs_controls": {
                m: float(exchange_mae - metrics[m]["full_mae"]) for m in active_controls
            },
            "exchange_vs_sender_permutation": exchange_vs_sender_perm,
            "strict_gate_pass": bool(strict_pass),
        })

    overall_pass = wins == n_pop
    return {
        "n_genes": n_genes,
        "n_populations": n_pop,
        "populations": pop_list,
        "controls": active_controls,
        "top_k": min(int(top_k), n_genes),
        "strict_gate_pass": bool(overall_pass),
        "strict_gate_status": "PASS" if overall_pass else "FAIL",
        "wins": int(wins),
        "total_populations": int(n_pop),
        "per_population": per_population,
    }


def _fmt_num(value: float | None, digits: int = 5) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def format_summary_table(report: Mapping[str, Any]) -> str:
    """Format a scoring report as a human-readable Markdown summary table."""
    canonical_modes = ("off", "fixed", "direct", "scale99", "sender_permutation", "one_way", "exchange")
    if "controls" in report:
        controls = list(report["controls"])
    elif report.get("per_population"):
        sample_metrics = report["per_population"][0]["metrics"]
        controls = [m for m in canonical_modes if m != "exchange" and m in sample_metrics]
    else:
        controls = list(CONTROLS)

    if len(controls) > 1:
        controls_label = ", ".join(controls[:-1]) + f", and {controls[-1]}"
    elif controls:
        controls_label = controls[0]
    else:
        controls_label = "controls"
    has_sender_perm = "sender_permutation" in controls

    lines = [
        f"Strict Gate: **{report['strict_gate_status']}** "
        f"({report['wins']}/{report['total_populations']} populations strictly beat "
        f"{controls_label} controls)",
        "",
        "| Population | Mode | Full MAE | Top-500 MAE | Delta Spearman | Top-500 Spearman | Sign Agree | Top-500 Sign | P@20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in report["per_population"]:
        pop = entry["population"]
        for mode in canonical_modes:
            if mode not in entry["metrics"]:
                continue
            m = entry["metrics"][mode]
            lines.append(
                f"| {pop} | {mode} "
                f"| {_fmt_num(m['full_mae'])} "
                f"| {_fmt_num(m['top_500_mae'])} "
                f"| {_fmt_num(m['delta_spearman'], 4)} "
                f"| {_fmt_num(m.get('top_500_delta_spearman'), 4)} "
                f"| {_fmt_num(m['sign_agreement'], 4)} "
                f"| {_fmt_num(m.get('top_500_sign_agreement'), 4)} "
                f"| {_fmt_num(m.get('precision_at_20'), 4)} |"
            )
    if has_sender_perm:
        lines.extend([
            "",
            "| Population | Best Control | Exchange - Best | Exchange - SenderPerm | Status |",
            "|---|---|---:|---:|---|",
        ])
        for entry in report["per_population"]:
            status = "PASS" if entry["strict_gate_pass"] else "FAIL"
            lines.append(
                f"| {entry['population']} | {entry['best_control']} "
                f"| {_fmt_num(entry['delta_vs_best_control'])} "
                f"| {_fmt_num(entry.get('exchange_vs_sender_permutation'))} | {status} |"
            )
    else:
        lines.extend([
            "",
            "| Population | Best Control | Exchange - Best | Status |",
            "|---|---|---:|---|",
        ])
        for entry in report["per_population"]:
            status = "PASS" if entry["strict_gate_pass"] else "FAIL"
            lines.append(
                f"| {entry['population']} | {entry['best_control']} "
                f"| {_fmt_num(entry['delta_vs_best_control'])} | {status} |"
            )
    return "\n".join(lines)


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
        raise ValueError(f"Trajectory export {path} has unsupported metadata format")
    if not isinstance(parsed, dict):
        raise ValueError(f"Trajectory export {path} metadata JSON must be an object")
    return parsed


def _load_export_npz(path: Path) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    with np.load(path, allow_pickle=False) as archive:
        missing_traj = [k for k in REQUIRED_TRAJECTORIES if k not in archive.files]
        if missing_traj:
            raise ValueError(f"Trajectory export {path} is missing keys: {missing_traj}")

        trajectories = {k: np.asarray(archive[k], dtype=np.float64) for k in REQUIRED_TRAJECTORIES}
        for k in OPTIONAL_TRAJECTORIES:
            if k in archive.files:
                trajectories[k] = np.asarray(archive[k], dtype=np.float64)

        need_meta = "genes" not in archive.files or "populations" not in archive.files
        meta: dict[str, Any] = {}
        if need_meta and "metadata" in archive.files:
            meta = _parse_metadata_json(archive["metadata"], path)

        missing: list[str] = []
        if "genes" in archive.files:
            genes = [str(g) for g in archive["genes"].tolist()]
        elif isinstance(meta.get("ids"), list):
            genes = [str(g) for g in meta["ids"]]
        elif isinstance(meta.get("genes"), list):
            genes = [str(g) for g in meta["genes"]]
        else:
            genes = []
            missing.append("genes")

        if "populations" in archive.files:
            populations = [str(p) for p in archive["populations"].tolist()]
        elif isinstance(meta.get("labels"), list):
            populations = [str(p) for p in meta["labels"]]
        elif isinstance(meta.get("populations"), list):
            populations = [str(p) for p in meta["populations"]]
        else:
            populations = []
            missing.append("populations")

        if missing:
            raise ValueError(f"Trajectory export {path} is missing keys: {missing}")
    return trajectories, genes, populations


def _load_endpoint(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {k: archive[k] for k in archive.files}
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported endpoint file format: {path.suffix} (expected .npz or .json)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_npz", type=Path, help="Frozen Colab trajectory export (.npz)")
    parser.add_argument("endpoint", type=Path, help="Held-out endpoint expression (.npz or .json)")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--top-k", type=int, default=TOP_K_GENES, help="Top changing genes for MAE (default: 500)")
    args = parser.parse_args(argv)

    trajectories, genes, populations = _load_export_npz(args.export_npz)
    endpoint = _load_endpoint(args.endpoint)
    report = score_trajectories(trajectories, endpoint, genes, populations, top_k=args.top_k)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(format_summary_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
