"""Wet-lab translator & decision-report generator for frozen simulator predictions.

Converts frozen CellGemma or PairwiseCytoSig prediction exports (.npz or .json)
into a clinician- and wet-lab-biologist-readable dossier:
  - Markdown decision report (provenance, truncation checks, active signaling
    axes, Top-15 Up/Down responders with curated NSCLC/IO pathway tags,
    optional Dual-Engine consensus, optional Direct vs. Transwell contact
    contrast, 12-gene qPCR validation panel, optional 2D spatial sensitivity)
  - Ready-to-share CSV qPCR validation panel
  - Machine-readable JSON summary

100% pure NumPy + Python stdlib (no scipy dependency).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Canonical housekeeping reference candidates for qPCR normalization.
HOUSEKEEPING_CANDIDATES: tuple[str, ...] = ("ACTB", "GAPDH", "RPLP0", "B2M", "HPRT1")

# Default L-R channel pairs for baseline proxy fallback when rollout events or
# explicit operator channel activities are absent.
DEFAULT_LR_CHANNELS: tuple[tuple[str, str], ...] = (
    ("IFNG", "IFNGR1"),
    ("IL10", "IL10RA"),
    ("TNF", "TNFRSF1A"),
    ("IL6", "IL6R"),
    ("IL4", "IL4R"),
    ("IL7", "IL7R"),
    ("TGFB1", "TGFBR1"),
    ("CD274", "PDCD1"),
    ("CXCL9", "CXCR3"),
    ("CXCL10", "CXCR3"),
    ("CCL2", "CCR2"),
    ("EGF", "EGFR"),
    ("HGF", "MET"),
    ("VEGFA", "KDR"),
)

# Curated canonical NSCLC / Immuno-Oncology hallmark gene -> pathway dictionary
# (112 canonical genes spanning 7 clinically actionable signaling programs).
NSCLC_IO_PATHWAYS: dict[str, str] = {
    # IFN-gamma / JAK-STAT (22 genes)
    "STAT1": "IFN-gamma / JAK-STAT",
    "STAT2": "IFN-gamma / JAK-STAT",
    "IRF1": "IFN-gamma / JAK-STAT",
    "IRF7": "IFN-gamma / JAK-STAT",
    "IRF9": "IFN-gamma / JAK-STAT",
    "JAK1": "IFN-gamma / JAK-STAT",
    "JAK2": "IFN-gamma / JAK-STAT",
    "GBP1": "IFN-gamma / JAK-STAT",
    "GBP2": "IFN-gamma / JAK-STAT",
    "GBP4": "IFN-gamma / JAK-STAT",
    "GBP5": "IFN-gamma / JAK-STAT",
    "CXCL9": "IFN-gamma / JAK-STAT",
    "CXCL10": "IFN-gamma / JAK-STAT",
    "CXCL11": "IFN-gamma / JAK-STAT",
    "IDO1": "IFN-gamma / JAK-STAT",
    "B2M": "IFN-gamma / JAK-STAT",
    "HLA-A": "IFN-gamma / JAK-STAT",
    "HLA-B": "IFN-gamma / JAK-STAT",
    "HLA-C": "IFN-gamma / JAK-STAT",
    "HLA-DRA": "IFN-gamma / JAK-STAT",
    "TAP1": "IFN-gamma / JAK-STAT",
    "TAP2": "IFN-gamma / JAK-STAT",
    "PSMB8": "IFN-gamma / JAK-STAT",
    "PSMB9": "IFN-gamma / JAK-STAT",
    "ISG15": "IFN-gamma / JAK-STAT",
    "IFNG": "IFN-gamma / JAK-STAT",
    "IFNGR1": "IFN-gamma / JAK-STAT",
    "IFNGR2": "IFN-gamma / JAK-STAT",
    # TNF / NF-kB (15 genes)
    "TNF": "TNF / NF-kB",
    "TNFRSF1A": "TNF / NF-kB",
    "TNFRSF1B": "TNF / NF-kB",
    "NFKBIA": "TNF / NF-kB",
    "NFKB1": "TNF / NF-kB",
    "NFKB2": "TNF / NF-kB",
    "RELA": "TNF / NF-kB",
    "RELB": "TNF / NF-kB",
    "TNFAIP3": "TNF / NF-kB",
    "CCL2": "TNF / NF-kB",
    "CCL5": "TNF / NF-kB",
    "CXCL1": "TNF / NF-kB",
    "CXCL8": "TNF / NF-kB",
    "ICAM1": "TNF / NF-kB",
    "VCAM1": "TNF / NF-kB",
    "BIRC3": "TNF / NF-kB",
    "PTGS2": "TNF / NF-kB",
    # IL-6 / STAT3 (11 genes)
    "IL6": "IL-6 / STAT3",
    "IL6R": "IL-6 / STAT3",
    "IL6ST": "IL-6 / STAT3",
    "STAT3": "IL-6 / STAT3",
    "SOCS3": "IL-6 / STAT3",
    "SOCS1": "IL-6 / STAT3",
    "VEGFA": "IL-6 / STAT3",
    "BCL2L1": "IL-6 / STAT3",
    "MCL1": "IL-6 / STAT3",
    "PIM1": "IL-6 / STAT3",
    "OSM": "IL-6 / STAT3",
    # Immune Checkpoint / Exhaustion (16 genes)
    "CD274": "Immune Checkpoint / Exhaustion",
    "PDCD1": "Immune Checkpoint / Exhaustion",
    "PDCD1LG2": "Immune Checkpoint / Exhaustion",
    "LAG3": "Immune Checkpoint / Exhaustion",
    "HAVCR2": "Immune Checkpoint / Exhaustion",
    "TIGIT": "Immune Checkpoint / Exhaustion",
    "CTLA4": "Immune Checkpoint / Exhaustion",
    "TOX": "Immune Checkpoint / Exhaustion",
    "TOX2": "Immune Checkpoint / Exhaustion",
    "ENTPD1": "Immune Checkpoint / Exhaustion",
    "VSIR": "Immune Checkpoint / Exhaustion",
    "BTLA": "Immune Checkpoint / Exhaustion",
    "GZMB": "Immune Checkpoint / Exhaustion",
    "GZMA": "Immune Checkpoint / Exhaustion",
    "PRF1": "Immune Checkpoint / Exhaustion",
    "NKG7": "Immune Checkpoint / Exhaustion",
    "EOMES": "Immune Checkpoint / Exhaustion",
    "TBX21": "Immune Checkpoint / Exhaustion",
    # TGF-beta / EMT / Fibrosis (18 genes)
    "TGFB1": "TGF-beta / EMT / Fibrosis",
    "TGFBR1": "TGF-beta / EMT / Fibrosis",
    "TGFBR2": "TGF-beta / EMT / Fibrosis",
    "SMAD2": "TGF-beta / EMT / Fibrosis",
    "SMAD3": "TGF-beta / EMT / Fibrosis",
    "VIM": "TGF-beta / EMT / Fibrosis",
    "SNAI1": "TGF-beta / EMT / Fibrosis",
    "SNAI2": "TGF-beta / EMT / Fibrosis",
    "ZEB1": "TGF-beta / EMT / Fibrosis",
    "ZEB2": "TGF-beta / EMT / Fibrosis",
    "TWIST1": "TGF-beta / EMT / Fibrosis",
    "FN1": "TGF-beta / EMT / Fibrosis",
    "COL1A1": "TGF-beta / EMT / Fibrosis",
    "COL1A2": "TGF-beta / EMT / Fibrosis",
    "COL3A1": "TGF-beta / EMT / Fibrosis",
    "SERPINE1": "TGF-beta / EMT / Fibrosis",
    "MMP2": "TGF-beta / EMT / Fibrosis",
    "MMP9": "TGF-beta / EMT / Fibrosis",
    "CDH1": "TGF-beta / EMT / Fibrosis",
    "CDH2": "TGF-beta / EMT / Fibrosis",
    "ACTA2": "TGF-beta / EMT / Fibrosis",
    # RTK / Lung Oncogenic (15 genes)
    "EGFR": "RTK / Lung Oncogenic",
    "ERBB2": "RTK / Lung Oncogenic",
    "ERBB3": "RTK / Lung Oncogenic",
    "MET": "RTK / Lung Oncogenic",
    "ALK": "RTK / Lung Oncogenic",
    "ROS1": "RTK / Lung Oncogenic",
    "RET": "RTK / Lung Oncogenic",
    "TACSTD2": "RTK / Lung Oncogenic",
    "KRAS": "RTK / Lung Oncogenic",
    "BRAF": "RTK / Lung Oncogenic",
    "MYC": "RTK / Lung Oncogenic",
    "CCND1": "RTK / Lung Oncogenic",
    "CDK4": "RTK / Lung Oncogenic",
    "NKX2-1": "RTK / Lung Oncogenic",
    "EPCAM": "RTK / Lung Oncogenic",
    # Myeloid / Macrophage Polarization (12 genes)
    "CD163": "Myeloid / Macrophage Polarization",
    "MRC1": "Myeloid / Macrophage Polarization",
    "ARG1": "Myeloid / Macrophage Polarization",
    "IL1B": "Myeloid / Macrophage Polarization",
    "IL10": "Myeloid / Macrophage Polarization",
    "CXCL12": "Myeloid / Macrophage Polarization",
    "SPP1": "Myeloid / Macrophage Polarization",
    "CD68": "Myeloid / Macrophage Polarization",
    "CSF1R": "Myeloid / Macrophage Polarization",
    "TREM2": "Myeloid / Macrophage Polarization",
    "MARCO": "Myeloid / Macrophage Polarization",
    "NOS2": "Myeloid / Macrophage Polarization",
}


def annotate_pathway(gene_symbol: str, default: str = "Unannotated") -> str:
    """Return curated NSCLC / Immuno-Oncology pathway tag for a gene symbol."""
    if not gene_symbol:
        return default
    return NSCLC_IO_PATHWAYS.get(gene_symbol.strip().upper(), default)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-indexed tie-averaged ranks for a 1D finite float array."""
    x = np.asarray(values, dtype=np.float64)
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
        ranks_sorted[start:end] = 0.5 * ((start + 1) + end)
        start = end
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pure NumPy tie-averaged Spearman rank correlation."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    if denom == 0.0:
        return None
    return float(np.clip(np.dot(da, db) / denom, -1.0, 1.0))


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


def _maybe_parse_json(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    text = _decode_str(val).strip()
    if not text:
        return {}
    return json.loads(text)


@dataclass
class PredictionBundle:
    """Normalized prediction payload from CellGemma, PairwiseCytoSig, or generic export."""

    populations: tuple[str, ...]
    genes: tuple[str, ...]
    symbols: tuple[str, ...]
    start: np.ndarray        # float64[n_pop, n_genes]
    predicted: np.ndarray    # float64[n_pop, n_genes]
    source_path: str | None = None
    sha256: str | None = None
    engine: str = "unknown"
    assay: str = "direct"
    steps: int | None = None
    truncated: int = 0
    truncation_warning: str = ""
    unique_calls: int | None = None
    active_channels: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    channel_source: str = "none"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.start = np.asarray(self.start, dtype=np.float64)
        self.predicted = np.asarray(self.predicted, dtype=np.float64)
        n_pop = len(self.populations)
        n_genes = len(self.genes)
        if n_pop < 1 or n_genes < 1:
            raise ValueError("populations and genes must be non-empty")
        if len(self.symbols) != n_genes:
            raise ValueError(f"Expected {n_genes} symbols, got {len(self.symbols)}")
        if self.start.shape != (n_pop, n_genes):
            raise ValueError(f"Expected start shape {(n_pop, n_genes)}, got {self.start.shape}")
        if self.predicted.shape != (n_pop, n_genes):
            raise ValueError(f"Expected predicted shape {(n_pop, n_genes)}, got {self.predicted.shape}")
        if not (np.isfinite(self.start).all() and np.isfinite(self.predicted).all()):
            raise ValueError("start and predicted arrays must contain only finite values")

    @property
    def delta(self) -> np.ndarray:
        return self.predicted - self.start

    def symbol_index(self) -> dict[str, int]:
        """Map uppercased display symbol (and fallback gene ID) -> gene index."""
        mapping: dict[str, int] = {}
        for idx, (sym, gid) in enumerate(zip(self.symbols, self.genes)):
            key = (sym or gid).strip().upper()
            if key and key not in mapping:
                mapping[key] = idx
        for idx, gid in enumerate(self.genes):
            key = gid.strip().upper()
            if key and key not in mapping:
                mapping[key] = idx
        return mapping


def _extract_channels_from_explicit(
    raw_channels: Any,
    populations: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Normalize explicit active_channels mapping or event list into per-receiver lists."""
    per_pop: dict[str, list[dict[str, Any]]] = {p: [] for p in populations}
    pop_by_lower = {p.lower(): p for p in populations}

    def resolve_pop(ref: Any) -> str:
        if isinstance(ref, (int, np.integer)) and 0 <= int(ref) < len(populations):
            return populations[int(ref)]
        text = str(ref)
        if text in per_pop:
            return text
        return pop_by_lower.get(text.lower(), text)

    def normalize_entry(rec_pop: str, item: Mapping[str, Any]) -> dict[str, Any]:
        sender_raw = item.get("sender")
        if sender_raw is None and len(populations) == 2 and rec_pop in populations:
            sender = populations[1 - populations.index(rec_pop)]
        elif sender_raw is not None:
            sender = resolve_pop(sender_raw)
        else:
            sender = "partner"
        ligand = str(item.get("ligand", item.get("cytokine", item.get("channel", "unknown"))))
        receptor = str(item.get("receptor", ""))
        strength = float(item.get("strength", item.get("activity", item.get("score", 0.0))))
        return {
            "sender": sender,
            "receiver": rec_pop,
            "ligand": ligand,
            "receptor": receptor,
            "strength": strength,
        }

    if isinstance(raw_channels, Mapping):
        for rec_key, items in raw_channels.items():
            rec_pop = resolve_pop(rec_key)
            per_pop.setdefault(rec_pop, [])
            if isinstance(items, Mapping):
                # Map of ligand/channel -> strength
                for ch_name, score in items.items():
                    parts = [s.strip() for s in str(ch_name).replace("->", ":").split(":")]
                    lig = parts[0]
                    rec = parts[1] if len(parts) > 1 else ""
                    per_pop[rec_pop].append(
                        normalize_entry(rec_pop, {"ligand": lig, "receptor": rec, "strength": float(score)})
                    )
            elif isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                for item in items:
                    if isinstance(item, Mapping):
                        per_pop[rec_pop].append(normalize_entry(rec_pop, item))
    elif isinstance(raw_channels, Sequence) and not isinstance(raw_channels, (str, bytes)):
        for item in raw_channels:
            if not isinstance(item, Mapping):
                continue
            rec_pop = resolve_pop(item.get("receiver", populations[0]))
            per_pop.setdefault(rec_pop, [])
            per_pop[rec_pop].append(normalize_entry(rec_pop, item))

    for rec_pop in per_pop:
        per_pop[rec_pop].sort(key=lambda e: (-float(e["strength"]), e["ligand"], e["receptor"]))
    return per_pop


def _extract_channels_from_events(
    events: Sequence[Mapping[str, Any]],
    meta_channels: Sequence[Sequence[str]] | None,
    populations: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate CellGemma rollout events (exchange mode preferred) into ranked axes."""
    channel_pairs = (
        [(str(c[0]), str(c[1])) for c in meta_channels]
        if meta_channels
        else list(DEFAULT_LR_CHANNELS[:6])
    )
    exchange_events = [e for e in events if e.get("mode", "exchange") == "exchange"]
    selected_events = exchange_events if exchange_events else list(events)

    # Aggregate strengths per (receiver_pop, ligand, receptor)
    agg: dict[tuple[str, str, str], list[float]] = {}
    for ev in selected_events:
        rec_raw = ev.get("receiver", 0)
        if isinstance(rec_raw, (int, np.integer)) and 0 <= int(rec_raw) < len(populations):
            rec_pop = populations[int(rec_raw)]
        else:
            rec_pop = str(rec_raw)

        if "channels" in ev and "strengths" in ev:
            ch_list = ev["channels"]
            st_list = ev["strengths"]
            for ch_idx, strength in zip(ch_list, st_list):
                idx = int(ch_idx)
                lig, rec = channel_pairs[idx] if 0 <= idx < len(channel_pairs) else (f"ch{idx}", "")
                agg.setdefault((rec_pop, lig, rec), []).append(float(strength))
        else:
            lig = str(ev.get("ligand", ""))
            rec = str(ev.get("receptor", ""))
            if not lig and "channel" in ev:
                idx = int(ev["channel"])
                if 0 <= idx < len(channel_pairs):
                    lig, rec = channel_pairs[idx]
            strength = float(ev.get("strength", 0.0))
            if lig:
                agg.setdefault((rec_pop, lig, rec), []).append(strength)

    per_pop: dict[str, list[dict[str, Any]]] = {p: [] for p in populations}
    for (rec_pop, lig, rec), vals in agg.items():
        sender = (
            populations[1 - populations.index(rec_pop)]
            if len(populations) == 2 and rec_pop in populations
            else "partner(s)"
        )
        per_pop.setdefault(rec_pop, []).append({
            "sender": sender,
            "receiver": rec_pop,
            "ligand": lig,
            "receptor": rec,
            "strength": float(np.mean(vals)),
            "max_strength": float(np.max(vals)),
            "steps_active": len(vals),
        })
    for rec_pop in per_pop:
        per_pop[rec_pop].sort(key=lambda e: (-float(e["strength"]), e["ligand"], e["receptor"]))
    return per_pop


def _compute_baseline_lr_channels(
    start: np.ndarray,
    symbols: Sequence[str],
    genes: Sequence[str],
    populations: Sequence[str],
    channel_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compute dimensionless RNA L-R proxy (a/(1+a))*(b/(1+b)) from baseline profiles."""
    pairs = list(channel_pairs) if channel_pairs else list(DEFAULT_LR_CHANNELS)
    sym_idx: dict[str, int] = {}
    for idx, (s, g) in enumerate(zip(symbols, genes)):
        k = (s or g).strip().upper()
        if k and k not in sym_idx:
            sym_idx[k] = idx

    per_pop: dict[str, list[dict[str, Any]]] = {p: [] for p in populations}
    n_pop = len(populations)
    for r_i, rec_pop in enumerate(populations):
        for s_i, snd_pop in enumerate(populations):
            if r_i == s_i and n_pop > 1:
                continue
            for lig, rec in pairs:
                l_idx = sym_idx.get(lig.upper())
                r_idx = sym_idx.get(rec.upper())
                if l_idx is None or r_idx is None:
                    continue
                a = max(float(start[s_i, l_idx]), 0.0)
                b = max(float(start[r_i, r_idx]), 0.0)
                score = (a / (1.0 + a)) * (b / (1.0 + b))
                if score > 0.0:
                    per_pop[rec_pop].append({
                        "sender": snd_pop,
                        "receiver": rec_pop,
                        "ligand": lig,
                        "receptor": rec,
                        "strength": float(score),
                    })
        per_pop[rec_pop].sort(key=lambda e: (-float(e["strength"]), e["ligand"], e["receptor"]))
    return per_pop


def _parse_bundle_mapping(
    raw: Mapping[str, Any],
    source_path: Path | None = None,
) -> PredictionBundle:
    """Parse either an NPZ archive mapping or JSON dict into a PredictionBundle."""
    meta: dict[str, Any] = {}
    if "metadata" in raw:
        parsed_meta = _maybe_parse_json(raw["metadata"])
        if isinstance(parsed_meta, dict):
            meta = parsed_meta

    # 1. Resolve genes & symbols (top-level keys take priority over metadata)
    if "genes" in raw:
        genes = _decode_str_list(raw["genes"])
    elif "ids" in raw:
        genes = _decode_str_list(raw["ids"])
    elif "genes" in meta:
        genes = _decode_str_list(meta["genes"])
    elif "ids" in meta:
        genes = _decode_str_list(meta["ids"])
    else:
        raise ValueError("Input export must contain 'genes' or 'ids' (top-level or in metadata)")

    raw_symbols: list[str] | None = None
    if "symbols" in raw:
        raw_symbols = _decode_str_list(raw["symbols"])
    elif "symbols" in meta:
        raw_symbols = _decode_str_list(meta["symbols"])

    if raw_symbols is not None:
        if len(raw_symbols) != len(genes):
            raise ValueError(f"symbols length ({len(raw_symbols)}) != genes length ({len(genes)})")
        symbols = [s if s.strip() else g for s, g in zip(raw_symbols, genes)]
    else:
        symbols = list(genes)

    # 2. Resolve populations
    if "populations" in raw:
        populations = _decode_str_list(raw["populations"])
    elif "labels" in raw:
        populations = _decode_str_list(raw["labels"])
    elif "populations" in meta:
        populations = _decode_str_list(meta["populations"])
    elif "labels" in meta:
        populations = _decode_str_list(meta["labels"])
    else:
        raise ValueError("Input export must contain 'populations' or 'labels' (top-level or in metadata)")

    # 3. Resolve start & predicted matrices
    start: np.ndarray | None = None
    predicted: np.ndarray | None = None
    steps: int | None = int(meta["steps"]) if "steps" in meta and meta["steps"] is not None else None
    raw_engine = raw["engine"] if "engine" in raw else meta.get("model", meta.get("engine", ""))
    engine = _decode_str(raw_engine) if raw_engine is not None else ""

    if "exchange" in raw:
        exch = np.asarray(raw["exchange"], dtype=np.float64)
        if exch.ndim == 3:
            start = exch[0]
            predicted = exch[-1]
            if steps is None:
                steps = int(exch.shape[0] - 1)
            if not engine:
                engine = "cellgemma"
        elif exch.ndim == 2:
            predicted = exch
        else:
            raise ValueError(f"Unsupported 'exchange' array shape: {exch.shape}")

    if start is None:
        for key in ("start", "initial", "baseline", "cpm_log"):
            if key in raw:
                start = np.asarray(raw[key], dtype=np.float64)
                break
        if start is None and "off" in raw:
            off_arr = np.asarray(raw["off"], dtype=np.float64)
            start = off_arr[0] if off_arr.ndim == 3 else off_arr

    if predicted is None:
        for key in ("predicted", "candidate", "final", "outcome_pred"):
            if key in raw:
                arr = np.asarray(raw[key], dtype=np.float64)
                if arr.ndim == 3:
                    if start is None:
                        start = arr[0]
                    predicted = arr[-1]
                    if steps is None:
                        steps = int(arr.shape[0] - 1)
                else:
                    predicted = arr
                break

    if start is None or predicted is None:
        raise ValueError(
            "Input export must contain either a 3D 'exchange' trajectory or "
            "both start ('start'/'initial') and predicted ('predicted'/'exchange'/'candidate') arrays"
        )

    if not engine:
        engine = "pairwise_cytosig" if ("candidate" in raw or "predicted" in raw) else "simulator"

    # 4. Provenance, assay mode, and truncation status
    raw_assay = raw["assay"] if "assay" in raw else meta.get("assay", "direct")
    assay = _decode_str(raw_assay)
    raw_trunc = raw["truncated"] if "truncated" in raw else meta.get("truncated", 0)
    if isinstance(raw_trunc, np.ndarray):
        raw_trunc = int(raw_trunc.item())
    truncated = int(raw_trunc or 0)

    raw_warn = (
        raw["truncation_warning"]
        if "truncation_warning" in raw
        else meta.get("truncation_warning", "")
    )
    trunc_warn = _decode_str(raw_warn) if raw_warn is not None else ""
    if truncated > 0 and not trunc_warn:
        trunc_warn = (
            f"WARNING: {truncated} generation(s) hit the token limit and were truncated; "
            "predicted ranks and deltas may be distorted."
        )

    unique_calls: int | None = None
    if "unique_calls" in meta and meta["unique_calls"] is not None:
        unique_calls = int(meta["unique_calls"])
    elif isinstance(meta.get("generations"), Mapping):
        unique_calls = len(meta["generations"])

    # 5. Active signaling channels
    channel_source = "none"
    active_channels: dict[str, list[dict[str, Any]]] = {p: [] for p in populations}
    explicit_ch = raw.get("active_channels", meta.get("active_channels"))
    if explicit_ch is not None:
        parsed_ch = _maybe_parse_json(explicit_ch) if isinstance(explicit_ch, (str, bytes, np.ndarray)) else explicit_ch
        active_channels = _extract_channels_from_explicit(parsed_ch, populations)
        channel_source = "active_channels"
    elif isinstance(meta.get("events"), Sequence) and len(meta["events"]) > 0:
        active_channels = _extract_channels_from_events(meta["events"], meta.get("channels"), populations)
        channel_source = "rollout_events"
    else:
        meta_ch = meta.get("channels")
        pairs = [(str(c[0]), str(c[1])) for c in meta_ch] if meta_ch else None
        active_channels = _compute_baseline_lr_channels(start, symbols, genes, populations, pairs)
        channel_source = "baseline_lr_proxy"

    sha = file_sha256(source_path) if source_path is not None and source_path.is_file() else None
    return PredictionBundle(
        populations=tuple(populations),
        genes=tuple(genes),
        symbols=tuple(symbols),
        start=start,
        predicted=predicted,
        source_path=str(source_path) if source_path is not None else None,
        sha256=sha,
        engine=engine,
        assay=assay,
        steps=steps,
        truncated=truncated,
        truncation_warning=trunc_warn,
        unique_calls=unique_calls,
        active_channels=active_channels,
        channel_source=channel_source,
        metadata=meta,
    )


def load_prediction(path: str | Path) -> PredictionBundle:
    """Load a frozen CellGemma or PairwiseCytoSig prediction (.npz or .json)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prediction file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as archive:
            raw = {k: archive[k] for k in archive.files}
        return _parse_bundle_mapping(raw, source_path=p)
    if suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("JSON prediction file must contain a top-level object")
        return _parse_bundle_mapping(raw, source_path=p)
    raise ValueError(f"Unsupported prediction format '{suffix}' (expected .npz or .json)")


def _resolve_population_index(bundle: PredictionBundle, pop_name: str) -> int | None:
    if pop_name in bundle.populations:
        return bundle.populations.index(pop_name)
    lower = pop_name.lower()
    for idx, p in enumerate(bundle.populations):
        if p.lower() == lower:
            return idx
    return None


def _align_gene_deltas(
    primary: PredictionBundle,
    other: PredictionBundle,
    pop_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Align `other` deltas onto `primary`'s gene ordering for `primary.populations[pop_idx]`.

    Returns `(other_deltas[n_genes], matched_mask[n_genes])`.
    """
    pop_name = primary.populations[pop_idx]
    other_pop_idx = _resolve_population_index(other, pop_name)
    n_genes = len(primary.genes)
    aligned = np.full(n_genes, np.nan, dtype=np.float64)
    matched = np.zeros(n_genes, dtype=bool)
    if other_pop_idx is None:
        return aligned, matched

    other_idx_map = other.symbol_index()
    other_delta = other.delta[other_pop_idx]
    for g_idx, (sym, gid) in enumerate(zip(primary.symbols, primary.genes)):
        o_idx = other_idx_map.get(sym.strip().upper())
        if o_idx is None:
            o_idx = other_idx_map.get(gid.strip().upper())
        if o_idx is not None:
            aligned[g_idx] = float(other_delta[o_idx])
            matched[g_idx] = True
    return aligned, matched


def compute_dual_engine_consensus(
    primary: PredictionBundle,
    secondary: PredictionBundle,
) -> dict[str, Any]:
    """Compute per-population directional agreement sign(delta_A) == sign(delta_B)."""
    per_pop: dict[str, dict[str, Any]] = {}
    for p_idx, pop in enumerate(primary.populations):
        d_a = primary.delta[p_idx]
        d_b, matched = _align_gene_deltas(primary, secondary, p_idx)
        overlap = int(matched.sum())
        if overlap == 0:
            per_pop[pop] = {
                "overlap_genes": 0,
                "sign_agreement_all": None,
                "sign_agreement_active": None,
                "active_overlap_genes": 0,
                "delta_spearman": None,
            }
            continue
        va = d_a[matched]
        vb = d_b[matched]
        agree_all = float(np.mean(np.sign(va) == np.sign(vb)))
        active_mask = (va != 0.0) & (vb != 0.0)
        active_n = int(active_mask.sum())
        agree_active = (
            float(np.mean(np.sign(va[active_mask]) == np.sign(vb[active_mask])))
            if active_n > 0
            else None
        )
        per_pop[pop] = {
            "overlap_genes": overlap,
            "sign_agreement_all": agree_all,
            "sign_agreement_active": agree_active,
            "active_overlap_genes": active_n,
            "delta_spearman": spearman_corr(va, vb),
        }
    return {
        "primary_engine": primary.engine,
        "secondary_engine": secondary.engine,
        "secondary_path": secondary.source_path,
        "secondary_sha256": secondary.sha256,
        "per_population": per_pop,
    }


def _classify_contact_effect(delta_direct: float, delta_transwell: float) -> str:
    diff = delta_direct - delta_transwell
    if diff == 0.0:
        return "No difference"
    if delta_direct > 0.0 and delta_transwell < 0.0:
        return "Contact reverses (- -> +)"
    if delta_direct < 0.0 and delta_transwell > 0.0:
        return "Contact reverses (+ -> -)"
    if delta_direct >= 0.0 and delta_transwell >= 0.0:
        return "Contact amplifies (+)" if delta_direct > delta_transwell else "Contact suppresses (+)"
    if delta_direct <= 0.0 and delta_transwell <= 0.0:
        return "Contact amplifies (-)" if delta_direct < delta_transwell else "Contact suppresses (-)"
    return "Contact amplifies" if abs(delta_direct) > abs(delta_transwell) else "Contact suppresses"


def compute_direct_vs_transwell_contrast(
    direct: PredictionBundle,
    transwell: PredictionBundle,
    top_n: int = 10,
) -> dict[str, Any]:
    """Compute Direct-minus-Transwell contact-dependent deltas and flag top responders."""
    per_pop: dict[str, list[dict[str, Any]]] = {}
    for p_idx, pop in enumerate(direct.populations):
        d_dir = direct.delta[p_idx]
        d_tw, matched = _align_gene_deltas(direct, transwell, p_idx)
        rows: list[dict[str, Any]] = []
        for g_idx in np.flatnonzero(matched):
            dd = float(d_dir[g_idx])
            dt = float(d_tw[g_idx])
            cd = dd - dt
            sym = direct.symbols[g_idx]
            rows.append({
                "symbol": sym,
                "gene_id": direct.genes[g_idx],
                "pathway": annotate_pathway(sym),
                "delta_direct": dd,
                "delta_transwell": dt,
                "contact_delta": cd,
                "abs_contact_delta": abs(cd),
                "contact_effect": _classify_contact_effect(dd, dt),
            })
        rows.sort(key=lambda r: (-r["abs_contact_delta"], r["symbol"]))
        nonzero = [r for r in rows if r["abs_contact_delta"] > 0.0]
        per_pop[pop] = (nonzero if nonzero else rows)[:top_n]

    return {
        "direct_assay": direct.assay,
        "transwell_assay": transwell.assay,
        "transwell_path": transwell.source_path,
        "transwell_sha256": transwell.sha256,
        "top_n": int(top_n),
        "per_population": per_pop,
    }


def extract_top_responders(
    bundle: PredictionBundle,
    secondary: PredictionBundle | None = None,
    top_n: int = 15,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Extract Top-N upregulated and Top-N downregulated genes per population."""
    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for p_idx, pop in enumerate(bundle.populations):
        start_vec = bundle.start[p_idx]
        pred_vec = bundle.predicted[p_idx]
        delta_vec = bundle.delta[p_idx]
        if secondary is not None:
            sec_delta, sec_matched = _align_gene_deltas(bundle, secondary, p_idx)
        else:
            sec_delta, sec_matched = None, None

        def build_row(g_idx: int) -> dict[str, Any]:
            sym = bundle.symbols[g_idx]
            d_a = float(delta_vec[g_idx])
            row: dict[str, Any] = {
                "symbol": sym,
                "gene_id": bundle.genes[g_idx],
                "baseline": float(start_vec[g_idx]),
                "predicted": float(pred_vec[g_idx]),
                "delta": d_a,
                "pathway": annotate_pathway(sym),
            }
            if sec_delta is not None and sec_matched is not None:
                if bool(sec_matched[g_idx]):
                    d_b = float(sec_delta[g_idx])
                    row["secondary_delta"] = d_b
                    row["consensus"] = bool(np.sign(d_a) == np.sign(d_b))
                else:
                    row["secondary_delta"] = None
                    row["consensus"] = None
            return row

        up_candidates = [int(i) for i in np.flatnonzero(delta_vec > 0.0)]
        up_candidates.sort(key=lambda i: (-float(delta_vec[i]), bundle.symbols[i]))

        dn_candidates = [int(i) for i in np.flatnonzero(delta_vec < 0.0)]
        dn_candidates.sort(key=lambda i: (float(delta_vec[i]), bundle.symbols[i]))

        result[pop] = {
            "up": [build_row(i) for i in up_candidates[:top_n]],
            "down": [build_row(i) for i in dn_candidates[:top_n]],
        }
    return result


def _select_qpcr_for_population(
    bundle: PredictionBundle,
    pop_idx: int,
    secondary: PredictionBundle | None = None,
    *,
    max_up: int = 5,
    max_down: int = 5,
    n_neg_controls: int = 2,
    max_housekeeping: int | None = None,
    min_expr: float = 1.0,
    neg_ctrl_min_start: float = 2.0,
    neg_ctrl_max_abs_delta: float = 0.01,
    hk_max_abs_delta: float = 0.05,
    responder_min_abs_delta: float = 1e-6,
) -> dict[str, Any]:
    """Select qPCR panel targets, negative controls, and safe housekeeping refs for one population."""
    pop = bundle.populations[pop_idx]
    start_vec = bundle.start[pop_idx]
    pred_vec = bundle.predicted[pop_idx]
    delta_vec = bundle.delta[pop_idx]
    hk_set = {g.upper() for g in HOUSEKEEPING_CANDIDATES}

    if secondary is not None:
        sec_delta, sec_matched = _align_gene_deltas(bundle, secondary, pop_idx)
    else:
        sec_delta, sec_matched = None, None

    def consensus_info(g_idx: int) -> tuple[bool | None, float | None]:
        if sec_delta is None or sec_matched is None or not bool(sec_matched[g_idx]):
            return None, None
        d_b = float(sec_delta[g_idx])
        return bool(np.sign(delta_vec[g_idx]) == np.sign(d_b)), d_b

    def make_entry(g_idx: int, role: str, rationale: str) -> dict[str, Any]:
        sym = bundle.symbols[g_idx]
        cons, d_b = consensus_info(g_idx)
        return {
            "population": pop,
            "role": role,
            "symbol": sym,
            "gene_id": bundle.genes[g_idx],
            "baseline": float(start_vec[g_idx]),
            "predicted": float(pred_vec[g_idx]),
            "delta": float(delta_vec[g_idx]),
            "pathway": annotate_pathway(sym),
            "consensus": cons,
            "secondary_delta": d_b,
            "rationale": rationale,
        }

    # 1. Detect housekeeping candidates & exclude any predicted to shift strongly (e.g. B2M under IFNG)
    hk_pairs: list[tuple[int, dict[str, Any]]] = []
    hk_excluded: list[dict[str, Any]] = []
    sym_to_idx = bundle.symbol_index()
    for hk_sym in HOUSEKEEPING_CANDIDATES:
        g_idx = sym_to_idx.get(hk_sym)
        if g_idx is None:
            continue
        d_val = float(delta_vec[g_idx])
        s_val = float(start_vec[g_idx])
        p_val = float(pred_vec[g_idx])
        cons, d_b = consensus_info(g_idx)
        if abs(d_val) > hk_max_abs_delta:
            hk_excluded.append({
                "symbol": bundle.symbols[g_idx],
                "delta": d_val,
                "reason": (
                    f"Excluded from housekeeping: predicted shift |delta|={abs(d_val):.4f} "
                    f"> {hk_max_abs_delta:.4f}"
                ),
            })
            continue
        if d_b is not None and abs(d_b) > hk_max_abs_delta:
            hk_excluded.append({
                "symbol": bundle.symbols[g_idx],
                "delta": d_val,
                "secondary_delta": d_b,
                "reason": (
                    f"Excluded from housekeeping: secondary engine shift |delta|={abs(d_b):.4f} "
                    f"> {hk_max_abs_delta:.4f}"
                ),
            })
            continue
        if max(s_val, p_val) < min_expr:
            hk_excluded.append({
                "symbol": bundle.symbols[g_idx],
                "delta": d_val,
                "reason": f"Excluded from housekeeping: expression {max(s_val, p_val):.3f} < {min_expr:.2f}",
            })
            continue
        hk_pairs.append((
            g_idx,
            make_entry(
                g_idx,
                "housekeeping",
                f"Stable housekeeping reference (|delta|={abs(d_val):.4f} <= {hk_max_abs_delta:.2f})",
            ),
        ))
    hk_pairs.sort(key=lambda pair: (abs(pair[1]["delta"]), -pair[1]["baseline"], pair[1]["symbol"]))
    if max_housekeeping is not None:
        hk_pairs = hk_pairs[:max_housekeeping]
    hk_selected = [entry for _, entry in hk_pairs]
    used_indices: set[int] = {g_idx for g_idx, _ in hk_pairs}

    # 2. High-confidence upregulated & downregulated responders meeting expression floor
    # Note: strongly shifted genes from HOUSEKEEPING_CANDIDATES (like B2M under IFNG) were
    # excluded from housekeeping above and ARE allowed as responders.
    up_pool: list[int] = []
    dn_pool: list[int] = []
    for g_idx in range(len(bundle.genes)):
        if g_idx in used_indices:
            continue
        if max(float(start_vec[g_idx]), float(pred_vec[g_idx])) < min_expr:
            continue
        d_val = float(delta_vec[g_idx])
        if d_val >= responder_min_abs_delta:
            up_pool.append(g_idx)
        elif d_val <= -responder_min_abs_delta:
            dn_pool.append(g_idx)

    def up_sort_key(g_idx: int) -> tuple[int, float, str]:
        cons, _ = consensus_info(g_idx)
        pri = 0 if cons is True else 1
        return (pri, -float(delta_vec[g_idx]), bundle.symbols[g_idx])

    def dn_sort_key(g_idx: int) -> tuple[int, float, str]:
        cons, _ = consensus_info(g_idx)
        pri = 0 if cons is True else 1
        return (pri, float(delta_vec[g_idx]), bundle.symbols[g_idx])

    up_pool.sort(key=up_sort_key)
    dn_pool.sort(key=dn_sort_key)

    up_selected: list[dict[str, Any]] = []
    for g_idx in up_pool[:max_up]:
        used_indices.add(g_idx)
        cons, _ = consensus_info(g_idx)
        tag = "dual-engine consensus responder" if cons is True else "top upregulated responder"
        up_selected.append(
            make_entry(g_idx, "upregulated", f"{tag} (expr >= {min_expr:.1f})")
        )

    dn_selected: list[dict[str, Any]] = []
    for g_idx in dn_pool[:max_down]:
        used_indices.add(g_idx)
        cons, _ = consensus_info(g_idx)
        tag = "dual-engine consensus responder" if cons is True else "top downregulated responder"
        dn_selected.append(
            make_entry(g_idx, "downregulated", f"{tag} (expr >= {min_expr:.1f})")
        )

    # 3. Negative-control unchanging genes: well-expressed (start >= 2.0), |delta| <= 0.01,
    #    excluding housekeeping genes and already selected responders.
    #    Prefer canonical gene symbols by skipping unmapped Ensembl IDs (ENSG*)
    #    and mitochondrial genes (MT-*), falling back to them only if fewer than
    #    n_neg_controls canonical candidates exist.
    canonical_neg_pool: list[int] = []
    fallback_neg_pool: list[int] = []
    for g_idx in range(len(bundle.genes)):
        if g_idx in used_indices:
            continue
        sym_upper = bundle.symbols[g_idx].strip().upper()
        if sym_upper in hk_set:
            continue
        if float(start_vec[g_idx]) < neg_ctrl_min_start:
            continue
        if abs(float(delta_vec[g_idx])) > neg_ctrl_max_abs_delta:
            continue
        if sym_upper.startswith("ENSG") or sym_upper.startswith("MT-"):
            fallback_neg_pool.append(g_idx)
        else:
            canonical_neg_pool.append(g_idx)

    def neg_sort_key(g_idx: int) -> tuple[int, float, float, str]:
        _, d_b = consensus_info(g_idx)
        sec_stable = 0 if (d_b is None or abs(d_b) <= neg_ctrl_max_abs_delta) else 1
        return (sec_stable, abs(float(delta_vec[g_idx])), -float(start_vec[g_idx]), bundle.symbols[g_idx])

    canonical_neg_pool.sort(key=neg_sort_key)
    if len(canonical_neg_pool) >= n_neg_controls:
        neg_chosen = canonical_neg_pool[:n_neg_controls]
    else:
        fallback_neg_pool.sort(key=neg_sort_key)
        neg_chosen = (canonical_neg_pool + fallback_neg_pool)[:n_neg_controls]

    neg_selected = [
        make_entry(
            g_idx,
            "negative_control",
            f"Well-expressed unchanging control (start={start_vec[g_idx]:.2f}, |delta|={abs(delta_vec[g_idx]):.4f})",
        )
        for g_idx in neg_chosen
    ]

    rows = up_selected + dn_selected + neg_selected + hk_selected
    return {
        "population": pop,
        "upregulated": up_selected,
        "downregulated": dn_selected,
        "negative_controls": neg_selected,
        "housekeeping": hk_selected,
        "excluded_housekeeping": hk_excluded,
        "rows": rows,
    }


def select_qpcr_panel(
    bundle: PredictionBundle,
    population: str | int | None = None,
    secondary: PredictionBundle | None = None,
    *,
    max_up: int = 5,
    max_down: int = 5,
    n_neg_controls: int = 2,
    max_housekeeping: int | None = None,
    min_expr: float = 1.0,
    neg_ctrl_min_start: float = 2.0,
    neg_ctrl_max_abs_delta: float = 0.01,
    hk_max_abs_delta: float = 0.05,
    responder_min_abs_delta: float = 1e-6,
) -> dict[str, Any]:
    """Select a 12-gene (+ housekeeping) qPCR validation panel.

    If ``population`` is given (name or index), returns the panel dict for that
    population. Otherwise returns a dict with ``per_population`` and flattened ``rows``.
    """
    kwargs = dict(
        secondary=secondary,
        max_up=max_up,
        max_down=max_down,
        n_neg_controls=n_neg_controls,
        max_housekeeping=max_housekeeping,
        min_expr=min_expr,
        neg_ctrl_min_start=neg_ctrl_min_start,
        neg_ctrl_max_abs_delta=neg_ctrl_max_abs_delta,
        hk_max_abs_delta=hk_max_abs_delta,
        responder_min_abs_delta=responder_min_abs_delta,
    )
    if population is not None:
        if isinstance(population, int):
            pop_idx = population
            if pop_idx < 0 or pop_idx >= len(bundle.populations):
                raise ValueError(f"Population index out of range: {pop_idx}")
        else:
            resolved = _resolve_population_index(bundle, population)
            if resolved is None:
                raise ValueError(f"Unknown population: {population!r}")
            pop_idx = resolved
        return _select_qpcr_for_population(bundle, pop_idx, **kwargs)

    per_pop: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for p_idx, pop in enumerate(bundle.populations):
        panel = _select_qpcr_for_population(bundle, p_idx, **kwargs)
        per_pop[pop] = panel
        all_rows.extend(panel["rows"])
    return {
        "per_population": per_pop,
        "rows": all_rows,
        "parameters": {
            "max_up": max_up,
            "max_down": max_down,
            "n_neg_controls": n_neg_controls,
            "min_expr": min_expr,
            "neg_ctrl_min_start": neg_ctrl_min_start,
            "neg_ctrl_max_abs_delta": neg_ctrl_max_abs_delta,
            "hk_max_abs_delta": hk_max_abs_delta,
        },
    }


def compute_spatial_sensitivity_preview(
    operator: Any,
    initial_states: np.ndarray,
    populations: Sequence[str],
    *,
    rings: int = 4,
    radius: float = 1.5,
    steps: int = 2,
    dt: float = 0.5,
    top_genes: int = 3,
) -> dict[str, Any]:
    """Run 2D mixed vs. clustered vs. separated spatial sensitivity preview.

    Uses ``simulator.spatial_rollout.make_ring_layout`` and ``simulate_tissue``
    with a ``PairwiseCytoSigOperator`` instance.
    """
    from simulator.spatial_rollout import make_ring_layout, simulate_tissue

    init = np.asarray(initial_states, dtype=np.float64)
    pop_list = [str(p) for p in populations]
    if init.ndim != 2 or init.shape[0] != 2 or len(pop_list) != 2:
        raise ValueError("Spatial sensitivity preview requires exactly 2 populations with shape (2, n_genes)")

    gene_names = tuple(operator.priors.genes)
    if init.shape[1] != len(gene_names):
        raise ValueError(
            f"initial_states gene count ({init.shape[1]}) does not match operator ({len(gene_names)})"
        )

    layouts_out: dict[str, dict[str, Any]] = {}
    for layout in ("mixed", "clustered", "separated"):
        coords, labels = make_ring_layout(layout, rings=rings)
        states0 = np.where(labels[:, None] == 0, init[0], init[1])
        res = simulate_tissue(
            operator,
            states0,
            coords,
            labels,
            radius=radius,
            steps=steps,
            dt=dt,
        )
        delta_all = res.trajectory[-1] - res.trajectory[0]
        per_pop: dict[str, dict[str, Any]] = {}
        for p_idx, pop in enumerate(pop_list):
            mask = res.labels == p_idx
            sub_delta = delta_all[mask]
            abs_delta = np.abs(sub_delta)
            cell_max = abs_delta.max(axis=1)
            mean_gene_delta = sub_delta.mean(axis=0)
            order = np.argsort(-np.abs(mean_gene_delta))
            top_list = [
                {
                    "symbol": gene_names[int(g)],
                    "mean_delta": float(mean_gene_delta[int(g)]),
                    "pathway": annotate_pathway(gene_names[int(g)]),
                }
                for g in order[:top_genes]
                if abs(float(mean_gene_delta[int(g)])) > 0.0
            ]
            per_pop[pop] = {
                "n_cells": int(mask.sum()),
                "mean_abs_delta": float(abs_delta.mean()),
                "max_abs_delta": float(abs_delta.max()),
                "mean_cell_l2_delta": float(np.linalg.norm(sub_delta, axis=1).mean()),
                "responsive_cell_fraction": float(np.mean(cell_max > 1e-6)),
                "top_shifted_genes": top_list,
            }
        layouts_out[layout] = {
            "n_total_cells": int(len(labels)),
            "per_population": per_pop,
        }

    ratios: dict[str, float | None] = {}
    for pop in pop_list:
        mix_val = layouts_out["mixed"]["per_population"][pop]["mean_abs_delta"]
        sep_val = layouts_out["separated"]["per_population"][pop]["mean_abs_delta"]
        ratios[pop] = float(mix_val / sep_val) if sep_val > 0.0 else None

    return {
        "parameters": {"rings": rings, "radius": radius, "steps": steps, "dt": dt},
        "populations": pop_list,
        "layouts": layouts_out,
        "mixed_vs_separated_ratio": ratios,
    }


def build_wetlab_report(
    primary: PredictionBundle,
    *,
    secondary: PredictionBundle | None = None,
    transwell: PredictionBundle | None = None,
    spatial_preview: Mapping[str, Any] | None = None,
    top_n: int = 15,
    contrast_top_n: int = 10,
    min_expr: float = 1.0,
    neg_ctrl_min_start: float = 2.0,
    neg_ctrl_max_abs_delta: float = 0.01,
    hk_max_abs_delta: float = 0.05,
    n_neg_controls: int = 2,
) -> dict[str, Any]:
    """Assemble the complete wet-lab decision dossier as a structured dictionary."""
    provenance: dict[str, Any] = {
        "primary_path": primary.source_path,
        "primary_sha256": primary.sha256,
        "primary_engine": primary.engine,
        "populations": list(primary.populations),
        "n_genes": len(primary.genes),
        "assay": primary.assay,
        "steps": primary.steps,
        "truncated": primary.truncated,
        "truncation_warning": primary.truncation_warning,
        "unique_calls": primary.unique_calls,
    }
    if secondary is not None:
        provenance["secondary_path"] = secondary.source_path
        provenance["secondary_sha256"] = secondary.sha256
        provenance["secondary_engine"] = secondary.engine
        provenance["secondary_truncated"] = secondary.truncated
    if transwell is not None:
        provenance["transwell_path"] = transwell.source_path
        provenance["transwell_sha256"] = transwell.sha256
        provenance["transwell_assay"] = transwell.assay
        provenance["transwell_truncated"] = transwell.truncated

    report: dict[str, Any] = {
        "provenance": provenance,
        "channel_source": primary.channel_source,
        "active_channels": primary.active_channels,
        "top_responders": extract_top_responders(primary, secondary=secondary, top_n=top_n),
        "qpcr_panel": select_qpcr_panel(
            primary,
            secondary=secondary,
            n_neg_controls=n_neg_controls,
            min_expr=min_expr,
            neg_ctrl_min_start=neg_ctrl_min_start,
            neg_ctrl_max_abs_delta=neg_ctrl_max_abs_delta,
            hk_max_abs_delta=hk_max_abs_delta,
        ),
    }
    if secondary is not None:
        report["dual_engine_consensus"] = compute_dual_engine_consensus(primary, secondary)
    if transwell is not None:
        report["direct_vs_transwell"] = compute_direct_vs_transwell_contrast(
            primary, transwell, top_n=contrast_top_n
        )
    if spatial_preview is not None:
        report["spatial_preview"] = dict(spatial_preview)
    return report


def _fmt_float(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    spec = f"+.{digits}f" if signed else f".{digits}f"
    return format(val, spec)


def _fmt_consensus(val: bool | None) -> str:
    if val is None:
        return "N/A"
    return "YES" if val else "NO"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a wet-lab decision dossier dict into a biologist-readable Markdown report."""
    prov = report["provenance"]
    pops: list[str] = list(prov["populations"])
    has_consensus = "dual_engine_consensus" in report

    lines: list[str] = [
        "# Wet-Lab Co-Culture Prediction & Validation Dossier",
        "",
        "## 1. Provenance & Run Integrity",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Primary Engine | `{prov['primary_engine']}` |",
        f"| Primary File | `{prov['primary_path'] or 'in-memory'}` |",
        f"| Primary SHA-256 | `{prov['primary_sha256'] or 'N/A'}` |",
        f"| Populations | {', '.join(pops)} |",
        f"| Gene Panel Size | {prov['n_genes']:,} |",
        f"| Assay Mode | `{prov['assay']}` |",
    ]
    if prov.get("steps") is not None:
        lines.append(f"| Simulation Steps | {prov['steps']} |")
    trunc = int(prov.get("truncated", 0) or 0)
    trunc_status = f"WARNING: {trunc} truncated" if trunc > 0 else "OK (0 truncated)"
    lines.append(f"| Truncation Status | **{trunc_status}** |")
    if has_consensus:
        lines.append(f"| Secondary Engine | `{prov.get('secondary_engine', 'unknown')}` |")
        lines.append(f"| Secondary File | `{prov.get('secondary_path') or 'in-memory'}` |")
        lines.append(f"| Secondary SHA-256 | `{prov.get('secondary_sha256') or 'N/A'}` |")
    if "direct_vs_transwell" in report:
        lines.append(f"| Transwell File | `{prov.get('transwell_path') or 'in-memory'}` |")
        lines.append(f"| Transwell SHA-256 | `{prov.get('transwell_sha256') or 'N/A'}` |")

    if trunc > 0:
        warn_msg = prov.get("truncation_warning") or (
            f"{trunc} generation(s) hit the token limit and were truncated."
        )
        lines.extend([
            "",
            f"> **TRUNCATION WARNING ({trunc} truncated generation(s)):** {warn_msg}",
            "> Do NOT finalize wet-lab primer orders from a truncated run; re-run with a higher token limit.",
        ])

    # Section 2: Active Signaling Axes
    lines.extend([
        "",
        "## 2. Active Signaling Axes",
        "",
        f"*Channel source: `{report.get('channel_source', 'unknown')}`*",
        "",
    ])
    channels_map = report.get("active_channels", {})
    for pop in pops:
        axes = channels_map.get(pop, [])
        lines.append(f"### Incoming to {pop}")
        if not axes:
            lines.append("_No active incoming ligand-receptor channels detected._")
            lines.append("")
            continue
        lines.extend([
            "| Rank | Axis (Sender -> Receiver) | Ligand | Receptor | Strength |",
            "|---:|---|---|---|---:|",
        ])
        for idx, ax in enumerate(axes[:10], start=1):
            rec_label = ax.get("receptor") or "—"
            lines.append(
                f"| {idx} | {ax['sender']} -> {ax['receiver']} "
                f"| `{ax['ligand']}` | `{rec_label}` | {_fmt_float(ax['strength'], 4)} |"
            )
        lines.append("")

    # Optional Dual-Engine Consensus Summary
    if has_consensus:
        cons = report["dual_engine_consensus"]
        lines.extend([
            "## 3. Dual-Engine Consensus Summary",
            "",
            f"Comparing `{cons['primary_engine']}` vs. `{cons['secondary_engine']}`.",
            "",
            "| Population | Overlap Genes | Sign Agree (All) | Sign Agree (Active) | Active Overlap | Delta Spearman |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for pop in pops:
            m = cons["per_population"][pop]
            lines.append(
                f"| {pop} | {m['overlap_genes']} "
                f"| {_fmt_float(m['sign_agreement_all'], 4)} "
                f"| {_fmt_float(m['sign_agreement_active'], 4)} "
                f"| {m['active_overlap_genes']} "
                f"| {_fmt_float(m['delta_spearman'], 4)} |"
            )
        lines.append("")

    # Section: Top-15 Up & Down Predicted Genes per Population
    sec_num = 4 if has_consensus else 3
    lines.extend([
        f"## {sec_num}. Top Predicted Transcriptional Responders",
        "",
    ])
    for pop in pops:
        resp = report["top_responders"][pop]
        for label, key in (("Top Upregulated", "up"), ("Top Downregulated", "down")):
            rows = resp[key]
            lines.append(f"### {pop} — {label}")
            if not rows:
                lines.append("_No genes shifted in this direction._")
                lines.append("")
                continue
            if has_consensus:
                lines.extend([
                    "| Rank | Gene | Baseline | Predicted | Delta | Secondary Delta | Consensus | Pathway |",
                    "|---:|---|---:|---:|---:|---:|---|---|",
                ])
                for idx, r in enumerate(rows, start=1):
                    lines.append(
                        f"| {idx} | `{r['symbol']}` | {_fmt_float(r['baseline'], 3)} "
                        f"| {_fmt_float(r['predicted'], 3)} | {_fmt_float(r['delta'], 4, signed=True)} "
                        f"| {_fmt_float(r.get('secondary_delta'), 4, signed=True)} "
                        f"| {_fmt_consensus(r.get('consensus'))} | {r['pathway']} |"
                    )
            else:
                lines.extend([
                    "| Rank | Gene | Baseline | Predicted | Delta | Pathway |",
                    "|---:|---|---:|---:|---:|---|",
                ])
                for idx, r in enumerate(rows, start=1):
                    lines.append(
                        f"| {idx} | `{r['symbol']}` | {_fmt_float(r['baseline'], 3)} "
                        f"| {_fmt_float(r['predicted'], 3)} | {_fmt_float(r['delta'], 4, signed=True)} "
                        f"| {r['pathway']} |"
                    )
            lines.append("")

    # Optional Direct vs. Transwell Contrast Table
    if "direct_vs_transwell" in report:
        sec_num += 1
        dvt = report["direct_vs_transwell"]
        lines.extend([
            f"## {sec_num}. Direct vs. Transwell Contact-Dependence Contrast",
            "",
            "Genes ranked by `|delta_direct - delta_transwell|` to highlight physical contact-dependent signaling.",
            "",
        ])
        for pop in pops:
            rows = dvt["per_population"].get(pop, [])
            lines.append(f"### {pop} — Top Contact-Dependent Genes")
            if not rows:
                lines.append("_No overlapping genes available for Direct vs. Transwell contrast._")
                lines.append("")
                continue
            lines.extend([
                "| Rank | Gene | Pathway | Delta (Direct) | Delta (Transwell) | Contact Delta | Contact Effect |",
                "|---:|---|---|---:|---:|---:|---|",
            ])
            for idx, r in enumerate(rows, start=1):
                lines.append(
                    f"| {idx} | `{r['symbol']}` | {r['pathway']} "
                    f"| {_fmt_float(r['delta_direct'], 4, signed=True)} "
                    f"| {_fmt_float(r['delta_transwell'], 4, signed=True)} "
                    f"| {_fmt_float(r['contact_delta'], 4, signed=True)} "
                    f"| {r['contact_effect']} |"
                )
            lines.append("")

    # Suggested 12-Gene qPCR Validation Panel
    sec_num += 1
    qpcr = report["qpcr_panel"]
    lines.extend([
        f"## {sec_num}. Suggested qPCR Validation Panel",
        "",
    ])
    for pop in pops:
        panel = qpcr["per_population"][pop]
        lines.append(f"### {pop} — qPCR Panel ({len(panel['rows'])} assays)")
        if not panel["rows"]:
            lines.append("_No genes met qPCR selection criteria._")
        else:
            if has_consensus:
                lines.extend([
                    "| Role | Gene | Baseline | Predicted | Delta | Consensus | Pathway | Rationale |",
                    "|---|---|---:|---:|---:|---|---|---|",
                ])
                for r in panel["rows"]:
                    lines.append(
                        f"| {r['role']} | `{r['symbol']}` | {_fmt_float(r['baseline'], 3)} "
                        f"| {_fmt_float(r['predicted'], 3)} | {_fmt_float(r['delta'], 4, signed=True)} "
                        f"| {_fmt_consensus(r.get('consensus'))} | {r['pathway']} | {r['rationale']} |"
                    )
            else:
                lines.extend([
                    "| Role | Gene | Baseline | Predicted | Delta | Pathway | Rationale |",
                    "|---|---|---:|---:|---:|---|---|",
                ])
                for r in panel["rows"]:
                    lines.append(
                        f"| {r['role']} | `{r['symbol']}` | {_fmt_float(r['baseline'], 3)} "
                        f"| {_fmt_float(r['predicted'], 3)} | {_fmt_float(r['delta'], 4, signed=True)} "
                        f"| {r['pathway']} | {r['rationale']} |"
                    )
        if panel["excluded_housekeeping"]:
            lines.append("")
            lines.append("**Excluded Housekeeping Candidates:**")
            for ex in panel["excluded_housekeeping"]:
                lines.append(f"- `{ex['symbol']}`: {ex['reason']}")
        lines.append("")

    # Optional 2D Spatial Sensitivity Preview
    if "spatial_preview" in report:
        sec_num += 1
        sp = report["spatial_preview"]
        lines.extend([
            f"## {sec_num}. 2D Spatial Sensitivity Preview (Mixed vs. Clustered vs. Separated)",
            "",
            "| Layout | Population | Cells | Mean \\|Delta\\| | Max \\|Delta\\| | Responsive Cells | Top Shifted Gene |",
            "|---|---|---:|---:|---:|---:|---|",
        ])
        for layout in ("mixed", "clustered", "separated"):
            l_info = sp.get("layouts", {}).get(layout)
            if not l_info:
                continue
            for pop, m in l_info.get("per_population", {}).items():
                top_list = m.get("top_shifted_genes", [])
                top_str = (
                    f"`{top_list[0]['symbol']}` ({_fmt_float(top_list[0]['mean_delta'], 3, signed=True)})"
                    if top_list
                    else "—"
                )
                resp_pct = f"{100.0 * float(m.get('responsive_cell_fraction', 0.0)):.1f}%"
                lines.append(
                    f"| {layout} | {pop} | {m.get('n_cells', 0)} "
                    f"| {_fmt_float(m.get('mean_abs_delta'), 5)} "
                    f"| {_fmt_float(m.get('max_abs_delta'), 4)} "
                    f"| {resp_pct} | {top_str} |"
                )
        ratios = sp.get("mixed_vs_separated_ratio", {})
        if ratios:
            ratio_parts = [
                f"{pop}: {_fmt_float(val, 2)}x" if val is not None else f"{pop}: N/A"
                for pop, val in ratios.items()
            ]
            lines.extend(["", f"**Mixed / Separated Response Ratio:** {', '.join(ratio_parts)}", ""])

    return "\n".join(lines).rstrip() + "\n"


QPCR_CSV_FIELDS: tuple[str, ...] = (
    "population",
    "role",
    "symbol",
    "gene_id",
    "baseline_log1p_cpm",
    "predicted_log1p_cpm",
    "delta",
    "pathway",
    "consensus",
    "secondary_delta",
    "rationale",
)


def write_qpcr_csv(report: Mapping[str, Any], out_path: str | Path) -> Path:
    """Write the selected qPCR validation panel to a ready-to-share CSV file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = report["qpcr_panel"]["rows"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QPCR_CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "population": r["population"],
                "role": r["role"],
                "symbol": r["symbol"],
                "gene_id": r["gene_id"],
                "baseline_log1p_cpm": f"{r['baseline']:.6f}",
                "predicted_log1p_cpm": f"{r['predicted']:.6f}",
                "delta": f"{r['delta']:.6f}",
                "pathway": r["pathway"],
                "consensus": _fmt_consensus(r.get("consensus")),
                "secondary_delta": "" if r.get("secondary_delta") is None else f"{r['secondary_delta']:.6f}",
                "rationale": r["rationale"],
            })
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, help="Primary frozen prediction export (.npz or .json)")
    parser.add_argument(
        "--secondary-npz",
        type=Path,
        default=None,
        help="Optional second engine prediction (.npz or .json) for Dual-Engine Consensus Mode",
    )
    parser.add_argument(
        "--transwell-npz",
        type=Path,
        default=None,
        help="Optional Transwell assay prediction (.npz or .json) for Direct vs. Transwell Contrast Mode",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path")
    parser.add_argument("--qpcr-csv", type=Path, default=None, help="Output CSV qPCR validation panel path")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON summary path")
    parser.add_argument("--spatial-json", type=Path, default=None, help="Optional precomputed 2D spatial preview JSON")
    parser.add_argument("--top-n", type=int, default=15, help="Top N up/down genes per population (default: 15)")
    parser.add_argument(
        "--contrast-top-n",
        type=int,
        default=10,
        help="Top N contact-dependent genes for Direct vs. Transwell contrast (default: 10)",
    )
    parser.add_argument(
        "--min-expr",
        type=float,
        default=1.0,
        help="Minimum max(start, pred) expression floor for qPCR responders (default: 1.0)",
    )
    parser.add_argument(
        "--neg-ctrl-min-start",
        type=float,
        default=2.0,
        help="Minimum baseline expression for qPCR negative controls (default: 2.0)",
    )
    parser.add_argument(
        "--neg-ctrl-max-delta",
        type=float,
        default=0.01,
        help="Maximum |delta| for qPCR negative controls (default: 0.01)",
    )
    parser.add_argument(
        "--hk-max-delta",
        type=float,
        default=0.05,
        help="Maximum |delta| allowed for housekeeping reference genes (default: 0.05)",
    )
    parser.add_argument(
        "--n-neg-controls",
        type=int,
        default=2,
        help="Number of negative-control unchanging genes per population (default: 2)",
    )
    args = parser.parse_args(argv)

    primary = load_prediction(args.primary)
    secondary = load_prediction(args.secondary_npz) if args.secondary_npz is not None else None
    transwell = load_prediction(args.transwell_npz) if args.transwell_npz is not None else None
    spatial_preview = (
        json.loads(args.spatial_json.read_text(encoding="utf-8"))
        if args.spatial_json is not None
        else None
    )

    report = build_wetlab_report(
        primary,
        secondary=secondary,
        transwell=transwell,
        spatial_preview=spatial_preview,
        top_n=args.top_n,
        contrast_top_n=args.contrast_top_n,
        min_expr=args.min_expr,
        neg_ctrl_min_start=args.neg_ctrl_min_start,
        neg_ctrl_max_abs_delta=args.neg_ctrl_max_delta,
        hk_max_abs_delta=args.hk_max_delta,
        n_neg_controls=args.n_neg_controls,
    )
    md = render_markdown_report(report)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    else:
        print(md, end="")

    if args.qpcr_csv is not None:
        write_qpcr_csv(report, args.qpcr_csv)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
