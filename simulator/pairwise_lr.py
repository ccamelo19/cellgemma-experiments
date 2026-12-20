"""Zero-shot pairwise Ligand-Receptor -> Signaling -> GRN cell interaction operator.

Implements a symmetric directed pairwise message-passing operator m_{j->i} = phi(x_i, x_j)
that handles 2-population co-culture replay and scales directly to N-cell tissue graphs
via permutation-invariant neighbor aggregation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import sparse


def _edge_sign(row: Mapping[str, str], strict: bool = False) -> float:
    """Determine signed regulatory weight (+1 stimulation, -1 inhibition, 0 if unsigned and strict)."""
    stim = row.get("consensus_stimulation", row.get("is_stimulation", "")).lower() == "true"
    inhib = row.get("consensus_inhibition", row.get("is_inhibition", "")).lower() == "true"
    if stim and not inhib:
        return 1.0
    if inhib and not stim:
        return -1.0
    return 0.0 if strict else 1.0


def _load_omnipath_edges(
    path: Path, gene_to_idx: Mapping[str, int], strict_signs: bool = False
) -> list[tuple[int, int, float]]:
    """Load directed (source_idx, target_idx, sign) edges filtered to the measured gene panel."""
    edges: dict[tuple[int, int], float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if not row or None in row:
                continue
            src_sym = row.get("source_genesymbol", "").strip()
            tgt_sym = row.get("target_genesymbol", "").strip()
            if not src_sym or not tgt_sym:
                continue
            src = gene_to_idx.get(src_sym)
            tgt = gene_to_idx.get(tgt_sym)
            if src is None or tgt is None or src == tgt:
                continue
            sign = _edge_sign(row, strict=strict_signs)
            if sign == 0.0:
                continue
            key = (src, tgt)
            # If conflicting annotations exist, sum them (cancels out ambiguous edges)
            edges[key] = edges.get(key, 0.0) + sign
    return [(s, t, float(np.sign(w))) for (s, t), w in edges.items() if w != 0.0]


def _row_normalized_csr(
    edges: Sequence[tuple[int, int, float]], n_genes: int
) -> sparse.csr_matrix:
    """Build a row-normalized (target-normalized) sparse adjacency matrix M[target, source]."""
    if not edges:
        return sparse.csr_matrix((n_genes, n_genes), dtype=np.float64)
    rows = np.fromiter((t for _, t, _ in edges), dtype=np.int32, count=len(edges))
    cols = np.fromiter((s for s, _, _ in edges), dtype=np.int32, count=len(edges))
    vals = np.fromiter((w for _, _, w in edges), dtype=np.float64, count=len(edges))
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_genes, n_genes), dtype=np.float64)
    row_abs_sum = np.asarray(np.abs(mat).sum(axis=1)).ravel()
    inv = np.zeros_like(row_abs_sum)
    nonzero = row_abs_sum > 0
    inv[nonzero] = 1.0 / row_abs_sum[nonzero]
    return sparse.diags(inv) @ mat


@dataclass
class PriorGraphs:
    """Sparse biological prior matrices aligned to a gene panel."""

    genes: tuple[str, ...]
    lr_ligands: np.ndarray       # int32[E_lr]
    lr_receptors: np.ndarray     # int32[E_lr]
    lr_signs: np.ndarray         # float64[E_lr]
    lr_receptor_norm: np.ndarray # float64[G] (1 / in_degree for receptors)
    sig_matrix: sparse.csr_matrix
    grn_matrix: sparse.csr_matrix

    @classmethod
    def from_omnipath_tsvs(
        cls,
        genes: Sequence[str],
        lr_path: Path,
        sig_path: Path,
        grn_path: Path,
        strict_signs: bool = True,
    ) -> "PriorGraphs":
        gene_tuple = tuple(genes)
        gene_to_idx = {g: i for i, g in enumerate(gene_tuple)}
        n_genes = len(gene_tuple)

        # L-R binding is inherently activating unless marked inhibitory;
        # intracellular signaling and GRN use strict_signs to avoid positive drift.
        lr_edges = _load_omnipath_edges(lr_path, gene_to_idx, strict_signs=False)
        sig_edges = _load_omnipath_edges(sig_path, gene_to_idx, strict_signs=strict_signs)
        grn_edges = _load_omnipath_edges(grn_path, gene_to_idx, strict_signs=strict_signs)

        lr_lig = np.fromiter((s for s, _, _ in lr_edges), dtype=np.int32, count=len(lr_edges))
        lr_rec = np.fromiter((t for _, t, _ in lr_edges), dtype=np.int32, count=len(lr_edges))
        lr_sgn = np.fromiter((w for _, _, w in lr_edges), dtype=np.float64, count=len(lr_edges))

        rec_deg = np.zeros(n_genes, dtype=np.float64)
        np.add.at(rec_deg, lr_rec, 1.0)
        rec_norm = np.zeros(n_genes, dtype=np.float64)
        rec_norm[rec_deg > 0] = 1.0 / rec_deg[rec_deg > 0]

        return cls(
            genes=gene_tuple,
            lr_ligands=lr_lig,
            lr_receptors=lr_rec,
            lr_signs=lr_sgn,
            lr_receptor_norm=rec_norm,
            sig_matrix=_row_normalized_csr(sig_edges, n_genes),
            grn_matrix=_row_normalized_csr(grn_edges, n_genes),
        )


@dataclass
class PairwiseLRConfig:
    """Hyperparameters for the zero-shot pairwise L-R signaling operator."""

    signaling_hops: int = 2
    signaling_damping: float = 0.5
    step_scale: float = 0.05
    saturation_scale: float = 1.0
    max_expression: float = 20.0
    subtract_autocrine: bool = True
    activity_threshold: float = 0.0


class PairwiseLROperator:
    """Directed pairwise cell-to-cell signaling operator with N-cell aggregation."""

    def __init__(self, priors: PriorGraphs, config: PairwiseLRConfig | None = None) -> None:
        self.priors = priors
        self.config = config or PairwiseLRConfig()

    def receptor_signal(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute receptor activation in receiver from sender via geometric mean sqrt(L_j * R_i).

        When subtract_autocrine is True, isolates novel heterotypic engagement:
        max(0, sqrt(L_j * R_i) - sqrt(L_i * R_i)) before applying L-R edge sign.
        """
        n_genes = len(self.priors.genes)
        rec_act = np.zeros(n_genes, dtype=np.float64)
        if self.priors.lr_ligands.size == 0:
            return rec_act
        lig_sender = np.maximum(sender[self.priors.lr_ligands], 0.0)
        rec_expr = np.maximum(receiver[self.priors.lr_receptors], 0.0)
        engagement = np.sqrt(lig_sender * rec_expr)
        if self.config.subtract_autocrine:
            lig_self = np.maximum(receiver[self.priors.lr_ligands], 0.0)
            engagement = np.maximum(0.0, engagement - np.sqrt(lig_self * rec_expr))
        edge_act = self.priors.lr_signs * engagement
        np.add.at(rec_act, self.priors.lr_receptors, edge_act)
        return rec_act * self.priors.lr_receptor_norm

    def pairwise_message(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute directed transcriptional drive m_{j->i} on receiver from sender."""
        r = self.receptor_signal(receiver, sender)
        # Damped intracellular signaling propagation (Personalized PageRank style)
        h = r.copy()
        cur = r
        alpha = self.config.signaling_damping
        for _ in range(self.config.signaling_hops):
            cur = alpha * (self.priors.sig_matrix @ cur)
            h += cur
        # Project TF/signaling activity onto target genes via signed GRN
        drive = self.priors.grn_matrix @ h
        thr = self.config.activity_threshold
        if thr > 0.0:
            drive = np.where(np.abs(drive) >= thr, drive, 0.0)
        return drive

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
    ) -> np.ndarray:
        """Advance N cell/population states (N, G) by one coupled step using adjacency (N, N).

        adjacency[i, j] is the coupling weight from sender j to receiver i.
        """
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        n_cells, n_genes = states.shape
        if adjacency.shape != (n_cells, n_cells):
            raise ValueError(f"Expected adjacency shape {(n_cells, n_cells)}, got {adjacency.shape}")

        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = adjacency[i, j]
                if w == 0.0:
                    continue
                aggregated[i] += w * self.pairwise_message(states[i], states[j])

        delta = self.config.step_scale * dt * np.tanh(aggregated / self.config.saturation_scale)
        return np.clip(states + delta, 0.0, self.config.max_expression)

    def rollout(
        self,
        initial_states: np.ndarray,
        adjacency: np.ndarray,
        steps: int,
        dt: float = 1.0,
    ) -> np.ndarray:
        """Roll out N cells for `steps` iterations, returning trajectory of shape (steps + 1, N, G)."""
        traj = np.empty((steps + 1, *initial_states.shape), dtype=np.float64)
        traj[0] = np.asarray(initial_states, dtype=np.float64)
        for t in range(steps):
            traj[t + 1] = self.step(traj[t], adjacency, dt=dt)
        return traj
