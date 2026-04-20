#!/usr/bin/env python
"""
SpaNCy-Flow: Conditional Normalizing Flow with Cycle-Block Coupling
for CyCIF Batch Correction.

Replaces the GNN-based approach with a conditional normalizing flow that
directly couples markers across imaging cycles and optimizes batch mixing
in 20D output space via MMD loss.

Architecture:
    X_raw → log1p → RobustScaler → X_scaled
      → CycleDegradationModel(batch, sample, cycles) → X_affine
      → CycleBlockFlow(X_affine, batch_emb, sample_emb) → X_corrected
      → inverse_scale → expm1 → X_normalized
"""

import argparse
import json
import logging
import math
import sys
from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import RobustScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

log = logging.getLogger("spancy")
log.setLevel(logging.INFO)
if not log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
    log.addHandler(_handler)
    log.propagate = False

# ──────────────────────────────────────────────────────────────────────────────
# Default cycle assignment for PRAD-CyCIF 20-marker panel
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_CYCLE_CONFIG: Dict[int, List[str]] = {
    0: ["DAPI", "DAPI_R1"],
    1: ["EPCAM", "CD56", "CD45"],
    2: ["aSMA", "ChromA", "CK14", "Ki67"],
    3: ["GZMB", "ECAD", "PD1", "CD31"],
    4: ["CD45RA", "HLADRB1", "CD3", "p53"],
    5: ["FOXA1", "CDX2", "CD20", "NOTCH1"],
}


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessing (unchanged from original SpaNCy)
# ──────────────────────────────────────────────────────────────────────────────


def load_adata(path: str) -> ad.AnnData:
    """Load an AnnData object and validate expected fields."""
    log.info("Loading %s", path)
    adata = ad.read_h5ad(path)
    log.info("Loaded %d cells x %d markers", adata.n_obs, adata.n_vars)

    batch_col = None
    for col in ("batch", "batch_id", "Batch", "BatchID", "batch_ID"):
        if col in adata.obs.columns:
            batch_col = col
            break
    if batch_col is None:
        raise ValueError(
            "adata.obs must contain a batch column "
            "(looked for: batch, batch_id, Batch, BatchID)"
        )
    if batch_col != "batch":
        log.info("Using '%s' as batch column", batch_col)
        adata.obs["batch"] = adata.obs[batch_col]

    if all(v.isdigit() for v in adata.var_names.astype(str)):
        for col in ("marker_name", "marker", "Marker", "gene", "Gene", "protein"):
            if col in adata.var.columns:
                log.info("Setting var_names from var['%s']", col)
                adata.var_names = adata.var[col].values
                break
        else:
            log.warning(
                "var_names are numeric and no marker_name column found in .var; "
                "cycle assignment may not work correctly"
            )

    has_spatial = "spatial" in adata.obsm
    has_xy = {"x", "y"}.issubset(adata.obs.columns)
    if not has_spatial and not has_xy:
        raise ValueError(
            "Need spatial coordinates: adata.obsm['spatial'] or adata.obs[['x','y']]"
        )
    return adata


def get_spatial_coords(adata: ad.AnnData) -> np.ndarray:
    """Extract spatial (x, y) coordinates as an (N, 2) array."""
    if "spatial" in adata.obsm:
        coords = np.asarray(adata.obsm["spatial"])[:, :2]
    else:
        coords = adata.obs[["x", "y"]].values
    return coords.astype(np.float64)


def assign_marker_cycles(
    marker_names: List[str],
    cycle_config: Dict[int, List[str]],
) -> np.ndarray:
    """Return an array mapping each marker index to its imaging cycle."""
    marker_to_cycle = {}
    for cyc, markers in cycle_config.items():
        for m in markers:
            marker_to_cycle[m] = int(cyc)

    cycles = np.zeros(len(marker_names), dtype=np.int64)
    for i, name in enumerate(marker_names):
        if name in marker_to_cycle:
            cycles[i] = marker_to_cycle[name]
        else:
            log.warning("Marker '%s' not found in cycle config; defaulting to cycle 0", name)
    return cycles


def log1p_scale(
    X: np.ndarray,
) -> Tuple[np.ndarray, RobustScaler]:
    """Apply log1p then per-marker RobustScaler (median/IQR)."""
    X_log = np.log1p(np.clip(X, 0, None))
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_log)
    return X_scaled.astype(np.float32), scaler


def build_knn_graph(
    coords: np.ndarray,
    scene_ids: np.ndarray,
    k: int = 15,
) -> np.ndarray:
    """Build k-NN spatial edges per scene. Returns (2, E) edge index array."""
    scenes = np.unique(scene_ids)
    edge_parts = []

    for sc in scenes:
        mask = scene_ids == sc
        idx = np.where(mask)[0]
        n_sc = len(idx)
        k_sc = min(k, n_sc - 1)
        if k_sc < 1:
            continue
        tree = cKDTree(coords[idx])
        _, neighbors = tree.query(coords[idx], k=k_sc + 1)
        neighbors = neighbors[:, 1:]

        src_local = np.repeat(np.arange(n_sc), k_sc)
        dst_local = neighbors.ravel()
        src_global = idx[src_local]
        dst_global = idx[dst_local]
        edge_parts.append(np.stack([src_global, dst_global], axis=0))

    if not edge_parts:
        return np.zeros((2, 0), dtype=np.int64)
    return np.concatenate(edge_parts, axis=1).astype(np.int64)


def get_scene_ids(adata: ad.AnnData) -> np.ndarray:
    """Determine per-cell scene IDs for graph construction."""
    for col in ("scene_id", "scene", "Scene", "SCENE", "sample_id", "sample", "Sample", "image_id"):
        if col in adata.obs.columns:
            log.info("Using '%s' as scene column for spatial graph", col)
            return adata.obs[col].astype("category").cat.codes.values
    log.warning("No scene column found; using 'batch' for spatial graph construction")
    return adata.obs["batch"].astype("category").cat.codes.values


# ──────────────────────────────────────────────────────────────────────────────
# Cycle-Block Partitioning
# ──────────────────────────────────────────────────────────────────────────────


def make_cycle_partitions(
    marker_cycles: np.ndarray,
    n_blocks: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create cycle-based marker partitions for coupling blocks.

    Splits markers into two complementary groups based on which imaging
    cycle they belong to.  Rotates the partition across blocks so every
    marker pair gets cross-conditioned in at least 2 blocks.

    Args:
        marker_cycles: (M,) array mapping each marker to its cycle index.
        n_blocks: Number of coupling blocks (default 4).

    Returns:
        List of (indices_A, indices_B) tuples, one per block.
    """
    unique_cycles = sorted(np.unique(marker_cycles).tolist())
    n_cycles = len(unique_cycles)

    # Predefined cycle splits that ensure good coverage
    # Each split assigns cycles to group A; remaining go to group B
    if n_cycles == 6:
        splits = [
            {0, 1, 2},  # A=cycles 0,1,2  B=cycles 3,4,5
            {0, 3, 4},  # A=cycles 0,3,4  B=cycles 1,2,5
            {1, 3, 5},  # A=cycles 1,3,5  B=cycles 0,2,4
            {0, 2, 5},  # A=cycles 0,2,5  B=cycles 1,3,4
        ]
    else:
        # Generic: rotate which half of cycles goes to A
        splits = []
        for i in range(n_blocks):
            half = n_cycles // 2
            offset = (i * (n_cycles // n_blocks)) % n_cycles
            a_cycles = set()
            for j in range(half):
                a_cycles.add(unique_cycles[(offset + j) % n_cycles])
            splits.append(a_cycles)

    partitions = []
    for a_cycles in splits[:n_blocks]:
        indices_A = np.where(np.isin(marker_cycles, list(a_cycles)))[0]
        indices_B = np.where(~np.isin(marker_cycles, list(a_cycles)))[0]
        partitions.append((indices_A, indices_B))

    return partitions


# ──────────────────────────────────────────────────────────────────────────────
# Model Components
# ──────────────────────────────────────────────────────────────────────────────


class CycleDegradationModel(nn.Module):
    """Learns per-batch, per-sample, per-cycle scale (gamma) and shift (beta).

    Each marker's correction is conditioned on:
    - batch identity (32d embedding)
    - sample identity (16d embedding)
    - marker's imaging cycle (16d embedding)
    """

    def __init__(self, n_batches: int, n_samples: int, n_cycles: int, n_markers: int):
        super().__init__()
        self.batch_embed = nn.Embedding(n_batches, 32)
        self.sample_embed = nn.Embedding(n_samples, 16)
        self.cycle_embed = nn.Embedding(n_cycles, 16)
        self.n_markers = n_markers

        self.mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        batch_ids: torch.Tensor,
        sample_ids: torch.Tensor,
        marker_cycles: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b_emb = self.batch_embed(batch_ids)      # (B, 32)
        s_emb = self.sample_embed(sample_ids)    # (B, 16)
        c_emb = self.cycle_embed(marker_cycles)  # (M, 16)

        B = b_emb.size(0)
        M = self.n_markers
        bs = torch.cat([b_emb, s_emb], dim=-1)    # (B, 48)
        bs = bs.unsqueeze(1).expand(B, M, 48)     # (B, M, 48)
        c = c_emb.unsqueeze(0).expand(B, M, 16)   # (B, M, 16)
        h = torch.cat([bs, c], dim=-1)             # (B, M, 64)

        out = self.mlp(h)                          # (B, M, 2)
        gamma = F.softplus(out[..., 0]) + 0.1     # (B, M)
        beta = out[..., 1]                         # (B, M)
        return gamma, beta

    def correct(
        self,
        X: torch.Tensor,
        batch_ids: torch.Tensor,
        sample_ids: torch.Tensor,
        marker_cycles: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = self(batch_ids, sample_ids, marker_cycles)
        return (X - beta) / gamma


class CycleCouplingBlock(nn.Module):
    """Unconditional affine coupling layer structured by imaging cycle partitions.

    Splits markers into two groups (A, B) based on cycle membership.
    Group A conditions the transformation of group B, then vice versa.
    No batch/sample conditioning — the flow learns a single universal
    multivariate alignment that works for all batches after affine correction.

    The affine coupling (x * exp(s) + t) is invertible by construction,
    which structurally preserves distribution topology (bimodality).
    """

    def __init__(self, indices_A: np.ndarray, indices_B: np.ndarray):
        super().__init__()
        self.register_buffer("indices_A", torch.from_numpy(indices_A).long())
        self.register_buffer("indices_B", torch.from_numpy(indices_B).long())
        d_A = len(indices_A)
        d_B = len(indices_B)
        self.d_A = d_A
        self.d_B = d_B

        # Forward: x_A → s, t for x_B (no external conditioning)
        self.cond_net_fwd = nn.Sequential(
            nn.Linear(d_A, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 2 * d_B),
        )
        # Near-zero init so flow starts as identity
        nn.init.zeros_(self.cond_net_fwd[-1].bias)
        nn.init.normal_(self.cond_net_fwd[-1].weight, std=0.01)

        # Reverse: x_B' → s, t for x_A
        self.cond_net_rev = nn.Sequential(
            nn.Linear(d_B, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 2 * d_A),
        )
        nn.init.zeros_(self.cond_net_rev[-1].bias)
        nn.init.normal_(self.cond_net_rev[-1].weight, std=0.01)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: (N, M) full marker expression

        Returns:
            x_out: (N, M) transformed expression
            scales: list of scale tensors for regularization
        """
        x_A = x[:, self.indices_A]  # (N, d_A)
        x_B = x[:, self.indices_B]  # (N, d_B)

        # Forward: transform x_B conditioned on x_A
        h_fwd = self.cond_net_fwd(x_A)
        s_B, t_B = h_fwd.chunk(2, dim=-1)
        s_B = s_B.clamp(-0.5, 0.5)  # scale in [exp(-0.5), exp(0.5)] = [0.607, 1.649]
        x_B_prime = x_B * torch.exp(s_B) + t_B

        # Reverse: transform x_A conditioned on x_B'
        h_rev = self.cond_net_rev(x_B_prime)
        s_A, t_A = h_rev.chunk(2, dim=-1)
        s_A = s_A.clamp(-0.5, 0.5)
        x_A_prime = x_A * torch.exp(s_A) + t_A

        # Reassemble
        x_out = torch.empty_like(x)
        x_out[:, self.indices_A] = x_A_prime
        x_out[:, self.indices_B] = x_B_prime

        return x_out, [s_B, s_A]


class CycleBlockFlow(nn.Module):
    """Stack of unconditional cycle-structured coupling blocks.

    The flow learns a single universal multivariate transform that
    corrects inter-marker correlations. It does NOT condition on
    batch/sample — the CycleDegradationModel handles batch-specific
    affine correction upstream. The flow's job is purely to fix
    residual multivariate misalignment that per-marker affine can't.

    This means the same transform is applied at training and inference,
    avoiding the train/inference mismatch of conditional approaches.
    """

    def __init__(
        self,
        n_markers: int,
        partitions: List[Tuple[np.ndarray, np.ndarray]],
    ):
        super().__init__()
        self.n_markers = n_markers

        self.blocks = nn.ModuleList([
            CycleCouplingBlock(part_A, part_B)
            for part_A, part_B in partitions
        ])

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: (N, M) affine-corrected expression

        Returns:
            x_out: (N, M) flow-corrected expression
            all_scales: list of scale tensors from all blocks
        """
        all_scales = []
        for block in self.blocks:
            x, scales = block(x)
            all_scales.extend(scales)

        return x, all_scales


class SpaNCyFlow(nn.Module):
    """SpaNCy-Flow: CycleDegradation + Unconditional Normalizing Flow.

    The CycleDegradationModel handles batch/sample-specific affine correction.
    The CycleBlockFlow then applies a universal (batch-agnostic) multivariate
    transform to fix inter-marker correlations. Because the flow is unconditional,
    the exact same transform runs at training and inference — no distribution
    mismatch from swapping embeddings.
    """

    def __init__(
        self,
        n_markers: int,
        n_batches: int,
        n_samples: int,
        n_cycles: int,
        partitions: List[Tuple[np.ndarray, np.ndarray]],
    ):
        super().__init__()
        self.cycle_model = CycleDegradationModel(n_batches, n_samples, n_cycles, n_markers)
        self.flow = CycleBlockFlow(
            n_markers=n_markers,
            partitions=partitions,
        )

    def forward(
        self,
        X: torch.Tensor,
        batch_ids: torch.Tensor,
        sample_ids: torch.Tensor,
        marker_cycles: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Training forward pass."""
        gamma, beta = self.cycle_model(batch_ids, sample_ids, marker_cycles)
        X_affine = (X - beta) / gamma
        X_corrected, scales = self.flow(X_affine)

        return {
            "X_affine": X_affine,
            "X_corrected": X_corrected,
            "gamma": gamma,
            "beta": beta,
            "scales": scales,
        }

    @torch.no_grad()
    def normalize(
        self,
        X: torch.Tensor,
        batch_ids: torch.Tensor,
        sample_ids: torch.Tensor,
        marker_cycles: torch.Tensor,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """Inference: affine correction + unconditional flow.

        Args:
            alpha: Blending weight for flow correction.
                   0.0 = pure affine, 1.0 = full flow correction.
        """
        self.eval()
        X_affine = self.cycle_model.correct(X, batch_ids, sample_ids, marker_cycles)

        if alpha == 0.0:
            return X_affine

        X_flow, _ = self.flow(X_affine)

        # Alpha blending: interpolate between affine and flow output
        return X_affine + alpha * (X_flow - X_affine)


# ──────────────────────────────────────────────────────────────────────────────
# Losses
# ──────────────────────────────────────────────────────────────────────────────


def mmd_rbf_loss(
    X: torch.Tensor,
    batch_ids: torch.Tensor,
    bandwidths: Tuple[float, ...] = (0.1, 0.5, 1.0, 5.0, 10.0),
    n_samples: int = 256,
) -> torch.Tensor:
    """Multi-scale RBF kernel MMD² between all batch pairs.

    Directly optimizes distributional alignment in 20D expression space —
    the exact quantity that kBET measures.

    Args:
        X: (N, M) corrected expression matrix
        batch_ids: (N,) batch labels
        bandwidths: RBF kernel bandwidths (multi-scale for robustness)
        n_samples: Cells to subsample per batch for MMD computation

    Returns:
        Mean MMD² across all batch pairs present in the mini-batch.
    """
    unique_batches = torch.unique(batch_ids)
    n_batches = unique_batches.size(0)

    if n_batches < 2:
        return torch.tensor(0.0, device=X.device)

    # Collect subsampled cells per batch
    batch_samples = {}
    for b in unique_batches:
        b_mask = (batch_ids == b).nonzero(as_tuple=True)[0]
        n_avail = b_mask.size(0)
        if n_avail == 0:
            continue
        n_take = min(n_samples, n_avail)
        perm = torch.randperm(n_avail, device=X.device)[:n_take]
        batch_samples[b.item()] = X[b_mask[perm]]

    if len(batch_samples) < 2:
        return torch.tensor(0.0, device=X.device)

    bw = torch.tensor(bandwidths, device=X.device, dtype=X.dtype)

    total_mmd = torch.tensor(0.0, device=X.device)
    n_pairs = 0

    batch_keys = list(batch_samples.keys())
    for i in range(len(batch_keys)):
        for j in range(i + 1, len(batch_keys)):
            X_i = batch_samples[batch_keys[i]]  # (n_i, M)
            X_j = batch_samples[batch_keys[j]]  # (n_j, M)

            # Pairwise squared distances
            # K(x,y) = sum_bw exp(-||x-y||² / (2 * bw²))
            dist_ii = torch.cdist(X_i, X_i).pow(2)  # (n_i, n_i)
            dist_jj = torch.cdist(X_j, X_j).pow(2)  # (n_j, n_j)
            dist_ij = torch.cdist(X_i, X_j).pow(2)  # (n_i, n_j)

            # Multi-scale RBF kernel
            k_ii = torch.zeros(1, device=X.device)
            k_jj = torch.zeros(1, device=X.device)
            k_ij = torch.zeros(1, device=X.device)

            for b_val in bw:
                gamma = 1.0 / (2.0 * b_val * b_val)
                k_ii = k_ii + torch.exp(-gamma * dist_ii).mean()
                k_jj = k_jj + torch.exp(-gamma * dist_jj).mean()
                k_ij = k_ij + torch.exp(-gamma * dist_ij).mean()

            mmd2 = k_ii + k_jj - 2 * k_ij
            total_mmd = total_mmd + mmd2
            n_pairs += 1

    if n_pairs == 0:
        return torch.tensor(0.0, device=X.device)

    return total_mmd / n_pairs


def per_marker_mmd_loss(
    X: torch.Tensor,
    batch_ids: torch.Tensor,
    bandwidths: Tuple[float, ...] = (0.1, 0.5, 1.0, 5.0),
    n_samples: int = 256,
) -> torch.Tensor:
    """Per-marker 1D MMD² averaged across markers and batch pairs.

    Aligns each marker's marginal distribution across batches individually.
    Complements the joint 20D MMD by preventing per-marker distortion that
    the 20D loss might miss. No thresholds — purely distributional.

    Args:
        X: (N, M) corrected expression matrix
        batch_ids: (N,) batch labels
        bandwidths: RBF kernel bandwidths for 1D distances
        n_samples: Cells to subsample per batch
    """
    unique_batches = torch.unique(batch_ids)
    n_batches = unique_batches.size(0)
    n_markers = X.size(1)

    if n_batches < 2:
        return torch.tensor(0.0, device=X.device)

    # Collect subsampled cells per batch
    batch_samples = {}
    for b in unique_batches:
        b_mask = (batch_ids == b).nonzero(as_tuple=True)[0]
        n_avail = b_mask.size(0)
        if n_avail == 0:
            continue
        n_take = min(n_samples, n_avail)
        perm = torch.randperm(n_avail, device=X.device)[:n_take]
        batch_samples[b.item()] = X[b_mask[perm]]

    if len(batch_samples) < 2:
        return torch.tensor(0.0, device=X.device)

    bw = torch.tensor(bandwidths, device=X.device, dtype=X.dtype)
    batch_keys = list(batch_samples.keys())

    total_mmd = torch.tensor(0.0, device=X.device)
    n_pairs = 0

    for i in range(len(batch_keys)):
        for j in range(i + 1, len(batch_keys)):
            X_i = batch_samples[batch_keys[i]]  # (n_i, M)
            X_j = batch_samples[batch_keys[j]]  # (n_j, M)

            # Per-marker 1D MMD
            marker_mmd = torch.tensor(0.0, device=X.device)
            for m in range(n_markers):
                xi = X_i[:, m].unsqueeze(1)  # (n_i, 1)
                xj = X_j[:, m].unsqueeze(1)  # (n_j, 1)

                dist_ii = torch.cdist(xi, xi).pow(2)
                dist_jj = torch.cdist(xj, xj).pow(2)
                dist_ij = torch.cdist(xi, xj).pow(2)

                k_ii = torch.zeros(1, device=X.device)
                k_jj = torch.zeros(1, device=X.device)
                k_ij = torch.zeros(1, device=X.device)

                for b_val in bw:
                    gamma = 1.0 / (2.0 * b_val * b_val)
                    k_ii = k_ii + torch.exp(-gamma * dist_ii).mean()
                    k_jj = k_jj + torch.exp(-gamma * dist_jj).mean()
                    k_ij = k_ij + torch.exp(-gamma * dist_ij).mean()

                marker_mmd = marker_mmd + (k_ii + k_jj - 2 * k_ij)

            total_mmd = total_mmd + marker_mmd / n_markers
            n_pairs += 1

    if n_pairs == 0:
        return torch.tensor(0.0, device=X.device)

    return total_mmd / n_pairs


def distribution_shape_loss(
    X_corrected: torch.Tensor,
    X_affine: torch.Tensor,
    sharpness: float = 10.0,
) -> torch.Tensor:
    """Penalize changes in per-marker distribution shape.

    Three components:
    1. Variance ratio: penalize (var_after / var_before - 1)^2 per marker.
       Directly prevents distribution compression/expansion.
    2. Positive fraction: sigmoid-based check preserving bimodal balance.
    3. IQR ratio: outlier-robust width preservation.

    Args:
        X_corrected: (N, M) flow output
        X_affine: (N, M) affine-only output (reference)
        sharpness: Sigmoid sharpness for positive fraction thresholding
    """
    # --- Component 1: Variance ratio (primary anti-compression) ---
    var_before = X_affine.var(dim=0).clamp(min=1e-6)
    var_after = X_corrected.var(dim=0).clamp(min=1e-6)
    var_ratio = var_after / var_before
    loss_var = ((var_ratio - 1.0) ** 2).mean()

    # --- Component 2: Positive fraction preservation ---
    thresholds = X_affine.median(dim=0).values
    frac_before = torch.sigmoid((X_affine - thresholds.unsqueeze(0)) * sharpness).mean(dim=0)
    frac_after = torch.sigmoid((X_corrected - thresholds.unsqueeze(0)) * sharpness).mean(dim=0)
    loss_frac = ((frac_after - frac_before) ** 2).mean()

    # --- Component 3: IQR ratio (outlier-robust width) ---
    q_vals = torch.tensor([0.25, 0.75], device=X_affine.device)
    q_before = torch.quantile(X_affine, q_vals, dim=0)
    q_after = torch.quantile(X_corrected, q_vals, dim=0)
    iqr_before = (q_before[1] - q_before[0]).clamp(min=1e-6)
    iqr_after = (q_after[1] - q_after[0]).clamp(min=1e-6)
    iqr_ratio = iqr_after / iqr_before
    loss_iqr = ((iqr_ratio - 1.0) ** 2).mean()

    return 2.0 * loss_var + 1.0 * loss_frac + 1.0 * loss_iqr


def quantile_alignment_loss(
    X: torch.Tensor,
    sample_ids: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.1, 0.25),
) -> torch.Tensor:
    """Lower-quantile alignment across samples.

    Only matches the 10th and 25th percentiles of each marker across samples.
    These quantiles fall safely within the negative (background) population
    for CyCIF markers, regardless of the positive cell fraction.
    """
    unique_samples = torch.unique(sample_ids)
    if unique_samples.size(0) < 2:
        return torch.tensor(0.0, device=X.device)

    q_tensor = torch.tensor(quantiles, dtype=torch.float32, device=X.device)
    global_q = torch.quantile(X, q_tensor, dim=0)
    q_spread = (global_q[-1] - global_q[0]).clamp(min=1e-6)

    loss = torch.tensor(0.0, device=X.device)
    n_counted = 0

    for s in unique_samples:
        mask = sample_ids == s
        if mask.sum() < 50:
            continue
        sample_q = torch.quantile(X[mask], q_tensor, dim=0)
        loss = loss + (((sample_q - global_q) / q_spread) ** 2).mean()
        n_counted += 1

    if n_counted == 0:
        return torch.tensor(0.0, device=X.device)

    return loss / n_counted


def flow_regularization_loss(scales: List[torch.Tensor]) -> torch.Tensor:
    """Regularize coupling block scale parameters toward zero.

    Penalizes large log-scale values (s) to prevent extreme transforms.
    s=0 means no scaling (identity), which is the desired starting point.
    """
    if not scales:
        return torch.tensor(0.0)
    total = torch.tensor(0.0, device=scales[0].device)
    for s in scales:
        total = total + (s ** 2).mean()
    return total / len(scales)


def _otsu_threshold(values: np.ndarray, n_bins: int = 200) -> float:
    """Compute Otsu's threshold for a 1D array."""
    lo, hi = np.percentile(values, [1, 99])
    if hi - lo < 1e-8:
        return float(np.median(values))
    counts, edges = np.histogram(values, bins=np.linspace(lo, hi, n_bins + 1))
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = counts.sum()
    if total == 0:
        return float(np.median(values))

    best_thresh = centers[0]
    best_var = -1.0
    sum_total = (counts * centers).sum()
    sum_bg = 0.0
    weight_bg = 0

    for i in range(len(counts)):
        weight_bg += counts[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += counts[i] * centers[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = centers[i]

    return float(best_thresh)


def positive_population_table(
    adata: ad.AnnData,
    raw_layer: Optional[str] = None,
    norm_layer: str = "normalized",
    sample_col: str = "sample_id",
    marker_names: Optional[List[str]] = None,
    log_transform: bool = True,
):
    """Compute per-marker per-sample positive cell percentage.

    Compares raw vs normalized data to verify biological signal preservation.
    Uses Otsu's method to find the threshold between negative and positive
    populations for each marker.

    Args:
        adata: AnnData with raw data in .X and normalized in .layers[norm_layer].
        raw_layer: Layer name for raw data (None = adata.X).
        norm_layer: Layer name for normalized data.
        sample_col: Column in adata.obs identifying samples.
        marker_names: Override marker names (default: adata.var_names).
        log_transform: If True, apply log1p before thresholding.

    Returns:
        DataFrame with columns: marker, sample, pct_pos_raw, pct_pos_norm, delta
    """
    import pandas as pd

    if marker_names is None:
        marker_names = list(adata.var_names)

    X_raw = np.asarray(adata.X.toarray() if sp.issparse(adata.X) else adata.X)
    if raw_layer is not None:
        X_raw = np.asarray(adata.layers[raw_layer])
    X_norm = np.asarray(adata.layers[norm_layer])

    if log_transform:
        X_raw_t = np.log1p(np.clip(X_raw, 0, None))
        X_norm_t = np.log1p(np.clip(X_norm, 0, None))
    else:
        X_raw_t = X_raw
        X_norm_t = X_norm

    # Determine sample IDs
    s_col = None
    for col in (sample_col, "sample_id", "sample", "Sample", "patient_id"):
        if col in adata.obs.columns:
            s_col = col
            break
    if s_col is None:
        s_col = "batch"
    sample_ids = adata.obs[s_col].values
    unique_samples = sorted(np.unique(sample_ids).tolist())

    rows = []
    n_markers = len(marker_names)

    for m in range(n_markers):
        # Otsu threshold on global raw distribution
        threshold = _otsu_threshold(X_raw_t[:, m])

        for s in unique_samples:
            mask = sample_ids == s
            n_cells = mask.sum()
            if n_cells < 10:
                continue
            pct_raw = 100.0 * (X_raw_t[mask, m] > threshold).sum() / n_cells
            pct_norm = 100.0 * (X_norm_t[mask, m] > threshold).sum() / n_cells
            rows.append({
                "marker": marker_names[m],
                "sample": s,
                "pct_pos_raw": round(float(pct_raw), 2),
                "pct_pos_norm": round(float(pct_norm), 2),
                "delta": round(float(pct_norm - pct_raw), 2),
            })

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Sampling (kept from original SpaNCy)
# ──────────────────────────────────────────────────────────────────────────────


class SpatialClusterSampler:
    """Mini-batch sampler using spatial k-means clusters across batches."""

    def __init__(
        self,
        coords: np.ndarray,
        batch_ids: np.ndarray,
        cluster_size: int = 500,
        cells_per_step: int = 6000,
        seed: int = 42,
    ):
        self.coords = coords
        self.batch_ids = batch_ids
        self.cluster_size = cluster_size
        self.cells_per_step = cells_per_step
        self.rng = np.random.RandomState(seed)

        n_clusters = max(1, len(coords) // cluster_size)
        log.info("Fitting %d spatial clusters...", n_clusters)
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=4096)
        self.cluster_labels = km.fit_predict(coords)
        self.n_clusters = n_clusters
        self.unique_batches = np.unique(batch_ids)

    def sample(self) -> np.ndarray:
        """Return indices for one mini-batch."""
        indices = []
        target_per_batch = self.cells_per_step // len(self.unique_batches)

        for b in self.unique_batches:
            b_mask = self.batch_ids == b
            b_indices = np.where(b_mask)[0]
            b_clusters = self.cluster_labels[b_mask]
            unique_cl = np.unique(b_clusters)

            n_cl_sample = max(1, target_per_batch // self.cluster_size)
            chosen_cl = self.rng.choice(unique_cl, size=min(n_cl_sample, len(unique_cl)), replace=False)

            for cl in chosen_cl:
                cl_idx = b_indices[b_clusters == cl]
                if len(cl_idx) > self.cluster_size:
                    cl_idx = self.rng.choice(cl_idx, size=self.cluster_size, replace=False)
                indices.append(cl_idx)

        return np.concatenate(indices) if indices else np.array([], dtype=np.int64)

    def __len__(self) -> int:
        return max(1, len(self.coords) // self.cells_per_step)


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────


def train(
    adata: ad.AnnData,
    cycle_config: Dict[int, List[str]],
    n_epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    k_neighbors: int = 15,
    cluster_size: int = 500,
    cells_per_step: int = 16000,
    device_str: str = "cpu",
    warmup_epochs: int = 5,
    mmd_ramp_start: int = 3,
    mmd_ramp_end: int = 7,
    w_mmd: float = 2.0,
    w_shape: float = 2.0,
    w_align: float = 0.5,
    w_flow_reg: float = 0.5,
    mmd_bandwidths: Tuple[float, ...] = (0.1, 0.5, 1.0, 5.0, 10.0),
    mmd_samples: int = 256,
    n_flow_blocks: int = 4,
    w_marker_mmd: float = 1.0,
) -> Tuple["SpaNCyFlow", RobustScaler, np.ndarray, Dict[str, List[float]]]:
    """Train SpaNCy-Flow model.

    Returns (model, scaler, marker_cycles, history).

    The training loop uses 6 losses:
    - L_identity: Huber(X_corrected, X_affine) — keep near affine baseline
    - L_mmd: Multi-scale RBF MMD between batches in output space (warmed up)
    - L_marker_mmd: Per-marker 1D MMD — aligns each marker's marginal independently (warmed up)
    - L_shape: Preserve distribution shape (variance ratio + positive fraction + IQR ratio)
    - L_quantile: Lower quantile alignment across samples
    - L_flow_reg: Regularize coupling scale parameters
    """
    device = torch.device(device_str)

    # -- Preprocessing --
    X_raw = np.asarray(adata.X)
    if sp.issparse(adata.X):
        X_raw = adata.X.toarray()
    X_scaled, scaler = log1p_scale(X_raw)

    marker_names = list(adata.var_names)
    marker_cycles = assign_marker_cycles(marker_names, cycle_config)
    marker_cycles_t = torch.tensor(marker_cycles, dtype=torch.long, device=device)
    n_markers = len(marker_names)
    n_cycles = int(marker_cycles.max()) + 1

    # Encode batch labels
    batch_cats = adata.obs["batch"].astype("category")
    batch_codes = batch_cats.cat.codes.values.astype(np.int64)
    n_batches = int(batch_codes.max()) + 1

    # Encode sample labels
    sample_col = None
    for col in ("sample_id", "sample", "Sample", "patient_id", "patient"):
        if col in adata.obs.columns:
            sample_col = col
            break
    if sample_col is None:
        sample_col = "batch"
        log.warning("No sample column found; using 'batch' as sample proxy")
    sample_cats = adata.obs[sample_col].astype("category")
    sample_codes = sample_cats.cat.codes.values.astype(np.int64)
    n_samples = int(sample_codes.max()) + 1
    log.info(
        "Detected %d batches, %d samples (col='%s'), %d cycles, %d markers",
        n_batches, n_samples, sample_col, n_cycles, n_markers,
    )

    # Spatial graph (for sampler only — not used in model forward pass)
    coords = get_spatial_coords(adata)
    scene_ids = get_scene_ids(adata)

    # -- Cycle partitions for flow --
    partitions = make_cycle_partitions(marker_cycles, n_blocks=n_flow_blocks)
    for i, (pA, pB) in enumerate(partitions):
        markers_A = [marker_names[j] for j in pA]
        markers_B = [marker_names[j] for j in pB]
        log.info("Flow block %d: A(%d)=%s | B(%d)=%s",
                 i, len(pA), markers_A, len(pB), markers_B)

    # -- Model --
    model = SpaNCyFlow(
        n_markers=n_markers,
        n_batches=n_batches,
        n_samples=n_samples,
        n_cycles=n_cycles,
        partitions=partitions,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    log.info("Model parameters: %d", param_count)

    # -- Optimizer + Scheduler --
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, n_epochs - warmup_epochs))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    # -- Sampler --
    sampler = SpatialClusterSampler(
        coords, batch_codes, cluster_size=cluster_size, cells_per_step=cells_per_step
    )
    steps_per_epoch = len(sampler)

    # -- Tensors --
    X_all = torch.tensor(X_scaled, dtype=torch.float32)
    batch_all = torch.tensor(batch_codes, dtype=torch.long)
    sample_all = torch.tensor(sample_codes, dtype=torch.long)

    # -- Training loop --
    huber = nn.HuberLoss(delta=1.0)

    log.info(
        "Starting training: %d epochs, %d steps/epoch, %d markers: %s",
        n_epochs, steps_per_epoch, n_markers, ", ".join(marker_names),
    )
    log.info(
        "Loss weights: identity=1.0, mmd=%.1f, marker_mmd=%.1f (ramp %d→%d), "
        "shape=%.1f, quantile=%.1f, flow_reg=%.2f",
        w_mmd, w_marker_mmd, mmd_ramp_start, mmd_ramp_end,
        w_shape, w_align, w_flow_reg,
    )
    model.train()

    history: Dict[str, List[float]] = {
        "loss": [], "identity": [], "mmd": [], "marker_mmd": [],
        "shape": [], "quantile": [], "flow_reg": [], "lr": [], "mmd_weight": [],
    }

    for epoch in range(n_epochs):
        epoch_loss = 0.0
        epoch_identity = 0.0
        epoch_mmd = 0.0
        epoch_marker_mmd = 0.0
        epoch_shape = 0.0
        epoch_quantile = 0.0
        epoch_flow_reg = 0.0

        # MMD weight warmup
        if epoch < mmd_ramp_start:
            mmd_w = 0.0
        elif epoch < mmd_ramp_end:
            mmd_w = w_mmd * (epoch - mmd_ramp_start) / (mmd_ramp_end - mmd_ramp_start)
        else:
            mmd_w = w_mmd

        for step in range(steps_per_epoch):
            idx = sampler.sample()
            if len(idx) < 10:
                continue

            X_batch = X_all[idx].to(device)
            batch_ids = batch_all[idx].to(device)
            sample_ids = sample_all[idx].to(device)

            # Forward
            out = model(X_batch, batch_ids, sample_ids, marker_cycles_t)

            # Losses
            loss_identity = huber(out["X_corrected"], out["X_affine"])
            loss_mmd = mmd_rbf_loss(
                out["X_corrected"], batch_ids,
                bandwidths=mmd_bandwidths, n_samples=mmd_samples,
            )
            loss_shape = distribution_shape_loss(
                out["X_corrected"], out["X_affine"],
            )
            loss_quantile = quantile_alignment_loss(out["X_corrected"], sample_ids)
            loss_flow_reg = flow_regularization_loss(out["scales"])
            loss_marker_mmd = per_marker_mmd_loss(
                out["X_corrected"], batch_ids, n_samples=mmd_samples,
            )

            # mmd_w_factor shares ramp with 20D MMD
            mmd_w_factor = mmd_w / w_mmd if w_mmd > 0 else 0.0
            marker_mmd_w = mmd_w_factor * w_marker_mmd

            loss = (loss_identity
                    + mmd_w * loss_mmd
                    + marker_mmd_w * loss_marker_mmd
                    + w_shape * loss_shape
                    + w_align * loss_quantile
                    + w_flow_reg * loss_flow_reg)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_identity += loss_identity.item()
            epoch_mmd += loss_mmd.item()
            epoch_marker_mmd += loss_marker_mmd.item()
            epoch_shape += loss_shape.item()
            epoch_quantile += loss_quantile.item()
            epoch_flow_reg += loss_flow_reg.item()

            # Per-step progress for long epochs
            if steps_per_epoch > 20 and (step + 1) % max(1, steps_per_epoch // 5) == 0:
                log.info(
                    "  Epoch %3d  step %d/%d  loss=%.4f  id=%.4f  mmd=%.4f  "
                    "mmmd=%.4f  shape=%.4f  quant=%.4f  freg=%.4f",
                    epoch + 1, step + 1, steps_per_epoch,
                    loss.item(), loss_identity.item(), loss_mmd.item(),
                    loss_marker_mmd.item(),
                    loss_shape.item(), loss_quantile.item(), loss_flow_reg.item(),
                )

        scheduler.step()
        n_steps = max(steps_per_epoch, 1)

        # Record history
        history["loss"].append(epoch_loss / n_steps)
        history["identity"].append(epoch_identity / n_steps)
        history["mmd"].append(epoch_mmd / n_steps)
        history["marker_mmd"].append(epoch_marker_mmd / n_steps)
        history["shape"].append(epoch_shape / n_steps)
        history["quantile"].append(epoch_quantile / n_steps)
        history["flow_reg"].append(epoch_flow_reg / n_steps)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["mmd_weight"].append(mmd_w)

        log.info(
            "Epoch %3d/%d  loss=%.4f  id=%.4f  mmd=%.4f  mmmd=%.4f  "
            "shape=%.4f  quant=%.4f  freg=%.4f  mmd_w=%.2f  lr=%.2e  "
            "[%d cells/step]",
            epoch + 1, n_epochs,
            history["loss"][-1], history["identity"][-1],
            history["mmd"][-1], history["marker_mmd"][-1],
            history["shape"][-1],
            history["quantile"][-1], history["flow_reg"][-1],
            mmd_w, optimizer.param_groups[0]["lr"],
            cells_per_step,
        )

    log.info("Training complete. Final loss=%.4f", history["loss"][-1])
    return model, scaler, marker_cycles, history


# ──────────────────────────────────────────────────────────────────────────────
# Post-hoc mode alignment (unchanged from original SpaNCy)
# ──────────────────────────────────────────────────────────────────────────────


def _find_peaks(
    counts: np.ndarray,
    bins: np.ndarray,
    min_prominence_frac: float = 0.02,
) -> List[float]:
    """Find prominent peaks in a histogram, ordered left to right."""
    counts_smooth = gaussian_filter1d(counts.astype(np.float64), sigma=2)
    max_height = counts_smooth.max()
    if max_height < 1:
        return [(bins[0] + bins[-1]) / 2]

    peaks, _ = find_peaks(
        counts_smooth, prominence=max_height * min_prominence_frac
    )
    if len(peaks) == 0:
        idx = int(counts_smooth.argmax())
        return [(bins[idx] + bins[idx + 1]) / 2]

    return [(bins[p] + bins[p + 1]) / 2 for p in peaks]


def _safe_piecewise_transform(
    vals: np.ndarray,
    src_peaks: List[float],
    dst_peaks: List[float],
) -> np.ndarray:
    """Piecewise linear transform with clamped extrapolation (slope=1)."""
    s0, s1 = src_peaks[0], src_peaks[1]
    d0, d1 = dst_peaks[0], dst_peaks[1]

    out = vals.copy()
    mask_below = vals <= s0
    out[mask_below] = vals[mask_below] + (d0 - s0)

    src_span = s1 - s0
    dst_span = d1 - d0
    if src_span > 1e-8:
        scale = dst_span / src_span
        mask_mid = (vals > s0) & (vals <= s1)
        out[mask_mid] = d0 + (vals[mask_mid] - s0) * scale
    else:
        mask_mid = (vals > s0) & (vals <= s1)
        out[mask_mid] = vals[mask_mid] + (d0 - s0)

    mask_above = vals > s1
    out[mask_above] = vals[mask_above] + (d1 - s1)

    return out


def sample_mode_align(
    X: np.ndarray,
    sample_ids: np.ndarray,
    n_bins: int = 200,
    marker_names: Optional[List[str]] = None,
) -> np.ndarray:
    """Per-marker, per-sample peak alignment with safe piecewise correction."""
    unique_samples = np.unique(sample_ids)
    n_markers = X.shape[1]

    X_aligned = X.copy()

    for m in range(n_markers):
        col = X[:, m]
        lo, hi = np.percentile(col, [1, 99])
        if hi - lo < 1e-6:
            continue
        bins = np.linspace(lo, hi, n_bins + 1)

        counts_global, _ = np.histogram(col, bins=bins)
        global_peaks = _find_peaks(counts_global, bins)

        n_piecewise = 0
        n_shift = 0

        for s in unique_samples:
            mask = sample_ids == s
            vals = col[mask]
            if len(vals) < 50:
                continue
            counts_s, _ = np.histogram(vals, bins=bins)
            sample_peaks = _find_peaks(counts_s, bins)

            if len(global_peaks) >= 2 and len(sample_peaks) >= 2:
                X_aligned[mask, m] = _safe_piecewise_transform(
                    vals, sample_peaks[:2], global_peaks[:2],
                )
                n_piecewise += 1
            else:
                shift = global_peaks[0] - sample_peaks[0]
                X_aligned[mask, m] = vals + shift
                n_shift += 1

        n_total = n_piecewise + n_shift
        mname = marker_names[m] if marker_names and m < len(marker_names) else str(m)
        log.info(
            "  %-10s: global_peaks=%d, piecewise=%d/%d, shift=%d/%d",
            mname, len(global_peaks), n_piecewise, n_total, n_shift, n_total,
        )

    return X_aligned


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def normalize_adata(
    adata: ad.AnnData,
    model: SpaNCyFlow,
    scaler: RobustScaler,
    marker_cycles: np.ndarray,
    device_str: str = "cpu",
    inference_batch_size: int = 50000,
    mode: str = "flow",
    align_samples: bool = False,
    sample_col: str = "sample_id",
    flow_alpha: float = 1.0,
    layer_name: str = "normalized",
) -> ad.AnnData:
    """Run inference and store results in adata.layers[layer_name].

    Args:
        mode: Correction strategy.
            "affine" — Only CycleDegradationModel gamma/beta. Shape-preserving.
            "flow"   — (default) Affine + flow with mean-embedding reference.
                       Corrects inter-marker correlations across batches.
        flow_alpha: Blending weight for flow correction (default 1.0).
            0 = pure affine, 1 = full flow. Only used when mode="flow".
        align_samples: If True, apply post-hoc per-marker peak alignment.
        layer_name: Where to store in adata.layers (default 'normalized').
    """
    device = torch.device(device_str)
    model = model.to(device)
    model.eval()

    X_raw = np.asarray(adata.X)
    if sp.issparse(adata.X):
        X_raw = adata.X.toarray()

    X_log = np.log1p(np.clip(X_raw, 0, None))
    X_scaled = scaler.transform(X_log).astype(np.float32)

    batch_cats = adata.obs["batch"].astype("category")
    batch_codes = batch_cats.cat.codes.values.astype(np.int64)

    s_col = None
    for col in (sample_col, "sample_id", "sample", "Sample", "patient_id", "patient"):
        if col in adata.obs.columns:
            s_col = col
            break
    if s_col is None:
        s_col = "batch"
    sample_cats = adata.obs[s_col].astype("category")
    sample_codes = sample_cats.cat.codes.values.astype(np.int64)

    marker_cycles_t = torch.tensor(marker_cycles, dtype=torch.long, device=device)
    X_all = torch.tensor(X_scaled, dtype=torch.float32)
    batch_all = torch.tensor(batch_codes, dtype=torch.long)
    sample_all = torch.tensor(sample_codes, dtype=torch.long)

    n_cells = adata.n_obs
    n_markers = adata.n_vars
    X_norm_scaled = np.zeros((n_cells, n_markers), dtype=np.float32)

    if mode == "affine":
        log.info("Normalizing with affine-only correction (shape-preserving)...")
        for chunk_i in range(max(1, math.ceil(n_cells / inference_batch_size))):
            start = chunk_i * inference_batch_size
            end = min(start + inference_batch_size, n_cells)

            X_chunk = X_all[start:end].to(device)
            batch_chunk = batch_all[start:end].to(device)
            sample_chunk = sample_all[start:end].to(device)

            X_out = model.cycle_model.correct(X_chunk, batch_chunk, sample_chunk, marker_cycles_t)
            X_norm_scaled[start:end] = X_out.cpu().numpy()

            if (chunk_i + 1) % 10 == 0 or chunk_i == 0:
                log.info("Inference chunk %d/%d", chunk_i + 1,
                         max(1, math.ceil(n_cells / inference_batch_size)))

    elif mode == "flow":
        log.info("Normalizing with flow correction (alpha=%.2f)...", flow_alpha)
        for chunk_i in range(max(1, math.ceil(n_cells / inference_batch_size))):
            start = chunk_i * inference_batch_size
            end = min(start + inference_batch_size, n_cells)

            X_chunk = X_all[start:end].to(device)
            batch_chunk = batch_all[start:end].to(device)
            sample_chunk = sample_all[start:end].to(device)

            X_out = model.normalize(
                X_chunk, batch_chunk, sample_chunk,
                marker_cycles_t, alpha=flow_alpha,
            )
            X_norm_scaled[start:end] = X_out.cpu().numpy()

            if (chunk_i + 1) % 10 == 0 or chunk_i == 0:
                log.info("Inference chunk %d/%d", chunk_i + 1,
                         max(1, math.ceil(n_cells / inference_batch_size)))
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'affine' or 'flow'.")

    # Inverse transform: unscale → log space
    X_norm_log = scaler.inverse_transform(X_norm_scaled)

    # Per-sample mode alignment in log space
    if align_samples:
        s_col_align = None
        for col in (sample_col, "sample", "Sample", "patient_id", "patient"):
            if col in adata.obs.columns:
                s_col_align = col
                break
        if s_col_align is not None:
            sample_ids = adata.obs[s_col_align].values
            n_unique = len(np.unique(sample_ids))
            if n_unique > 1:
                log.info(
                    "Applying per-sample mode alignment in log space "
                    "across %d samples (col='%s')...",
                    n_unique, s_col_align,
                )
                mnames = list(adata.var_names) if adata is not None else None
                X_norm_log = sample_mode_align(
                    X_norm_log, sample_ids, marker_names=mnames,
                )
            else:
                log.info("Only 1 sample found — skipping sample alignment.")
        else:
            log.warning(
                "align_samples=True but no sample column found "
                "(tried: %s, sample, Sample, patient_id). Skipping.",
                sample_col,
            )

    # Log-space cap
    raw_log_max = np.log1p(np.clip(np.asarray(
        adata.X.toarray() if sp.issparse(adata.X) else adata.X
    ), 0, None)).max()
    log_cap = max(raw_log_max * 1.2, 15.0)
    n_capped = (X_norm_log > log_cap).sum()
    if n_capped > 0:
        log.info("Capping %d values (%.4f%%) exceeding log-space max %.2f",
                 n_capped, 100 * n_capped / X_norm_log.size, log_cap)
    X_norm_log = np.clip(X_norm_log, None, log_cap)

    X_norm = np.expm1(X_norm_log)
    X_norm = np.clip(X_norm, 0, None)

    adata.layers[layer_name] = X_norm
    log.info(
        "Normalization complete [mode=%s, alpha=%.2f, align=%s]. "
        "Stored in adata.layers['%s'] "
        "(min=%.4f, max=%.4f, mean=%.4f)",
        mode, flow_alpha if mode == "flow" else 0.0, align_samples, layer_name,
        X_norm.min(), X_norm.max(), X_norm.mean(),
    )
    return adata


@torch.no_grad()
def normalize_adata_ensemble(
    adata: ad.AnnData,
    models: List[SpaNCyFlow],
    scalers: List[RobustScaler],
    marker_cycles: np.ndarray,
    device_str: str = "cpu",
    inference_batch_size: int = 50000,
    mode: str = "flow",
    align_samples: bool = False,
    sample_col: str = "sample_id",
    flow_alpha: float = 1.0,
    layer_name: str = "ensemble_normalized",
) -> ad.AnnData:
    """Ensemble inference: average corrections across multiple trained models.

    For affine mode, averages gamma/beta across models.
    For flow mode, each model computes its own full correction path
    (its own gamma/beta → its own flow output), then final outputs
    are averaged.

    Args:
        models: List of trained SpaNCyFlow models.
        scalers: List of RobustScalers (one per model).
        mode: "affine" or "flow".
        flow_alpha: Blending weight for flow correction (default 1.0).
        layer_name: Where to store in adata.layers.
    """
    assert len(models) >= 1, "Need at least one model"
    assert len(models) == len(scalers), "models and scalers must have same length"
    n_models = len(models)

    device = torch.device(device_str)
    for m in models:
        m.to(device)
        m.eval()

    scaler = scalers[0]

    X_raw = np.asarray(adata.X)
    if sp.issparse(adata.X):
        X_raw = adata.X.toarray()

    X_log = np.log1p(np.clip(X_raw, 0, None))
    X_scaled = scaler.transform(X_log).astype(np.float32)

    batch_cats = adata.obs["batch"].astype("category")
    batch_codes = batch_cats.cat.codes.values.astype(np.int64)

    s_col = None
    for col in (sample_col, "sample_id", "sample", "Sample", "patient_id", "patient"):
        if col in adata.obs.columns:
            s_col = col
            break
    if s_col is None:
        s_col = "batch"
    sample_cats = adata.obs[s_col].astype("category")
    sample_codes = sample_cats.cat.codes.values.astype(np.int64)

    marker_cycles_t = torch.tensor(marker_cycles, dtype=torch.long, device=device)
    X_all = torch.tensor(X_scaled, dtype=torch.float32)
    batch_all = torch.tensor(batch_codes, dtype=torch.long)
    sample_all = torch.tensor(sample_codes, dtype=torch.long)

    n_cells = adata.n_obs
    n_markers = adata.n_vars
    X_norm_scaled = np.zeros((n_cells, n_markers), dtype=np.float32)

    n_chunks = max(1, math.ceil(n_cells / inference_batch_size))

    if mode == "affine":
        log.info("Ensemble normalizing (%d models) with affine-only correction...", n_models)
        for chunk_i in range(n_chunks):
            start = chunk_i * inference_batch_size
            end = min(start + inference_batch_size, n_cells)

            X_chunk = X_all[start:end].to(device)
            batch_chunk = batch_all[start:end].to(device)
            sample_chunk = sample_all[start:end].to(device)

            gamma_sum = torch.zeros(end - start, n_markers, device=device)
            beta_sum = torch.zeros(end - start, n_markers, device=device)
            for m in models:
                g, b = m.cycle_model(batch_chunk, sample_chunk, marker_cycles_t)
                gamma_sum += g
                beta_sum += b
            gamma_avg = gamma_sum / n_models
            beta_avg = beta_sum / n_models

            X_out = (X_chunk - beta_avg) / gamma_avg
            X_norm_scaled[start:end] = X_out.cpu().numpy()

            if (chunk_i + 1) % 10 == 0 or chunk_i == 0:
                log.info("Inference chunk %d/%d", chunk_i + 1, n_chunks)

    elif mode == "flow":
        log.info(
            "Ensemble normalizing (%d models) with flow pipeline (alpha=%.2f)...",
            n_models, flow_alpha,
        )
        for chunk_i in range(n_chunks):
            start = chunk_i * inference_batch_size
            end = min(start + inference_batch_size, n_cells)

            X_chunk = X_all[start:end].to(device)
            batch_chunk = batch_all[start:end].to(device)
            sample_chunk = sample_all[start:end].to(device)

            # Each model: own affine → own flow → own output
            output_sum = torch.zeros(end - start, n_markers, device=device)
            for m in models:
                X_out_i = m.normalize(
                    X_chunk, batch_chunk, sample_chunk,
                    marker_cycles_t, alpha=flow_alpha,
                )
                output_sum += X_out_i

            X_out = output_sum / n_models
            X_norm_scaled[start:end] = X_out.cpu().numpy()

            if (chunk_i + 1) % 10 == 0 or chunk_i == 0:
                log.info("Inference chunk %d/%d", chunk_i + 1, n_chunks)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'affine' or 'flow'.")

    # Inverse transform
    X_norm_log = scaler.inverse_transform(X_norm_scaled)

    # Per-sample mode alignment
    if align_samples:
        s_col_align = None
        for col in (sample_col, "sample", "Sample", "patient_id", "patient"):
            if col in adata.obs.columns:
                s_col_align = col
                break
        if s_col_align is not None:
            sample_ids = adata.obs[s_col_align].values
            n_unique = len(np.unique(sample_ids))
            if n_unique > 1:
                log.info(
                    "Applying per-sample mode alignment in log space "
                    "across %d samples (col='%s')...",
                    n_unique, s_col_align,
                )
                mnames = list(adata.var_names) if adata is not None else None
                X_norm_log = sample_mode_align(
                    X_norm_log, sample_ids, marker_names=mnames,
                )

    # Log-space cap
    raw_log_max = np.log1p(np.clip(np.asarray(
        adata.X.toarray() if sp.issparse(adata.X) else adata.X
    ), 0, None)).max()
    log_cap = max(raw_log_max * 1.2, 15.0)
    n_capped = (X_norm_log > log_cap).sum()
    if n_capped > 0:
        log.info("Capping %d values (%.4f%%) exceeding log-space max %.2f",
                 n_capped, 100 * n_capped / X_norm_log.size, log_cap)
    X_norm_log = np.clip(X_norm_log, None, log_cap)

    X_norm = np.expm1(X_norm_log)
    X_norm = np.clip(X_norm, 0, None)

    adata.layers[layer_name] = X_norm
    log.info(
        "Ensemble normalization complete [%d models, mode=%s, alpha=%.2f]. "
        "Stored in adata.layers['%s'] "
        "(min=%.4f, max=%.4f, mean=%.4f)",
        n_models, mode, flow_alpha if mode == "flow" else 0.0, layer_name,
        X_norm.min(), X_norm.max(), X_norm.mean(),
    )
    return adata


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="spancy-flow",
        description="SpaNCy-Flow: Conditional Normalizing Flow for CyCIF Batch Correction",
    )
    p.add_argument("--input", "-i", required=True, help="Input .h5ad file path")
    p.add_argument("--output", "-o", required=True, help="Output .h5ad file path")
    p.add_argument("--epochs", "-e", type=int, default=100, help="Training epochs (default: 100)")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    p.add_argument("--k_neighbors", "-k", type=int, default=15, help="k-NN neighbors for sampler (default: 15)")
    p.add_argument(
        "--cycle_config",
        type=str,
        default=None,
        help="JSON string or file path for cycle->marker mapping.",
    )
    p.add_argument("--batch_size", type=int, default=16000, help="Cells per training step (default: 16000)")
    p.add_argument("--cluster_size", type=int, default=500, help="Spatial cluster size (default: 500)")
    p.add_argument("--device", "-d", type=str, default="cpu", help="Device: cpu or cuda (default: cpu)")
    p.add_argument("--warmup_epochs", type=int, default=5, help="Warmup epochs (default: 5)")
    p.add_argument("--mmd_ramp_start", type=int, default=10, help="Epoch to start MMD warmup (default: 10)")
    p.add_argument("--mmd_ramp_end", type=int, default=30, help="Epoch MMD reaches full weight (default: 30)")
    p.add_argument("--w_mmd", type=float, default=2.0, help="MMD loss weight (default: 2.0)")
    p.add_argument("--w_shape", type=float, default=2.0, help="Shape preservation weight (default: 2.0)")
    p.add_argument("--w_align", type=float, default=0.5, help="Quantile alignment weight (default: 0.5)")
    p.add_argument("--w_flow_reg", type=float, default=0.5, help="Flow regularization weight (default: 0.5)")
    p.add_argument("--w_marker_mmd", type=float, default=1.0, help="Per-marker 1D MMD weight (default: 1.0)")
    p.add_argument("--n_flow_blocks", type=int, default=4, help="Number of coupling blocks (default: 4)")
    p.add_argument("--mmd_samples", type=int, default=256, help="Samples per batch for MMD (default: 256)")
    p.add_argument("--flow_alpha", type=float, default=1.0, help="Flow blending weight at inference (default: 1.0)")
    p.add_argument("--mode", type=str, default="flow", choices=["affine", "flow"],
                   help="Inference mode (default: flow)")
    return p.parse_args(argv)


def load_cycle_config(config_arg: Optional[str]) -> Dict[int, List[str]]:
    """Parse cycle config from JSON string, file path, or return default."""
    if config_arg is None:
        return DEFAULT_CYCLE_CONFIG

    try:
        with open(config_arg, "r") as f:
            raw = json.load(f)
    except (FileNotFoundError, OSError):
        raw = json.loads(config_arg)

    return {int(k): v for k, v in raw.items()}


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cycle_config = load_cycle_config(args.cycle_config)

    adata = load_adata(args.input)

    model, scaler, marker_cycles, history = train(
        adata,
        cycle_config=cycle_config,
        n_epochs=args.epochs,
        lr=args.lr,
        k_neighbors=args.k_neighbors,
        cluster_size=args.cluster_size,
        cells_per_step=args.batch_size,
        device_str=args.device,
        warmup_epochs=args.warmup_epochs,
        mmd_ramp_start=args.mmd_ramp_start,
        mmd_ramp_end=args.mmd_ramp_end,
        w_mmd=args.w_mmd,
        w_shape=args.w_shape,
        w_align=args.w_align,
        w_flow_reg=args.w_flow_reg,
        w_marker_mmd=args.w_marker_mmd,
        n_flow_blocks=args.n_flow_blocks,
        mmd_samples=args.mmd_samples,
    )

    adata = normalize_adata(
        adata,
        model,
        scaler,
        marker_cycles,
        device_str=args.device,
        mode=args.mode,
        flow_alpha=args.flow_alpha,
    )

    log.info("Saving to %s", args.output)
    adata.write_h5ad(args.output)
    log.info("Done. Output: %s (%d cells x %d markers)", args.output, adata.n_obs, adata.n_vars)


if __name__ == "__main__":
    main()
