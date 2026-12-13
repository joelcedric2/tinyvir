"""Shared constants, dataset/pair schema adapters, losses, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_NAMES: tuple[str, ...] = ("comment", "share", "save", "like", "reach")
TARGET_COLS: tuple[str, ...] = tuple(f"y_{h}" for h in HEAD_NAMES)

DEFAULT_COMPOSITE_WEIGHTS: dict[str, float] = {
    "comment": 0.35,
    "share": 0.25,
    "save": 0.15,
    "reach": 0.15,
    "like": 0.10,
}


def weights_vector(weights: Mapping[str, float] | None = None) -> np.ndarray:
    """Return weights ordered as HEAD_NAMES = (comment, share, save, like, reach)."""
    w = weights or DEFAULT_COMPOSITE_WEIGHTS
    vec = np.asarray([float(w[h]) for h in HEAD_NAMES], dtype=np.float32)
    total = float(vec.sum())
    if total > 0:
        vec = vec / total
    return vec


def compute_composite_np(
    head_preds: np.ndarray, weights: Mapping[str, float] | None = None
) -> np.ndarray:
    """Compute weighted composite score from (N, 5) head predictions."""
    w = weights_vector(weights)
    return (head_preds @ w).astype(np.float32)


def compute_composite_torch(
    head_preds: torch.Tensor, weights: Mapping[str, float] | None = None
) -> torch.Tensor:
    """Compute weighted composite score from (B, 5) head predictions."""
    w = torch.tensor(
        weights_vector(weights), dtype=head_preds.dtype, device=head_preds.device
    )
    return (head_preds * w).sum(dim=-1)


class MultiHeadHybridLoss(nn.Module):
    """0.6 * BradleyTerryPairwiseLoss + 0.4 * MultiHeadSmoothL1Loss."""

    def __init__(
        self,
        pairwise_weight: float = 0.6,
        reg_weight: float = 0.4,
        head_weights: Mapping[str, float] | None = None,
        bt_temperature: float = 1.0,
        smooth_l1_beta: float = 0.1,
    ) -> None:
        super().__init__()
        self.pairwise_weight = pairwise_weight
        self.reg_weight = reg_weight
        self.bt_temperature = bt_temperature
        self.smooth_l1_beta = smooth_l1_beta
        self.register_buffer(
            "w", torch.tensor(weights_vector(head_weights), dtype=torch.float32)
        )

    def forward(
        self,
        pred_a: torch.Tensor,
        pred_b: torch.Tensor,
        target_a: torch.Tensor,
        target_b: torch.Tensor,
        comp_target_a: torch.Tensor | None = None,
        comp_target_b: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        w = self.w.to(dtype=pred_a.dtype, device=pred_a.device)
        comp_pred_a = (pred_a * w).sum(dim=-1)
        comp_pred_b = (pred_b * w).sum(dim=-1)

        if comp_target_a is None:
            comp_target_a = (target_a * w).sum(dim=-1)
        if comp_target_b is None:
            comp_target_b = (target_b * w).sum(dim=-1)

        # Multi-head Bradley-Terry: composite + per-head pairwise BCE
        logits_comp = (comp_pred_a - comp_pred_b) / self.bt_temperature
        label_comp = (comp_target_a > comp_target_b).to(dtype=pred_a.dtype)
        # Exclude exact ties safely via mask if any exist
        non_tie_comp = (comp_target_a != comp_target_b).to(dtype=pred_a.dtype)
        bt_comp = (
            F.binary_cross_entropy_with_logits(
                logits_comp, label_comp, reduction="none"
            )
            * non_tie_comp
        ).sum() / non_tie_comp.sum().clamp_min(1.0)

        logits_heads = (pred_a - pred_b) / self.bt_temperature
        labels_heads = (target_a > target_b).to(dtype=pred_a.dtype)
        non_tie_heads = (target_a != target_b).to(dtype=pred_a.dtype)
        bt_heads_raw = (
            F.binary_cross_entropy_with_logits(
                logits_heads, labels_heads, reduction="none"
            )
            * non_tie_heads
        )
        bt_heads = (bt_heads_raw.sum(dim=0) / non_tie_heads.sum(dim=0).clamp_min(1.0) * w).sum()

        bt_loss = 0.5 * bt_comp + 0.5 * bt_heads

        reg_a = F.smooth_l1_loss(pred_a, target_a, beta=self.smooth_l1_beta)
        reg_b = F.smooth_l1_loss(pred_b, target_b, beta=self.smooth_l1_beta)
        reg_loss = 0.5 * (reg_a + reg_b)

        total = self.pairwise_weight * bt_loss + self.reg_weight * reg_loss
        return total, {
            "loss": float(total.detach().item()),
            "bt_loss": float(bt_loss.detach().item()),
            "reg_loss": float(reg_loss.detach().item()),
        }


def resolve_pair_columns(pairs_df: pd.DataFrame) -> tuple[str, str]:
    """Identify the two integer row-index columns in a pairs dataframe."""
    candidates = [
        ("row_idx_a", "row_idx_b"),
        ("idx_a", "idx_b"),
        ("a_idx", "b_idx"),
        ("row_a", "row_b"),
        ("script_idx_a", "script_idx_b"),
    ]
    cols = set(pairs_df.columns)
    for col_a, col_b in candidates:
        if col_a in cols and col_b in cols:
            return col_a, col_b
    raise KeyError(
        f"Could not find pair index columns in {sorted(pairs_df.columns)}. "
        f"Expected one of {candidates}."
    )


def map_pair_indices_to_positions(
    scripts_df: pd.DataFrame, pairs_df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Map pair index columns (row_idx values) to 0..N-1 positional indices in scripts_df."""
    col_a, col_b = resolve_pair_columns(pairs_df)
    raw_a = pairs_df[col_a].to_numpy(dtype=np.int64)
    raw_b = pairs_df[col_b].to_numpy(dtype=np.int64)

    if "row_idx" in scripts_df.columns:
        row_idx_arr = scripts_df["row_idx"].to_numpy(dtype=np.int64)
        if np.array_equal(row_idx_arr, np.arange(len(scripts_df), dtype=np.int64)):
            return raw_a, raw_b
        lookup = {int(r): i for i, r in enumerate(row_idx_arr)}
        pos_a = np.asarray([lookup[int(x)] for x in raw_a], dtype=np.int64)
        pos_b = np.asarray([lookup[int(x)] for x in raw_b], dtype=np.int64)
        return pos_a, pos_b
    return raw_a, raw_b


def compute_spearman_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, comp_true: np.ndarray, comp_pred: np.ndarray
) -> dict[str, float]:
    """Compute Spearman rank correlation per head and on composite."""
    out: dict[str, float] = {}
    for i, head in enumerate(HEAD_NAMES):
        rho, _ = spearmanr(y_true[:, i], y_pred[:, i])
        out[f"spearman_{head}"] = float(0.0 if np.isnan(rho) else rho)
    rho_c, _ = spearmanr(comp_true, comp_pred)
    out["spearman_composite"] = float(0.0 if np.isnan(rho_c) else rho_c)
    return out


def compute_pairwise_metrics(
    comp_true_a: np.ndarray,
    comp_true_b: np.ndarray,
    comp_pred_a: np.ndarray,
    comp_pred_b: np.ndarray,
    pair_types: Sequence[str] | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute overall, same_topic, cross_topic, and same_creator pairwise accuracy."""
    valid = comp_true_a != comp_true_b
    correct = (comp_pred_a > comp_pred_b) == (comp_true_a > comp_true_b)
    metrics: dict[str, float] = {}
    metrics["pairwise_overall"] = (
        float(np.mean(correct[valid])) if np.any(valid) else 0.0
    )
    metrics["n_pairs_valid"] = int(np.sum(valid))

    if pair_types is not None:
        pt = np.asarray(pair_types).astype(str)
        for group in ("same_topic", "cross_topic", "same_creator"):
            mask = valid & (pt == group)
            if np.any(mask):
                metrics[f"pairwise_{group}"] = float(np.mean(correct[mask]))
                metrics[f"n_{group}"] = int(np.sum(mask))
        # Also report non-cross-topic combined if same_creator is separate
        same_mask = valid & np.isin(pt, ["same_topic", "same_creator"])
        if np.any(same_mask) and "pairwise_same_topic" not in metrics:
            metrics["pairwise_same_topic"] = float(np.mean(correct[same_mask]))
    return metrics


def save_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
