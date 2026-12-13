"""Model A: LightGBM 5-Head + LambdaRank & BGE+Features PyTorch 5-Head Pairwise MLP.

Trains strictly on clean_transcript-derived BGE embeddings and features.py text features.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Allow running directly as `python src/train_baseline_lgbm.py`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    DEFAULT_COMPOSITE_WEIGHTS,
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    compute_pairwise_metrics,
    compute_spearman_metrics,
    map_pair_indices_to_positions,
    save_json,
)
from features import (
    FEATURE_NAMES,
    apply_standardizer,
    extract_features_matrix,
    fit_standardizer,
)


class BGEPairwiseMLP(nn.Module):
    """5-head MLP over [BGE-small embedding, standardized text features]."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, len(HEAD_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


def evaluate_predictions(
    name: str,
    scripts_df: pd.DataFrame,
    split_mask: np.ndarray,
    head_preds_all: np.ndarray,
    comp_preds_all: np.ndarray,
    pairs_df: pd.DataFrame,
) -> dict[str, float]:
    y_true_split = scripts_df.loc[split_mask, list(TARGET_COLS)].to_numpy(dtype=np.float32)
    comp_true_split = (
        scripts_df.loc[split_mask, "y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(y_true_split)
    )
    spearman = compute_spearman_metrics(
        y_true_split,
        head_preds_all[split_mask],
        comp_true_split,
        comp_preds_all[split_mask],
    )

    pos_a, pos_b = map_pair_indices_to_positions(scripts_df, pairs_df)
    y_comp_all = (
        scripts_df["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32))
    )
    pair_types = (
        pairs_df["pair_type"].to_numpy() if "pair_type" in pairs_df.columns else None
    )
    pw = compute_pairwise_metrics(
        y_comp_all[pos_a],
        y_comp_all[pos_b],
        comp_preds_all[pos_a],
        comp_preds_all[pos_b],
        pair_types=pair_types,
    )
    return {"model": name, **pw, **spearman}


def train_lgbm_models(
    x_all: np.ndarray,
    scripts_df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    pairs_train: pd.DataFrame,
    pairs_val: pd.DataFrame,
    out_dir: Path,
    max_ranker_pairs: int = 80000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train 5 LightGBM regressors + 1 LightGBM LambdaRanker on pair groups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train = x_all[train_mask]
    x_val = x_all[val_mask]

    head_preds_all = np.zeros((len(scripts_df), len(HEAD_NAMES)), dtype=np.float32)
    for i, (head, col) in enumerate(zip(HEAD_NAMES, TARGET_COLS)):
        y_tr = scripts_df.loc[train_mask, col].to_numpy(dtype=np.float32)
        y_va = scripts_df.loc[val_mask, col].to_numpy(dtype=np.float32)
        reg = lgb.LGBMRegressor(
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed + i,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            x_train,
            y_tr,
            eval_set=[(x_val, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        reg.booster_.save_model(str(out_dir / f"lgbm_head_{head}.txt"))
        head_preds_all[:, i] = np.clip(reg.predict(x_all), 0.0, 1.0).astype(np.float32)

    # LambdaRanker on pair groups (query size = 2 per pair)
    pos_a_tr, pos_b_tr = map_pair_indices_to_positions(scripts_df, pairs_train)
    pos_a_va, pos_b_va = map_pair_indices_to_positions(scripts_df, pairs_val)
    y_comp_all = (
        scripts_df["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32))
    )

    if len(pos_a_tr) > max_ranker_pairs:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(pos_a_tr), size=max_ranker_pairs, replace=False)
        pos_a_tr = pos_a_tr[keep]
        pos_b_tr = pos_b_tr[keep]

    def _build_ranker_arrays(pa: np.ndarray, pb: np.ndarray):
        n = len(pa)
        x_pair = np.empty((2 * n, x_all.shape[1]), dtype=np.float32)
        x_pair[0::2] = x_all[pa]
        x_pair[1::2] = x_all[pb]
        ya = y_comp_all[pa]
        yb = y_comp_all[pb]
        y_lbl = np.zeros(2 * n, dtype=np.int32)
        y_lbl[0::2] = (ya > yb).astype(np.int32)
        y_lbl[1::2] = (yb > ya).astype(np.int32)
        groups = np.full(n, 2, dtype=np.int32)
        return x_pair, y_lbl, groups

    x_rk_tr, y_rk_tr, g_tr = _build_ranker_arrays(pos_a_tr, pos_b_tr)
    x_rk_va, y_rk_va, g_va = _build_ranker_arrays(pos_a_va, pos_b_va)

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed + 99,
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        x_rk_tr,
        y_rk_tr,
        group=g_tr,
        eval_set=[(x_rk_va, y_rk_va)],
        eval_group=[g_va],
        eval_at=[1],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    ranker.booster_.save_model(str(out_dir / "lgbm_lambdarank.txt"))
    ranker_scores_all = ranker.predict(x_all).astype(np.float32)

    comp_reg_all = compute_composite_np(head_preds_all)
    return head_preds_all, comp_reg_all, ranker_scores_all


def train_bge_mlp(
    x_all: np.ndarray,
    scripts_df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    pairs_train: pd.DataFrame,
    pairs_val: pd.DataFrame,
    out_dir: Path,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 5-head Pairwise MLP over BGE embeddings + standardized features."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_targets_all = scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp_all = (
        scripts_df["y_composite"].to_numpy(dtype=np.float32)
        if "y_composite" in scripts_df.columns
        else compute_composite_np(y_targets_all)
    )

    pos_a_tr, pos_b_tr = map_pair_indices_to_positions(scripts_df, pairs_train)
    train_ds = TensorDataset(
        torch.from_numpy(pos_a_tr),
        torch.from_numpy(pos_b_tr),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    x_tensor = torch.from_numpy(x_all).to(device)
    y_tensor = torch.from_numpy(y_targets_all).to(device)
    comp_tensor = torch.from_numpy(y_comp_all).to(device)

    model = BGEPairwiseMLP(in_dim=x_all.shape[1], hidden_dim=256, dropout=0.2).to(device)
    criterion = MultiHeadHybridLoss(
        pairwise_weight=0.6,
        reg_weight=0.4,
        head_weights=DEFAULT_COMPOSITE_WEIGHTS,
        bt_temperature=0.25,
        smooth_l1_beta=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_pw = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for idx_a, idx_b in train_loader:
            idx_a = idx_a.to(device)
            idx_b = idx_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_a = model(x_tensor[idx_a])
            pred_b = model(x_tensor[idx_b])
            loss, _ = criterion(
                pred_a,
                pred_b,
                y_tensor[idx_a],
                y_tensor[idx_b],
                comp_tensor[idx_a],
                comp_tensor[idx_b],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds_all = []
            for start in range(0, len(x_tensor), 2048):
                preds_all.append(model(x_tensor[start : start + 2048]).cpu().numpy())
            head_preds = np.vstack(preds_all)
            comp_preds = compute_composite_np(head_preds)

        val_metrics = evaluate_predictions(
            "model_a_bge_mlp", scripts_df, val_mask, head_preds, comp_preds, pairs_val
        )
        # Monitor same_topic if available, else overall
        score = val_metrics.get("pairwise_same_topic", val_metrics["pairwise_overall"])
        print(
            f"[BGE-MLP] epoch={epoch:02d}/{epochs} loss={total_loss / max(1, n_batches):.4f} "
            f"val_pw_overall={val_metrics['pairwise_overall']:.4f} "
            f"val_pw_same={val_metrics.get('pairwise_same_topic', 0.0):.4f} "
            f"val_spearman={val_metrics['spearman_composite']:.4f}"
        )
        if score > best_val_pw:
            best_val_pw = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds_all = []
        for start in range(0, len(x_tensor), 2048):
            preds_all.append(model(x_tensor[start : start + 2048]).cpu().numpy())
        best_head_preds = np.vstack(preds_all)
        best_comp_preds = compute_composite_np(best_head_preds)

    torch.save(
        {
            "state_dict": best_state,
            "in_dim": int(x_all.shape[1]),
            "hidden_dim": 256,
            "dropout": 0.2,
            "best_epoch": best_epoch,
            "head_names": list(HEAD_NAMES),
        },
        out_dir / "model.pt",
    )
    return best_head_preds, best_comp_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model A (LGBM + BGE-MLP).")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/home/cedricjoel2/virality-s1/data/processed"),
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path("/home/cedricjoel2/virality-s1/models"),
    )
    parser.add_argument("--mlp_epochs", type=int, default=12)
    parser.add_argument("--mlp_batch_size", type=int, default=256)
    parser.add_argument("--mlp_lr", type=float, default=1e-3)
    parser.add_argument("--max_ranker_pairs", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    scripts_df = pd.read_parquet(args.data_dir / "tiktok_scripts.parquet")
    emb = np.load(args.data_dir / "bge_small_embeddings.npy").astype(np.float32)
    pairs_train = pd.read_parquet(args.data_dir / "pairs_train.parquet")
    pairs_val = pd.read_parquet(args.data_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(args.data_dir / "pairs_test.parquet")

    assert len(scripts_df) == len(emb), f"Length mismatch: {len(scripts_df)} vs {len(emb)}"
    train_mask = (scripts_df["split"] == "train").to_numpy()
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()

    print(
        f"Loaded {len(scripts_df)} scripts (train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}), "
        f"emb shape={emb.shape}, pairs=(train:{len(pairs_train)}, val:{len(pairs_val)}, test:{len(pairs_test)})"
    )

    raw_feats = extract_features_matrix(scripts_df["clean_transcript"].tolist())
    std_stats = fit_standardizer(raw_feats[train_mask])
    std_feats = apply_standardizer(raw_feats, std_stats)
    x_all = np.hstack([emb, std_feats]).astype(np.float32)

    lgbm_dir = args.models_dir / "model_a_lgbm"
    mlp_dir = args.models_dir / "model_a_bge_mlp"
    lgbm_dir.mkdir(parents=True, exist_ok=True)
    mlp_dir.mkdir(parents=True, exist_ok=True)

    save_json(lgbm_dir / "feature_standardizer.json", std_stats)
    save_json(mlp_dir / "feature_standardizer.json", std_stats)

    # 1. LightGBM 5-Head Regressors + LambdaRanker
    lgbm_heads, lgbm_comp, lgbm_ranker = train_lgbm_models(
        x_all,
        scripts_df,
        train_mask,
        val_mask,
        pairs_train,
        pairs_val,
        lgbm_dir,
        max_ranker_pairs=args.max_ranker_pairs,
        seed=args.seed,
    )

    lgbm_val_reg = evaluate_predictions(
        "model_a_lgbm_reg", scripts_df, val_mask, lgbm_heads, lgbm_comp, pairs_val
    )
    lgbm_val_rk = evaluate_predictions(
        "model_a_lgbm_lambdarank", scripts_df, val_mask, lgbm_heads, lgbm_ranker, pairs_val
    )
    lgbm_test_reg = evaluate_predictions(
        "model_a_lgbm_reg", scripts_df, test_mask, lgbm_heads, lgbm_comp, pairs_test
    )
    lgbm_test_rk = evaluate_predictions(
        "model_a_lgbm_lambdarank", scripts_df, test_mask, lgbm_heads, lgbm_ranker, pairs_test
    )

    # Save val/test predictions for downstream ensemble calibration
    np.save(lgbm_dir / "val_head_preds.npy", lgbm_heads[val_mask])
    np.save(lgbm_dir / "val_ranker_preds.npy", lgbm_ranker[val_mask])
    np.save(lgbm_dir / "test_head_preds.npy", lgbm_heads[test_mask])
    np.save(lgbm_dir / "test_ranker_preds.npy", lgbm_ranker[test_mask])

    save_json(lgbm_dir / "metrics.json", {
        "val_reg": lgbm_val_reg,
        "val_lambdarank": lgbm_val_rk,
        "test_reg": lgbm_test_reg,
        "test_lambdarank": lgbm_test_rk,
        "feature_count": int(x_all.shape[1]),
        "text_feature_names": list(FEATURE_NAMES),
    })

    # 2. BGE + Features PyTorch 5-Head Pairwise MLP
    mlp_heads, mlp_comp = train_bge_mlp(
        x_all,
        scripts_df,
        train_mask,
        val_mask,
        pairs_train,
        pairs_val,
        mlp_dir,
        epochs=args.mlp_epochs,
        batch_size=args.mlp_batch_size,
        lr=args.mlp_lr,
        seed=args.seed,
    )
    mlp_val = evaluate_predictions(
        "model_a_bge_mlp", scripts_df, val_mask, mlp_heads, mlp_comp, pairs_val
    )
    mlp_test = evaluate_predictions(
        "model_a_bge_mlp", scripts_df, test_mask, mlp_heads, mlp_comp, pairs_test
    )

    np.save(mlp_dir / "val_head_preds.npy", mlp_heads[val_mask])
    np.save(mlp_dir / "test_head_preds.npy", mlp_heads[test_mask])
    save_json(mlp_dir / "metrics.json", {
        "val": mlp_val,
        "test": mlp_test,
        "elapsed_sec": round(time.time() - t0, 2),
    })

    print("\n=== Model A Validation Summary ===")
    for m in (lgbm_val_reg, lgbm_val_rk, mlp_val):
        print(m)
    print("\n=== Model A Test Summary ===")
    for m in (lgbm_test_reg, lgbm_test_rk, mlp_test):
        print(m)


if __name__ == "__main__":
    main()
