#!/usr/bin/env python3
"""Suite 1: Confounder-Controlled Validation, Temporal Zero-Leakage, YouTube Transfer & Calibration.

Runs on Dell GPU/CPU using /home/cedricjoel2/virality-s1/.venv/bin/python.
Produces:
  - confounder_control.csv & .json
  - youtube_channel_eval.csv & .json
  - calibration_reliability.csv & .json
And caches BGE embeddings & per-model predictions on Dell under data/eval/ and models/eval_cache/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    DEFAULT_COMPOSITE_WEIGHTS,
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    load_json,
    map_pair_indices_to_positions,
    save_json,
)
from features import (
    FEATURE_NAMES,
    apply_standardizer,
    extract_features_matrix,
    fit_standardizer,
)
from train_baseline_lgbm import BGEPairwiseMLP, train_bge_mlp, train_lgbm_models
from train_neural_ranker import (
    LengthBucketBatchSampler,
    NeuralMultiHeadRanker,
    ScriptPairDataset,
    _save_checkpoint,
    predict_scripts,
    sample_balanced_pairs,
)

MODEL_ORDER = [
    "baseline_random",
    "baseline_wordcount_only",
    "baseline_naive_raw_views_lgbm",
    "model_rate_normalized_lgbm",
    "model_pairwise_mlp",
    "model_pairwise_transformer",
    "model_calibrated_ensemble",
]


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return 0.0
    r, _ = spearmanr(x[mask], y[mask])
    return float(0.0 if np.isnan(r) else r)


def safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return 0.0
    r, _ = kendalltau(x[mask], y[mask])
    return float(0.0 if np.isnan(r) else r)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_temperature_scaler(diffs: np.ndarray, labels: np.ndarray) -> float:
    """Fit single positive temperature scale a > 0 minimizing binary cross-entropy of sigmoid(a * diffs)."""
    diffs64 = diffs.astype(np.float64)
    y64 = labels.astype(np.float64)

    def _nll(log_a: np.ndarray) -> float:
        a = math.exp(float(log_a[0]))
        z = np.clip(a * diffs64, -30.0, 30.0)
        bce = np.mean(np.logaddexp(0.0, z) - y64 * z)
        return float(bce + 1e-6 * (log_a[0] ** 2))

    # Reasonable init based on std of diffs
    std_d = float(max(1e-4, np.std(diffs64)))
    init_a = min(50.0, max(0.01, 1.0 / std_d))
    res = minimize(_nll, x0=np.array([math.log(init_a)]), method="BFGS")
    return float(math.exp(float(res.x[0])))


def fit_platt_scaler(diffs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling sigmoid(a * diffs + b) on val pairs."""
    diffs64 = diffs.astype(np.float64)
    y64 = labels.astype(np.float64)
    std_d = float(max(1e-4, np.std(diffs64)))
    init_a = min(50.0, max(0.01, 1.0 / std_d))

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * diffs64 + b, -30.0, 30.0)
        bce = np.mean(np.logaddexp(0.0, z) - y64 * z)
        return float(bce + 1e-6 * (a * a + b * b))

    res = minimize(_nll, x0=np.array([init_a, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def compute_brier_and_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute Brier score, 10-bin ECE, and per-bin reliability table."""
    probs = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    labels = labels.astype(np.float64)
    brier = float(np.mean((probs - labels) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(probs[mask]))
            emp = float(np.mean(labels[mask]))
            gap = abs(mean_p - emp)
            ece += (cnt / max(1, n)) * gap
        else:
            mean_p = float((lo + hi) * 0.5)
            emp = float("nan")
            gap = float("nan")
        bins_out.append(
            {
                "bin_idx": i,
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_pred_prob": None if np.isnan(mean_p) else round(mean_p, 6),
                "empirical_win_rate": None if np.isnan(emp) else round(emp, 6),
                "abs_gap": None if np.isnan(gap) else round(gap, 6),
            }
        )
    return brier, float(ece), bins_out


def train_wordcount_baseline(
    raw_feats_all: np.ndarray,
    y_comp_all: np.ndarray,
    train_mask: np.ndarray,
) -> np.ndarray:
    """Fit Ridge on length/word-count features only (indices 0,1,3,4 of FEATURE_NAMES)."""
    # 0=word_count, 1=log1p_word_count, 3=est_duration_sec, 4=in_est_30_120s
    idx = [0, 1, 3, 4]
    x_len = raw_feats_all[:, idx].astype(np.float64)
    mu = x_len[train_mask].mean(axis=0)
    sd = np.where(x_len[train_mask].std(axis=0) < 1e-6, 1.0, x_len[train_mask].std(axis=0))
    x_norm = (x_len - mu) / sd
    reg = Ridge(alpha=10.0)
    reg.fit(x_norm[train_mask], y_comp_all[train_mask])
    return reg.predict(x_norm).astype(np.float32)


def train_naive_raw_views_lgbm(
    x_all: np.ndarray,
    play_count_all: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Train LightGBM MSE regression directly on log10(play_count) with NO rate normalization."""
    y_log_views = np.log10(np.maximum(play_count_all, 1.0)).astype(np.float32)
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
        random_state=seed + 777,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(
        x_all[train_mask],
        y_log_views[train_mask],
        eval_set=[(x_all[val_mask], y_log_views[val_mask])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return reg


def load_saved_main_models(
    models_dir: Path,
    scripts_df: pd.DataFrame,
    emb: np.ndarray,
    raw_feats: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Load Wave-1 saved models and compute full 6412-row predictions cleanly."""
    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"
    trans_dir = models_dir / "model_b_transformer"
    ens_cfg = load_json(models_dir / "ensemble_config.json")

    std_stats = load_json(lgbm_dir / "feature_standardizer.json")
    std_feats = apply_standardizer(raw_feats, std_stats)
    x_all = np.hstack([emb, std_feats]).astype(np.float32)

    # 1. LGBM 5-head + LambdaRank
    lgbm_heads = np.zeros((len(scripts_df), len(HEAD_NAMES)), dtype=np.float32)
    lgbm_boosters = {}
    for i, h in enumerate(HEAD_NAMES):
        b = lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt"))
        lgbm_boosters[h] = b
        lgbm_heads[:, i] = np.clip(b.predict(x_all), 0.0, 1.0).astype(np.float32)
    lgbm_comp = compute_composite_np(lgbm_heads)

    rk_booster = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt"))
    rk_raw = rk_booster.predict(x_all).astype(np.float32)
    rk_stats = ens_cfg["lgbm_ranker_norm"]
    rk_norm = sigmoid((rk_raw - float(rk_stats["mean"])) / max(1e-6, float(rk_stats["std"]))).astype(np.float32)

    # 2. BGE-MLP
    mlp_ckpt = torch.load(mlp_dir / "model.pt", map_location=device, weights_only=True)
    mlp = BGEPairwiseMLP(
        in_dim=mlp_ckpt["in_dim"],
        hidden_dim=mlp_ckpt["hidden_dim"],
        dropout=mlp_ckpt["dropout"],
    ).to(device)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()
    with torch.no_grad():
        mlp_heads = mlp(torch.from_numpy(x_all).to(device)).cpu().numpy().astype(np.float32)
    mlp_comp = compute_composite_np(mlp_heads)

    # 3. Transformer (distilroberta-base)
    tr_ckpt = torch.load(trans_dir / "head_and_meta.pt", map_location=device, weights_only=True)
    tr_std_stats = load_json(trans_dir / "feature_standardizer.json")
    tr_std_feats = apply_standardizer(raw_feats, tr_std_stats)
    enc_dir = trans_dir / "encoder"
    tok = AutoTokenizer.from_pretrained(str(enc_dir))
    tr_model = NeuralMultiHeadRanker(
        model_name=str(enc_dir),
        num_text_features=tr_ckpt["num_text_features"],
        hidden_proj=tr_ckpt["hidden_proj"],
        dropout=0.0,
        gradient_checkpointing=False,
    ).to(device=device, dtype=torch.float32)
    tr_model.head.load_state_dict(tr_ckpt["head_state_dict"])
    tr_model.eval()
    texts = scripts_df["clean_transcript"].astype(str).tolist()
    tr_heads = predict_scripts(
        tr_model,
        tok,
        texts,
        tr_std_feats,
        device,
        max_length=int(tr_ckpt.get("max_length", 320)),
        batch_size=32,
    )
    tr_comp = compute_composite_np(tr_heads)

    # Verify against saved val/test predictions
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()
    saved_tr_test = np.load(trans_dir / "test_head_preds.npy")
    max_diff = float(np.max(np.abs(tr_heads[test_mask] - saved_tr_test)))
    print(f"[Verify] Transformer test_head_preds max_abs_diff={max_diff:.6f}")

    # 4. Ensemble composite & blended heads
    mw = ens_cfg["model_weights"]
    hb = ens_cfg["head_blend_weights"]
    ens_heads = (
        hb["lgbm_reg"] * lgbm_heads + hb["bge_mlp"] * mlp_heads + hb["transformer"] * tr_heads
    ).astype(np.float32)
    ens_comp = (
        mw["lgbm_reg"] * lgbm_comp
        + mw["lgbm_ranker"] * rk_norm
        + mw["bge_mlp"] * mlp_comp
        + mw["transformer"] * tr_comp
    ).astype(np.float32)

    return {
        "x_all": x_all,
        "std_stats": std_stats,
        "ens_cfg": ens_cfg,
        "lgbm_boosters": lgbm_boosters,
        "rk_booster": rk_booster,
        "mlp": mlp,
        "tr_model": tr_model,
        "tr_tok": tok,
        "tr_max_len": int(tr_ckpt.get("max_length", 320)),
        "tr_std_stats": tr_std_stats,
        "preds": {
            "model_rate_normalized_lgbm": (lgbm_heads, lgbm_comp),
            "model_pairwise_mlp": (mlp_heads, mlp_comp),
            "model_pairwise_transformer": (tr_heads, tr_comp),
            "model_calibrated_ensemble": (ens_heads, ens_comp),
        },
        "rk_norm": rk_norm,
    }


def train_temporal_models(
    temporal_df: pd.DataFrame,
    tiktok_df: pd.DataFrame,
    emb_all: np.ndarray,
    raw_feats_all: np.ndarray,
    pairs_tr: pd.DataFrame,
    pairs_va: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Train strictly zero-leakage temporal models on temporal_split == 'train' ONLY."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Align temporal_df rows to global row_idx
    row_idx = temporal_df["row_idx"].to_numpy(dtype=np.int64)
    emb_t = emb_all[row_idx]
    raw_t = raw_feats_all[row_idx]
    play_count_t = tiktok_df.set_index("row_idx").loc[row_idx, "play_count"].to_numpy(dtype=np.float32)

    tr_mask = (temporal_df["temporal_split"] == "train").to_numpy()
    va_mask = (temporal_df["temporal_split"] == "val").to_numpy()

    std_stats = fit_standardizer(raw_t[tr_mask])
    std_t = apply_standardizer(raw_t, std_stats)
    x_t = np.hstack([emb_t, std_t]).astype(np.float32)

    y_comp_t = temporal_df["y_composite"].to_numpy(dtype=np.float32)

    # 1. Wordcount baseline
    wc_comp = train_wordcount_baseline(raw_t, y_comp_t, tr_mask)

    # 2. Naive raw views LGBM
    naive_reg = train_naive_raw_views_lgbm(x_t, play_count_t, tr_mask, va_mask, seed=seed)
    naive_comp = naive_reg.predict(x_t).astype(np.float32)

    # 3. Rate-normalized LGBM + LambdaRank
    lgbm_dir = out_dir / "model_a_lgbm"
    lgbm_heads, lgbm_comp, rk_raw = train_lgbm_models(
        x_t, temporal_df, tr_mask, va_mask, pairs_tr, pairs_va, lgbm_dir, max_ranker_pairs=80000, seed=seed
    )

    # 4. Pairwise BGE-MLP
    mlp_dir = out_dir / "model_a_bge_mlp"
    mlp_heads, mlp_comp = train_bge_mlp(
        x_t, temporal_df, tr_mask, va_mask, pairs_tr, pairs_va, mlp_dir, epochs=12, batch_size=256, lr=1e-3, seed=seed
    )

    # 5. Pairwise Transformer (distilroberta-base, 1 epoch on 15,000 balanced pairs from pairs_temporal_train)
    trans_dir = out_dir / "model_b_transformer"
    trans_ckpt_path = trans_dir / "head_and_meta.pt"
    texts_t = temporal_df["clean_transcript"].astype(str).tolist()
    if trans_ckpt_path.exists():
        print("[Temporal Transformer] Loading cached temporal transformer checkpoint...")
        ckpt = torch.load(trans_ckpt_path, map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(str(trans_dir / "encoder"))
        tr_model = NeuralMultiHeadRanker(
            model_name=str(trans_dir / "encoder"),
            num_text_features=len(FEATURE_NAMES),
            hidden_proj=256,
            dropout=0.0,
            gradient_checkpointing=False,
        ).to(device=device, dtype=torch.float32)
        tr_model.head.load_state_dict(ckpt["head_state_dict"])
        tr_heads = predict_scripts(tr_model, tok, texts_t, std_t, device, max_length=320, batch_size=32)
    else:
        print("[Temporal Transformer] Training fresh zero-leakage distilroberta-base on temporal_train (15,000 pairs, 1 epoch)...")
        torch.manual_seed(seed)
        np.random.seed(seed)
        pairs_sub = sample_balanced_pairs(pairs_tr, 15000, seed)
        pa, pb = map_pair_indices_to_positions(temporal_df, pairs_sub)
        ds = ScriptPairDataset(pa, pb)
        tok = AutoTokenizer.from_pretrained("distilroberta-base")
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        pretok = tok(texts_t, padding=False, truncation=True, max_length=320)["input_ids"]
        seq_lens = np.asarray([len(x) for x in pretok], dtype=np.int32)
        pair_max_lens = np.maximum(seq_lens[pa], seq_lens[pb])

        def _collate(batch):
            ia = [b[0] for b in batch]
            ib = [b[1] for b in batch]
            all_i = ia + ib
            max_l = max(len(pretok[i]) for i in all_i)
            ids = torch.full((len(all_i), max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((len(all_i), max_l), dtype=torch.long)
            for r, idx in enumerate(all_i):
                toks = pretok[idx]
                ids[r, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                mask[r, : len(toks)] = 1
            return np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64), ids, mask

        loader = DataLoader(
            ds,
            batch_sampler=LengthBucketBatchSampler(pair_max_lens, batch_size=4, seed=seed),
            collate_fn=_collate,
        )
        tr_model = NeuralMultiHeadRanker(
            model_name="distilroberta-base",
            num_text_features=len(FEATURE_NAMES),
            hidden_proj=256,
            dropout=0.15,
            gradient_checkpointing=True,
        ).to(device=device, dtype=torch.float32)
        criterion = MultiHeadHybridLoss(
            pairwise_weight=0.6, reg_weight=0.4, head_weights=DEFAULT_COMPOSITE_WEIGHTS, bt_temperature=0.25, smooth_l1_beta=0.1
        ).to(device)
        opt = torch.optim.AdamW(
            [{"params": tr_model.encoder.parameters(), "lr": 2e-5}, {"params": tr_model.head.parameters(), "lr": 2e-4}],
            weight_decay=0.01,
        )
        grad_accum = 8
        total_opt = max(1, math.ceil(len(loader) / grad_accum))
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.08 * total_opt)), num_training_steps=total_opt)
        y_targets = temporal_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)

        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        micro = 0
        opt_step = 0
        tr_model.train()
        for ia, ib, ids, mask in loader:
            micro += 1
            bsz = len(ia)
            ids, mask = ids.to(device), mask.to(device)
            bf = torch.from_numpy(np.concatenate([std_t[ia], std_t[ib]], axis=0)).to(device)
            preds = tr_model(input_ids=ids, attention_mask=mask, text_features=bf)
            loss, _ = criterion(
                preds[:bsz], preds[bsz:],
                torch.from_numpy(y_targets[ia]).to(device),
                torch.from_numpy(y_targets[ib]).to(device),
                torch.from_numpy(y_comp_t[ia]).to(device),
                torch.from_numpy(y_comp_t[ib]).to(device),
            )
            (loss / grad_accum).backward()
            if micro % grad_accum == 0 or micro == len(loader):
                torch.nn.utils.clip_grad_norm_(tr_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0:
                    print(f"[Temporal Transformer] opt_step={opt_step}/{total_opt} elapsed={time.time()-t0:.1f}s")
        _save_checkpoint(tr_model, tok, trans_dir, "distilroberta-base", 320, {"note": "temporal_train_15k_1ep"})
        tr_heads = predict_scripts(tr_model, tok, texts_t, std_t, device, max_length=320, batch_size=32)
        print(f"[Temporal Transformer] Finished in {time.time()-t0:.1f}s")
    tr_comp = compute_composite_np(tr_heads)

    # 6. Fit temporal ensemble weights on pairs_temporal_val ONLY
    rk_mean = float(np.mean(rk_raw[va_mask]))
    rk_std = float(max(1e-6, np.std(rk_raw[va_mask])))
    rk_norm = sigmoid((rk_raw - rk_mean) / rk_std).astype(np.float32)

    pa_v, pb_v = map_pair_indices_to_positions(temporal_df, pairs_va)
    ya_v, yb_v = y_comp_t[pa_v], y_comp_t[pb_v]
    valid_v = ya_v != yb_v
    target_v = (ya_v[valid_v] > yb_v[valid_v]).astype(np.float64)

    comp_map = {
        "lgbm_reg": lgbm_comp,
        "lgbm_ranker": rk_norm,
        "bge_mlp": mlp_comp,
        "transformer": tr_comp,
    }
    names = ["lgbm_reg", "lgbm_ranker", "bge_mlp", "transformer"]
    diffs_v = np.stack([comp_map[n][pa_v[valid_v]] - comp_map[n][pb_v[valid_v]] for n in names], axis=1).astype(np.float64)

    def _ens_loss(logits_w: np.ndarray) -> float:
        w_raw = np.exp(logits_w[:4] - np.max(logits_w[:4]))
        w = w_raw / np.sum(w_raw)
        alpha = np.exp(logits_w[4])
        z = np.clip(alpha * (diffs_v @ w), -20.0, 20.0)
        return float(np.mean(np.logaddexp(0.0, z) - target_v * z) + 1e-3 * np.sum((w - 0.25) ** 2))

    res = minimize(_ens_loss, x0=np.array([0.0, 0.0, 0.0, 0.5, 1.5]), method="BFGS")
    w_raw = np.exp(res.x[:4] - np.max(res.x[:4]))
    w_opt = w_raw / np.sum(w_raw)
    mw = {n: float(v) for n, v in zip(names, w_opt)}
    h_sum = mw["lgbm_reg"] + mw["bge_mlp"] + mw["transformer"]
    hb = {
        "lgbm_reg": mw["lgbm_reg"] / h_sum,
        "bge_mlp": mw["bge_mlp"] / h_sum,
        "transformer": mw["transformer"] / h_sum,
    }
    ens_heads = (hb["lgbm_reg"] * lgbm_heads + hb["bge_mlp"] * mlp_heads + hb["transformer"] * tr_heads).astype(np.float32)
    ens_comp = sum(mw[n] * comp_map[n] for n in names).astype(np.float32)

    save_json(out_dir / "temporal_ensemble_config.json", {"model_weights": mw, "head_blend_weights": hb})
    return {
        "baseline_wordcount_only": (None, wc_comp),
        "baseline_naive_raw_views_lgbm": (None, naive_comp),
        "model_rate_normalized_lgbm": (lgbm_heads, lgbm_comp),
        "model_pairwise_mlp": (mlp_heads, mlp_comp),
        "model_pairwise_transformer": (tr_heads, tr_comp),
        "model_calibrated_ensemble": (ens_heads, ens_comp),
    }


def evaluate_pair_benchmark(
    model_name: str,
    scripts_df: pd.DataFrame,
    split_mask: np.ndarray,
    head_preds: np.ndarray | None,
    comp_preds: np.ndarray,
    pairs_val: pd.DataFrame,
    pairs_test: pd.DataFrame,
    pairs_within_creator: pd.DataFrame | None = None,
    is_random: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one model on a pair benchmark with val-fit calibration."""
    if is_random:
        row = {
            "model": model_name,
            "n_pairs_test": int(len(pairs_test)),
            "pairwise_overall": 0.5000,
            "pairwise_same_topic": 0.5000,
            "pairwise_cross_topic": 0.5000,
            "pairwise_same_creator": 0.5000,
            "pairwise_within_creator": 0.5000 if pairs_within_creator is not None else None,
            "pairwise_within_creator_test_only": 0.5000 if pairs_within_creator is not None else None,
            "pairwise_gap_ge_030": 0.5000,
            "pairwise_30s_120s": 0.5000,
            "brier_pre_cal": 0.2500,
            "ece_pre_cal": 0.0000,
            "brier_post_temp": 0.2500,
            "ece_post_temp": 0.0000,
            "brier_post_platt": 0.2500,
            "ece_post_platt": 0.0000,
            "temp_scale_a": 1.0,
            "platt_a": 1.0,
            "platt_b": 0.0,
            "spearman_composite": 0.0,
            "kendall_composite": 0.0,
        }
        for h in HEAD_NAMES:
            row[f"spearman_{h}"] = 0.0
            row[f"kendall_{h}"] = 0.0
        return row, []

    y_comp_all = scripts_df["y_composite"].to_numpy(dtype=np.float32)

    # Fit Temperature & Platt scaling on pairs_val ONLY
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    valid_v = y_comp_all[pa_v] != y_comp_all[pb_v]
    diffs_v = comp_preds[pa_v[valid_v]] - comp_preds[pb_v[valid_v]]
    labels_v = (y_comp_all[pa_v[valid_v]] > y_comp_all[pb_v[valid_v]]).astype(np.float64)
    temp_a = fit_temperature_scaler(diffs_v, labels_v)
    platt_a, platt_b = fit_platt_scaler(diffs_v, labels_v)

    # Evaluate on pairs_test
    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    valid_t = y_comp_all[pa_t] != y_comp_all[pb_t]
    diffs_t = comp_preds[pa_t] - comp_preds[pb_t]
    labels_t = (y_comp_all[pa_t] > y_comp_all[pb_t]).astype(np.float64)
    correct_t = (diffs_t > 0) == (y_comp_all[pa_t] > y_comp_all[pb_t])

    pt_t = pairs_test["pair_type"].to_numpy().astype(str) if "pair_type" in pairs_test.columns else None
    gap_t = pairs_test["gap"].to_numpy(dtype=np.float32) if "gap" in pairs_test.columns else np.abs(y_comp_all[pa_t] - y_comp_all[pb_t])
    dur_ok_t = (
        (pairs_test["in_target_30_120s_a"].to_numpy(dtype=bool) & pairs_test["in_target_30_120s_b"].to_numpy(dtype=bool))
        if "in_target_30_120s_a" in pairs_test.columns
        else scripts_df["in_target_30_120s"].to_numpy(dtype=bool)[pa_t] & scripts_df["in_target_30_120s"].to_numpy(dtype=bool)[pb_t]
    )

    def _acc(m: np.ndarray) -> float | None:
        m_v = m & valid_t
        return float(np.mean(correct_t[m_v])) if np.any(m_v) else None

    probs_pre = sigmoid(diffs_t[valid_t])
    probs_temp = sigmoid(temp_a * diffs_t[valid_t])
    probs_platt = sigmoid(platt_a * diffs_t[valid_t] + platt_b)

    brier_pre, ece_pre, bins_pre = compute_brier_and_ece(probs_pre, labels_t[valid_t])
    brier_temp, ece_temp, bins_temp = compute_brier_and_ece(probs_temp, labels_t[valid_t])
    brier_platt, ece_platt, bins_platt = compute_brier_and_ece(probs_platt, labels_t[valid_t])

    # Within-creator benchmark
    wc_acc = None
    wc_test_only_acc = None
    if pairs_within_creator is not None and len(pairs_within_creator) > 0:
        pa_w, pb_w = map_pair_indices_to_positions(scripts_df, pairs_within_creator)
        valid_w = y_comp_all[pa_w] != y_comp_all[pb_w]
        corr_w = (comp_preds[pa_w] > comp_preds[pb_w]) == (y_comp_all[pa_w] > y_comp_all[pb_w])
        wc_acc = float(np.mean(corr_w[valid_w])) if np.any(valid_w) else None
        if "source_split" in pairs_within_creator.columns:
            m_to = valid_w & (pairs_within_creator["source_split"].to_numpy().astype(str) == "test")
            wc_test_only_acc = float(np.mean(corr_w[m_to])) if np.any(m_to) else None

    # Per-script Spearman and Kendall on split_mask
    y_comp_split = y_comp_all[split_mask]
    comp_pred_split = comp_preds[split_mask]

    row: dict[str, Any] = {
        "model": model_name,
        "n_pairs_test": int(np.sum(valid_t)),
        "pairwise_overall": _acc(np.ones(len(pairs_test), dtype=bool)),
        "pairwise_same_topic": _acc(pt_t == "same_topic") if pt_t is not None else None,
        "pairwise_cross_topic": _acc(pt_t == "cross_topic") if pt_t is not None else None,
        "pairwise_same_creator": _acc(pt_t == "same_creator") if pt_t is not None else None,
        "pairwise_within_creator": wc_acc,
        "pairwise_within_creator_test_only": wc_test_only_acc,
        "pairwise_gap_ge_030": _acc(gap_t >= 0.30),
        "pairwise_30s_120s": _acc(dur_ok_t),
        "brier_pre_cal": round(brier_pre, 6),
        "ece_pre_cal": round(ece_pre, 6),
        "brier_post_temp": round(brier_temp, 6),
        "ece_post_temp": round(ece_temp, 6),
        "brier_post_platt": round(brier_platt, 6),
        "ece_post_platt": round(ece_platt, 6),
        "temp_scale_a": round(temp_a, 6),
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "spearman_composite": round(safe_spearman(y_comp_split, comp_pred_split), 6),
        "kendall_composite": round(safe_kendall(y_comp_split, comp_pred_split), 6),
    }

    if head_preds is not None:
        y_heads_split = scripts_df.loc[split_mask, list(TARGET_COLS)].to_numpy(dtype=np.float32)
        hp_split = head_preds[split_mask]
        for i, h in enumerate(HEAD_NAMES):
            row[f"spearman_{h}"] = round(safe_spearman(y_heads_split[:, i], hp_split[:, i]), 6)
            row[f"kendall_{h}"] = round(safe_kendall(y_heads_split[:, i], hp_split[:, i]), 6)
    else:
        for h in HEAD_NAMES:
            row[f"spearman_{h}"] = None
            row[f"kendall_{h}"] = None

    rel_bins: list[dict[str, Any]] = []
    for stage, b_score, ece_score, b_list in [
        ("pre_calibration", brier_pre, ece_pre, bins_pre),
        ("post_temperature", brier_temp, ece_temp, bins_temp),
        ("post_platt", brier_platt, ece_platt, bins_platt),
    ]:
        for b in b_list:
            rel_bins.append(
                {
                    "model": model_name,
                    "calibration_stage": stage,
                    "brier_score": round(b_score, 6),
                    "ece_10bin": round(ece_score, 6),
                    **b,
                }
            )

    return row, rel_bins


def score_external_texts(
    texts: list[str],
    bge_emb: np.ndarray,
    loaded: dict[str, Any],
    wc_reg_stats_df: tuple[np.ndarray, np.ndarray, np.ndarray],
    naive_reg: lgb.LGBMRegressor,
    device: torch.device,
) -> dict[str, tuple[np.ndarray | None, np.ndarray]]:
    """Score external scripts (YouTube channels / Cross-Niche Shorts) with all 7 models."""
    raw_feats = extract_features_matrix(texts)
    std_feats = apply_standardizer(raw_feats, loaded["std_stats"])
    x_all = np.hstack([bge_emb, std_feats]).astype(np.float32)

    # 1. Wordcount heuristic
    wc_idx = [0, 1, 3, 4]
    wc_mu, wc_sd, wc_model = wc_reg_stats_df
    x_wc = (raw_feats[:, wc_idx].astype(np.float64) - wc_mu) / wc_sd
    wc_comp = wc_model.predict(x_wc).astype(np.float32)

    # 2. Naive raw views
    naive_comp = naive_reg.predict(x_all).astype(np.float32)

    # 3. Rate-normalized LGBM
    lgbm_heads = np.zeros((len(texts), len(HEAD_NAMES)), dtype=np.float32)
    for i, h in enumerate(HEAD_NAMES):
        lgbm_heads[:, i] = np.clip(loaded["lgbm_boosters"][h].predict(x_all), 0.0, 1.0).astype(np.float32)
    lgbm_comp = compute_composite_np(lgbm_heads)

    rk_raw = loaded["rk_booster"].predict(x_all).astype(np.float32)
    rk_stats = loaded["ens_cfg"]["lgbm_ranker_norm"]
    rk_norm = sigmoid((rk_raw - float(rk_stats["mean"])) / max(1e-6, float(rk_stats["std"]))).astype(np.float32)

    # 4. Pairwise MLP
    with torch.no_grad():
        mlp_heads = loaded["mlp"](torch.from_numpy(x_all).to(device)).cpu().numpy().astype(np.float32)
    mlp_comp = compute_composite_np(mlp_heads)

    # 5. Pairwise Transformer
    tr_std_feats = apply_standardizer(raw_feats, loaded["tr_std_stats"])
    tr_heads = predict_scripts(
        loaded["tr_model"], loaded["tr_tok"], texts, tr_std_feats, device, max_length=loaded["tr_max_len"], batch_size=32
    )
    tr_comp = compute_composite_np(tr_heads)

    # 6. Calibrated Ensemble
    mw = loaded["ens_cfg"]["model_weights"]
    hb = loaded["ens_cfg"]["head_blend_weights"]
    ens_heads = (hb["lgbm_reg"] * lgbm_heads + hb["bge_mlp"] * mlp_heads + hb["transformer"] * tr_heads).astype(np.float32)
    ens_comp = (
        mw["lgbm_reg"] * lgbm_comp
        + mw["lgbm_ranker"] * rk_norm
        + mw["bge_mlp"] * mlp_comp
        + mw["transformer"] * tr_comp
    ).astype(np.float32)

    return {
        "baseline_wordcount_only": (None, wc_comp),
        "baseline_naive_raw_views_lgbm": (None, naive_comp),
        "model_rate_normalized_lgbm": (lgbm_heads, lgbm_comp),
        "model_pairwise_mlp": (mlp_heads, mlp_comp),
        "model_pairwise_transformer": (tr_heads, tr_comp),
        "model_calibrated_ensemble": (ens_heads, ens_comp),
    }


def eval_youtube_channels(
    yt_s: pd.DataFrame,
    yt_emb: np.ndarray,
    yt_preds: dict[str, tuple[np.ndarray | None, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate zero-shot transfer + 5-fold in-domain CV on Cedric's 89 scripted YouTube videos."""
    views = yt_s["views"].to_numpy(dtype=np.float64)
    outlier = yt_s["channel_outlier_x"].to_numpy(dtype=np.float64)
    channels = yt_s["channel_label"].to_numpy().astype(str)
    n = len(yt_s)

    # Build all unordered pairs (i < j)
    idx_i, idx_j = np.triu_indices(n, k=1)
    same_ch = channels[idx_i] == channels[idx_j]
    ch_joel = same_ch & (channels[idx_i] == "cedric_joel")
    ch_shorts = same_ch & (channels[idx_i] == "cedric_shorts")

    max_v = np.maximum(views[idx_i], views[idx_j])
    min_v = np.maximum(1.0, np.minimum(views[idx_i], views[idx_j]))
    view_ratio = max_v / min_v
    max_o = np.maximum(outlier[idx_i], outlier[idx_j])
    min_o = np.maximum(1e-6, np.minimum(outlier[idx_i], outlier[idx_j]))
    out_ratio = max_o / min_o
    valid_o = outlier[idx_i] != outlier[idx_j]

    target_cols_yt = [
        "views",
        "averageViewPercentage",
        "averageViewDuration",
        "comments",
        "shares",
        "likes",
        "subscribersGained",
        "channel_outlier_x",
    ]

    zero_shot_rows = []
    for m_name in MODEL_ORDER:
        if m_name == "baseline_random":
            row = {
                "model": m_name,
                "pw_within_channel_pooled": 0.5,
                "pw_cedric_joel": 0.5,
                "pw_cedric_shorts": 0.5,
                "pw_combined_all": 0.5,
                "pw_within_channel_ge_2x_views": 0.5,
                "pw_combined_ge_2x_views": 0.5,
                "pw_combined_ge_2x_outlier": 0.5,
            }
            for c in target_cols_yt:
                row[f"spearman_{c}"] = 0.0
            zero_shot_rows.append(row)
            continue

        _, comp = yt_preds[m_name]
        corr = (comp[idx_i] > comp[idx_j]) == (outlier[idx_i] > outlier[idx_j])

        def _pw(mask: np.ndarray) -> float | None:
            mv = mask & valid_o
            return round(float(np.mean(corr[mv])), 6) if np.any(mv) else None

        row = {
            "model": m_name,
            "pw_within_channel_pooled": _pw(same_ch),
            "pw_cedric_joel": _pw(ch_joel),
            "pw_cedric_shorts": _pw(ch_shorts),
            "pw_combined_all": _pw(np.ones(len(idx_i), dtype=bool)),
            "pw_within_channel_ge_2x_views": _pw(same_ch & (view_ratio >= 2.0)),
            "pw_combined_ge_2x_views": _pw(view_ratio >= 2.0),
            "pw_combined_ge_2x_outlier": _pw(out_ratio >= 2.0),
        }
        for c in target_cols_yt:
            vals = yt_s[c].to_numpy(dtype=np.float64)
            row[f"spearman_{c}"] = round(safe_spearman(vals, comp), 6)
        zero_shot_rows.append(row)

    # Top-8 & Bottom-8 table for calibrated ensemble
    ens_heads, ens_comp = yt_preds["model_calibrated_ensemble"]
    yt_table = yt_s.copy().reset_index(drop=True)
    yt_table["pred_composite"] = ens_comp
    for j, h in enumerate(HEAD_NAMES):
        yt_table[f"pred_{h}"] = ens_heads[:, j]
    yt_sorted = yt_table.sort_values("pred_composite", ascending=False).reset_index(drop=True)
    cols_keep = [
        "video_id", "channel_label", "title", "word_count", "duration_sec",
        "views", "channel_outlier_x", "averageViewPercentage", "averageViewDuration",
        "likes", "comments", "shares", "subscribersGained", "pred_composite",
        "pred_comment", "pred_share", "pred_save", "pred_like", "pred_reach",
    ]
    top8 = yt_sorted.head(8)[cols_keep].to_dict(orient="records")
    bottom8 = yt_sorted.tail(8)[cols_keep].to_dict(orient="records")

    # 5-fold in-domain CV on frozen BGE embeddings + text features
    raw_feats = extract_features_matrix(yt_s["transcript"].astype(str).tolist())
    # Stratify by channel_label + median split on outlier_x
    strat = np.array(
        [f"{c}_{int(o >= np.median(outlier[channels == c]))}" for c, o in zip(channels, outlier)]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = {}
    for target_name, y_vec in [
        ("channel_outlier_x", np.log1p(outlier)),
        ("log1p_views", np.log1p(views)),
        ("averageViewPercentage", yt_s["averageViewPercentage"].to_numpy(dtype=np.float64)),
        ("comment_rate", yt_s["comment_rate"].to_numpy(dtype=np.float64)),
        ("like_rate", yt_s["like_rate"].to_numpy(dtype=np.float64)),
    ]:
        valid_y = np.isfinite(y_vec)
        oof_bge = np.full(n, np.nan, dtype=np.float64)
        oof_bge_feat = np.full(n, np.nan, dtype=np.float64)
        for tr_idx, te_idx in skf.split(yt_emb, strat):
            tr_v = tr_idx[valid_y[tr_idx]]
            te_v = te_idx[valid_y[te_idx]]
            # BGE only Ridge
            r1 = Ridge(alpha=10.0)
            r1.fit(yt_emb[tr_v], y_vec[tr_v])
            oof_bge[te_v] = r1.predict(yt_emb[te_v])
            # BGE + standardized text features Ridge
            mu = raw_feats[tr_v].mean(axis=0)
            sd = np.where(raw_feats[tr_v].std(axis=0) < 1e-6, 1.0, raw_feats[tr_v].std(axis=0))
            x_tr = np.hstack([yt_emb[tr_v], (raw_feats[tr_v] - mu) / sd])
            x_te = np.hstack([yt_emb[te_v], (raw_feats[te_v] - mu) / sd])
            r2 = Ridge(alpha=25.0)
            r2.fit(x_tr, y_vec[tr_v])
            oof_bge_feat[te_v] = r2.predict(x_te)

        m_v = valid_y[idx_i] & valid_y[idx_j] & (y_vec[idx_i] != y_vec[idx_j])
        pw_bge = float(np.mean(((oof_bge[idx_i] > oof_bge[idx_j]) == (y_vec[idx_i] > y_vec[idx_j]))[m_v]))
        pw_bf = float(np.mean(((oof_bge_feat[idx_i] > oof_bge_feat[idx_j]) == (y_vec[idx_i] > y_vec[idx_j]))[m_v]))
        pw_bge_within = float(np.mean(((oof_bge[idx_i] > oof_bge[idx_j]) == (y_vec[idx_i] > y_vec[idx_j]))[m_v & same_ch]))
        pw_bf_within = float(np.mean(((oof_bge_feat[idx_i] > oof_bge_feat[idx_j]) == (y_vec[idx_i] > y_vec[idx_j]))[m_v & same_ch]))
        cv_results[target_name] = {
            "n_valid": int(valid_y.sum()),
            "bge_only_ridge_spearman": round(safe_spearman(y_vec, oof_bge), 6),
            "bge_only_ridge_pw_combined": round(pw_bge, 6),
            "bge_only_ridge_pw_within_channel": round(pw_bge_within, 6),
            "bge_plus_feat_ridge_spearman": round(safe_spearman(y_vec, oof_bge_feat), 6),
            "bge_plus_feat_ridge_pw_combined": round(pw_bf, 6),
            "bge_plus_feat_ridge_pw_within_channel": round(pw_bf_within, 6),
        }

    return {
        "n_scripted_videos": n,
        "n_with_avgViewPercentage": int(yt_s["averageViewPercentage"].notna().sum()),
        "channel_counts": yt_s["channel_label"].value_counts().to_dict(),
        "zero_shot_models": zero_shot_rows,
        "top_8_predicted": top8,
        "bottom_8_predicted": bottom8,
        "in_domain_5fold_cv": cv_results,
    }


def eval_youtube_cross_niche(
    cn_df: pd.DataFrame,
    cn_preds: dict[str, tuple[np.ndarray | None, np.ndarray]],
) -> list[dict[str, Any]]:
    """Evaluate zero-shot transfer on 211 unseen cross-niche YouTube Shorts."""
    outlier = cn_df["outlier_x"].to_numpy(dtype=np.float64)
    niches = cn_df["niche_tag"].to_numpy().astype(str)
    log_views = np.log10(np.maximum(cn_df["views"].to_numpy(dtype=np.float64), 1.0))
    comm_r = cn_df["comment_rate"].to_numpy(dtype=np.float64)
    like_r = cn_df["like_rate"].to_numpy(dtype=np.float64)

    n = len(cn_df)
    idx_i, idx_j = np.triu_indices(n, k=1)
    same_niche = niches[idx_i] == niches[idx_j]
    valid_o = outlier[idx_i] != outlier[idx_j]
    max_o = np.maximum(outlier[idx_i], outlier[idx_j])
    min_o = np.maximum(1e-9, np.minimum(outlier[idx_i], outlier[idx_j]))
    ge_3x = (max_o / min_o) >= 3.0

    rows = []
    for m_name in MODEL_ORDER:
        if m_name == "baseline_random":
            rows.append({
                "model": m_name,
                "n_shorts": n,
                "n_niches": int(cn_df["niche_tag"].nunique()),
                "pw_all_pairs": 0.5,
                "pw_ge_3x_outlier": 0.5,
                "pw_within_niche": 0.5,
                "pw_within_niche_ge_3x": 0.5,
                "spearman_outlier_x": 0.0,
                "spearman_comment_rate": 0.0,
                "spearman_like_rate": 0.0,
                "spearman_log10_views": 0.0,
            })
            continue
        _, comp = cn_preds[m_name]
        corr = (comp[idx_i] > comp[idx_j]) == (outlier[idx_i] > outlier[idx_j])

        def _pw(mask: np.ndarray) -> float | None:
            mv = mask & valid_o
            return round(float(np.mean(corr[mv])), 6) if np.any(mv) else None

        rows.append({
            "model": m_name,
            "n_shorts": n,
            "n_niches": int(cn_df["niche_tag"].nunique()),
            "pw_all_pairs": _pw(np.ones(len(idx_i), dtype=bool)),
            "pw_ge_3x_outlier": _pw(ge_3x),
            "pw_within_niche": _pw(same_niche),
            "pw_within_niche_ge_3x": _pw(same_niche & ge_3x),
            "spearman_outlier_x": round(safe_spearman(outlier, comp), 6),
            "spearman_comment_rate": round(safe_spearman(comm_r, comp), 6),
            "spearman_like_rate": round(safe_spearman(like_r, comp), 6),
            "spearman_log10_views": round(safe_spearman(log_views, comp), 6),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.dell_root / "models" / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(args.dell_root / ".hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Suite 1] Running on device={device}")

    # Load TikTok main data
    proc_dir = args.dell_root / "data" / "processed"
    eval_dir = args.dell_root / "data" / "eval"
    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    emb = np.load(proc_dir / "bge_small_embeddings.npy").astype(np.float32)
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(proc_dir / "pairs_within_creator_test.parquet")

    train_mask = (scripts_df["split"] == "train").to_numpy()
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()

    raw_feats = extract_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())
    y_comp_all = scripts_df["y_composite"].to_numpy(dtype=np.float32)

    # Load Wave-1 saved models
    loaded = load_saved_main_models(args.dell_root / "models", scripts_df, emb, raw_feats, device)

    # Train missing baselines on train split ONLY
    wc_comp = train_wordcount_baseline(raw_feats, y_comp_all, train_mask)
    # Save wc standardizer + ridge for external transfer
    wc_idx = [0, 1, 3, 4]
    x_len = raw_feats[:, wc_idx].astype(np.float64)
    wc_mu = x_len[train_mask].mean(axis=0)
    wc_sd = np.where(x_len[train_mask].std(axis=0) < 1e-6, 1.0, x_len[train_mask].std(axis=0))
    wc_ridge = Ridge(alpha=10.0).fit((x_len[train_mask] - wc_mu) / wc_sd, y_comp_all[train_mask])

    naive_reg = train_naive_raw_views_lgbm(
        loaded["x_all"], scripts_df["play_count"].to_numpy(dtype=np.float32), train_mask, val_mask, seed=args.seed
    )
    naive_comp = naive_reg.predict(loaded["x_all"]).astype(np.float32)

    main_preds: dict[str, tuple[np.ndarray | None, np.ndarray]] = {
        "baseline_wordcount_only": (None, wc_comp),
        "baseline_naive_raw_views_lgbm": (None, naive_comp),
        **loaded["preds"],
    }

    # Save 6412-row cached predictions for Suite 2 & Suite 3
    np.savez_compressed(
        cache_dir / "tiktok_all_preds.npz",
        wc_comp=wc_comp,
        naive_comp=naive_comp,
        lgbm_heads=loaded["preds"]["model_rate_normalized_lgbm"][0],
        lgbm_comp=loaded["preds"]["model_rate_normalized_lgbm"][1],
        rk_norm=loaded["rk_norm"],
        mlp_heads=loaded["preds"]["model_pairwise_mlp"][0],
        mlp_comp=loaded["preds"]["model_pairwise_mlp"][1],
        tr_heads=loaded["preds"]["model_pairwise_transformer"][0],
        tr_comp=loaded["preds"]["model_pairwise_transformer"][1],
        ens_heads=loaded["preds"]["model_calibrated_ensemble"][0],
        ens_comp=loaded["preds"]["model_calibrated_ensemble"][1],
    )
    joblib.dump(naive_reg, cache_dir / "naive_raw_views_lgbm.joblib")

    # Evaluate Split 1: Creator-Disjoint Holdout (pairs_test) + pairs_within_creator_test
    confounder_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    cal_summary: dict[str, Any] = {"split1_test": {}, "split2_temporal_test": {}}

    for m_name in MODEL_ORDER:
        if m_name == "baseline_random":
            row, bins = evaluate_pair_benchmark(
                m_name, scripts_df, test_mask, None, np.zeros(len(scripts_df), dtype=np.float32),
                pairs_val, pairs_test, pairs_wc, is_random=True
            )
        else:
            hp, cp = main_preds[m_name]
            row, bins = evaluate_pair_benchmark(
                m_name, scripts_df, test_mask, hp, cp, pairs_val, pairs_test, pairs_wc, is_random=False
            )
        confounder_rows.append({"split": "creator_disjoint_test", **row})
        for b in bins:
            cal_rows.append({"split": "creator_disjoint_test", **b})
        cal_summary["split1_test"][m_name] = {
            "brier_pre_cal": row["brier_pre_cal"],
            "ece_pre_cal": row["ece_pre_cal"],
            "brier_post_temp": row["brier_post_temp"],
            "ece_post_temp": row["ece_post_temp"],
            "brier_post_platt": row["brier_post_platt"],
            "ece_post_platt": row["ece_post_platt"],
            "temp_scale_a": row["temp_scale_a"],
        }

    # Save calibration temperature for calibrated ensemble (used in prospective CLI & Suite 2)
    ens_cal_params = {
        "temp_scale_a": cal_summary["split1_test"]["model_calibrated_ensemble"]["temp_scale_a"],
        "val_median_composite": float(np.median(main_preds["model_calibrated_ensemble"][1][val_mask])),
        "test_median_composite": float(np.median(main_preds["model_calibrated_ensemble"][1][test_mask])),
    }
    save_json(cache_dir / "ensemble_calibration.json", ens_cal_params)

    # Split 2: Forward-in-Time + Creator-Disjoint (pairs_temporal_test) — 100% Zero-Leakage Fresh Training!
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    pairs_t_tr = pd.read_parquet(proc_dir / "pairs_temporal_train.parquet")
    pairs_t_va = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_te = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")

    temporal_preds = train_temporal_models(
        temporal_df, scripts_df, emb, raw_feats, pairs_t_tr, pairs_t_va,
        args.dell_root / "models_temporal", device=device, seed=args.seed
    )
    t_test_mask = (temporal_df["temporal_split"] == "test").to_numpy()
    t_val_mask = (temporal_df["temporal_split"] == "val").to_numpy()

    for m_name in MODEL_ORDER:
        if m_name == "baseline_random":
            row, bins = evaluate_pair_benchmark(
                m_name, temporal_df, t_test_mask, None, np.zeros(len(temporal_df), dtype=np.float32),
                pairs_t_va, pairs_t_te, None, is_random=True
            )
        else:
            hp, cp = temporal_preds[m_name]
            row, bins = evaluate_pair_benchmark(
                m_name, temporal_df, t_test_mask, hp, cp, pairs_t_va, pairs_t_te, None, is_random=False
            )
        confounder_rows.append({"split": "temporal_forward_test", **row})
        for b in bins:
            cal_rows.append({"split": "temporal_forward_test", **b})
        cal_summary["split2_temporal_test"][m_name] = {
            "brier_pre_cal": row["brier_pre_cal"],
            "ece_pre_cal": row["ece_pre_cal"],
            "brier_post_temp": row["brier_post_temp"],
            "ece_post_temp": row["ece_post_temp"],
            "brier_post_platt": row["brier_post_platt"],
            "ece_post_platt": row["ece_post_platt"],
            "temp_scale_a": row["temp_scale_a"],
        }

    # Cache temporal test predictions for Suite 2 ablations
    np.savez_compressed(
        cache_dir / "temporal_all_preds.npz",
        wc_comp=temporal_preds["baseline_wordcount_only"][1],
        naive_comp=temporal_preds["baseline_naive_raw_views_lgbm"][1],
        lgbm_heads=temporal_preds["model_rate_normalized_lgbm"][0],
        lgbm_comp=temporal_preds["model_rate_normalized_lgbm"][1],
        mlp_heads=temporal_preds["model_pairwise_mlp"][0],
        mlp_comp=temporal_preds["model_pairwise_mlp"][1],
        tr_heads=temporal_preds["model_pairwise_transformer"][0],
        tr_comp=temporal_preds["model_pairwise_transformer"][1],
        ens_heads=temporal_preds["model_calibrated_ensemble"][0],
        ens_comp=temporal_preds["model_calibrated_ensemble"][1],
    )

    # Split 3 & Split 4: External YouTube Evaluation (encode BGE on GPU once and cache)
    yt_df = pd.read_parquet(eval_dir / "my_youtube_channels.parquet")
    yt_s = yt_df[yt_df["transcript"].fillna("").str.strip().ne("")].copy().reset_index(drop=True)
    cn_df = pd.read_parquet(eval_dir / "youtube_cross_niche.parquet")

    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(args.dell_root / ".hf_cache"))
    yt_emb = bge.encode(yt_s["transcript"].astype(str).tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    cn_emb = bge.encode(cn_df["transcript"].astype(str).tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    np.save(eval_dir / "my_youtube_bge_emb.npy", yt_emb)
    np.save(eval_dir / "youtube_cross_niche_bge_emb.npy", cn_emb)

    yt_preds = score_external_texts(
        yt_s["transcript"].astype(str).tolist(), yt_emb, loaded, (wc_mu, wc_sd, wc_ridge), naive_reg, device
    )
    cn_preds = score_external_texts(
        cn_df["transcript"].astype(str).tolist(), cn_emb, loaded, (wc_mu, wc_sd, wc_ridge), naive_reg, device
    )
    np.savez_compressed(
        cache_dir / "youtube_preds.npz",
        yt_ens_comp=yt_preds["model_calibrated_ensemble"][1],
        yt_ens_heads=yt_preds["model_calibrated_ensemble"][0],
        cn_ens_comp=cn_preds["model_calibrated_ensemble"][1],
        cn_ens_heads=cn_preds["model_calibrated_ensemble"][0],
    )

    yt_eval = eval_youtube_channels(yt_s, yt_emb, yt_preds)
    cn_eval = eval_youtube_cross_niche(cn_df, cn_preds)

    # Save outputs
    pd.DataFrame(confounder_rows).to_csv(args.out_dir / "confounder_control.csv", index=False)
    save_json(
        args.out_dir / "confounder_control.json",
        {
            "rows": confounder_rows,
            "ensemble_calibration": ens_cal_params,
            "elapsed_sec": round(time.time() - t0, 2),
        },
    )

    yt_summary_rows = []
    for r in yt_eval["zero_shot_models"]:
        yt_summary_rows.append({"benchmark": "my_youtube_channels_89", **r})
    for r in cn_eval:
        yt_summary_rows.append({"benchmark": "youtube_cross_niche_211", **r})
    pd.DataFrame(yt_summary_rows).to_csv(args.out_dir / "youtube_channel_eval.csv", index=False)
    save_json(
        args.out_dir / "youtube_channel_eval.json",
        {
            "my_youtube_channels": yt_eval,
            "youtube_cross_niche": cn_eval,
        },
    )

    pd.DataFrame(cal_rows).to_csv(args.out_dir / "calibration_reliability.csv", index=False)
    save_json(
        args.out_dir / "calibration_reliability.json",
        {
            "summary": cal_summary,
            "ensemble_calibration": ens_cal_params,
            "reliability_bins": [
                r for r in cal_rows if r["model"] == "model_calibrated_ensemble"
            ],
        },
    )

    print(f"[Suite 1] COMPLETE in {time.time() - t0:.1f}s")
    print("\n=== Split 1 & Split 2 Summary ===")
    print(pd.DataFrame(confounder_rows)[["split", "model", "pairwise_overall", "pairwise_same_topic", "pairwise_within_creator", "brier_post_temp", "ece_post_temp", "spearman_composite"]].to_string(index=False))
    print("\n=== Split 3: My YouTube Channels (89 scripted) ===")
    print(pd.DataFrame(yt_eval["zero_shot_models"])[["model", "pw_within_channel_pooled", "pw_within_channel_ge_2x_views", "spearman_channel_outlier_x", "spearman_averageViewPercentage", "spearman_views"]].to_string(index=False))
    print("\n=== Split 4: Cross-Niche Shorts (211) ===")
    print(pd.DataFrame(cn_eval)[["model", "pw_all_pairs", "pw_ge_3x_outlier", "pw_within_niche", "spearman_comment_rate", "spearman_like_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
