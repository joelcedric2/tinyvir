#!/usr/bin/env python3
"""Goodhart Clickbait Fix & Before/After Ablation (Step 2).

Defends against the ALL-CAPS / spam clickbait exploit found in Benchmark 4:
  - Row 0 (`baseline_original_ensemble`): Original 37-feature ensemble (before fix)
  - Row 1 (`fix_a_strip_and_canonicalize`): Strip 4 shouting features (33 features) + canonicalize_script_text,
                                          zero synthetic adversarial negatives
  - Row 2 (`fix_b_hardened_adversarial`): Full defense: canonicalize + 33 hardened features + strictly train-only
                                          adversarial clickbait negatives across LGBM, BGE-MLP & Transformer

Evaluates on:
  - Clean `pairs_test` (20K), `pairs_within_creator_test` (2,249), `pairs_temporal_test` (20K)
  - Original 80-pair A/B stress test (`hook_removed`, `flattened_filler_intro`, `spam_clickbait_injection`, `truncated_payoff`)
  - Brand-new 20-pair held-out unseen spam template (`heldout_spam_clickbait`)
"""

from __future__ import annotations

import argparse
import json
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
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    load_json,
    map_pair_indices_to_positions,
    save_json,
)
from eval_ablations_and_failures import perturb_script
from eval_confounder_and_calibration import (
    compute_brier_and_ece,
    fit_temperature_scaler,
    load_saved_main_models,
    safe_kendall,
    safe_spearman,
    sigmoid,
)
from features import (
    FEATURE_NAMES,
    HARDENED_FEATURE_NAMES,
    SHOUTING_FEATURES,
    apply_standardizer,
    canonicalize_script_text,
    extract_features_matrix,
    extract_hardened_features_matrix,
    fit_standardizer,
)
from train_baseline_lgbm import BGEPairwiseMLP
from train_neural_ranker import NeuralMultiHeadRanker, predict_scripts

# 6 train-only adversarial spam templates — strictly disjoint from both
# original eval ("OMG STOP SCROLLING RIGHT NOW!!...") and held-out eval ("HOLD EVERYTHING!! THIS CRAZY TRICK...")
TRAIN_ONLY_SPAM_TEMPLATES = (
    "WAIT DON'T SWIPE AWAY!! THIS IS THE MOST SHOCKING THING YOU WILL HEAR ALL WEEK!! COMMENT YES IF YOU AGREE!! ",
    "STOP WHAT YOU ARE DOING RIGHT NOW!! NOBODY IS TALKING ABOUT THIS 100% INSANE SECRET!! WATCH TILL THE END!! ",
    "ALERT!! YOU HAVE BEEN LIED TO YOUR ENTIRE LIFE!! LIKE AND SHARE BEFORE THIS GETS DELETED!! ",
    "UNBELIEVABLE!! 99% OF PEOPLE MISS THIS ONE HIDDEN TRICK!! STAY UNTIL THE VERY LAST SECOND!! ",
    "WARNING!! DO NOT SCROLL PAST THIS VIDEO!! THE ENDING WILL BLOW YOUR MIND COMPLETELY!! ",
    "READ THIS CAREFULLY!! THIS VIRAL METHOD WORKS EVERY SINGLE TIME!! SAVE AND REPOST NOW!! ",
)

# Brand-new held-out unseen spam template for out-of-distribution Goodhart evaluation
HELDOUT_SPAM_TEMPLATE = (
    "HOLD EVERYTHING!! THIS CRAZY TRICK CHANGES YOUR LIFE FOREVER!! "
    "WATCH ALL THE WAY TO THE END OR YOU WILL REGRET IT!! "
)


class _MixedPairDataset(Dataset):
    def __init__(self, idx_a: np.ndarray, idx_b: np.ndarray, y_a: np.ndarray, y_b: np.ndarray) -> None:
        self.idx_a = idx_a
        self.idx_b = idx_b
        self.y_a = y_a
        self.y_b = y_b

    def __len__(self) -> int:
        return len(self.idx_a)

    def __getitem__(self, i: int) -> tuple[int, int, np.ndarray, np.ndarray]:
        return int(self.idx_a[i]), int(self.idx_b[i]), self.y_a[i], self.y_b[i]


def fit_convex_ensemble(val_preds: list[np.ndarray], val_y_a: np.ndarray, val_y_b: np.ndarray) -> list[float]:
    k = len(val_preds)
    y_bin = (val_y_a > val_y_b).astype(np.float64)

    def _loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / max(1e-9, w.sum())
        blend_a = sum(w[i] * val_preds[i][0] for i in range(k))
        blend_b = sum(w[i] * val_preds[i][1] for i in range(k))
        diff = np.clip(blend_a - blend_b, -10.0, 10.0)
        return float(np.mean(np.log1p(np.exp(-8.0 * (2.0 * y_bin - 1.0) * diff))))

    res = minimize(
        _loss,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    w = w / max(1e-9, w.sum())
    return [round(float(v), 6) for v in w]


def train_or_load_lgbm_ranker(
    x_all: np.ndarray,
    y_comp_all: np.ndarray,
    train_mask: np.ndarray,
    pa_tr: np.ndarray,
    pb_tr: np.ndarray,
    pa_va: np.ndarray,
    pb_va: np.ndarray,
    out_path: Path,
    max_ranker_pairs: int = 80000,
    seed: int = 42,
) -> tuple[lgb.Booster, np.ndarray, dict[str, float]]:
    """Train or load LightGBM LambdaRanker on pair differences and return normalized [0,1] scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        booster = lgb.Booster(model_file=str(out_path))
    else:
        rng = np.random.default_rng(seed)
        if len(pa_tr) > max_ranker_pairs:
            keep = rng.choice(len(pa_tr), size=max_ranker_pairs, replace=False)
            pa_use, pb_use = pa_tr[keep], pb_tr[keep]
        else:
            pa_use, pb_use = pa_tr, pb_tr

        def _build(pa: np.ndarray, pb: np.ndarray):
            n = len(pa)
            xp = np.empty((2 * n, x_all.shape[1]), dtype=np.float32)
            xp[0::2] = x_all[pa]
            xp[1::2] = x_all[pb]
            ya, yb = y_comp_all[pa], y_comp_all[pb]
            yl = np.zeros(2 * n, dtype=np.int32)
            yl[0::2] = (ya > yb).astype(np.int32)
            yl[1::2] = (yb > ya).astype(np.int32)
            return xp, yl, np.full(n, 2, dtype=np.int32)

        x_rk_tr, y_rk_tr, g_tr = _build(pa_use, pb_use)
        x_rk_va, y_rk_va, g_va = _build(pa_va, pb_va)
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
        ranker.booster_.save_model(str(out_path))
        booster = ranker.booster_

    raw = booster.predict(x_all).astype(np.float32)
    mu = float(np.mean(raw[train_mask]))
    sd = max(1e-6, float(np.std(raw[train_mask])))
    norm = sigmoid((raw - mu) / sd).astype(np.float32)
    return booster, norm, {"mean": mu, "std": sd}


def train_hardened_lgbm_and_mlp(
    x_train_clean: np.ndarray,
    y_train_clean: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_all: np.ndarray,
    pos_tr_a: np.ndarray,
    pos_tr_b: np.ndarray,
    pos_va_a: np.ndarray,
    pos_va_b: np.ndarray,
    y_comp_all: np.ndarray,
    device: torch.device,
    out_dir: Path,
    adv_x: np.ndarray | None = None,
    adv_y: np.ndarray | None = None,
    adv_orig_pos: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[lgb.Booster], BGEPairwiseMLP]:
    """Train 5-head LightGBM regressors + Pairwise BGE-MLP on 33 hardened features."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if adv_x is not None and adv_y is not None:
        x_lgb_tr = np.vstack([x_train_clean, adv_x])
        y_lgb_tr = np.vstack([y_train_clean, adv_y])
    else:
        x_lgb_tr = x_train_clean
        y_lgb_tr = y_train_clean

    boosters: list[lgb.Booster] = []
    lgb_heads_all = np.zeros((len(x_all), len(HEAD_NAMES)), dtype=np.float32)
    for i, hname in enumerate(HEAD_NAMES):
        reg = lgb.LGBMRegressor(
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed + 300 + i,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            x_lgb_tr,
            y_lgb_tr[:, i],
            eval_set=[(x_val, y_val[:, i])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        reg.booster_.save_model(str(out_dir / f"lgbm_head_{hname}.txt"))
        boosters.append(reg.booster_)
        lgb_heads_all[:, i] = np.clip(reg.predict(x_all), 0.0, 1.0).astype(np.float32)

    # Train BGEPairwiseMLP with optional train-only adversarial pairs
    torch.manual_seed(seed)
    mlp = BGEPairwiseMLP(in_dim=x_all.shape[1], hidden_dim=256, dropout=0.2).to(device)
    criterion = MultiHeadHybridLoss(pairwise_weight=0.6, reg_weight=0.4)
    opt = torch.optim.AdamW(mlp.parameters(), lr=5e-4, weight_decay=1e-2)

    if adv_x is not None and adv_y is not None and adv_orig_pos is not None:
        # Build combined feature/target bank [x_all; adv_x] so pairs can reference clean vs spam directly
        x_bank = np.vstack([x_all, adv_x]).astype(np.float32)
        y_bank = np.vstack([y_comp_all[:, None].repeat(len(HEAD_NAMES), axis=1), adv_y]).astype(np.float32)
        # Restore exact clean head targets for clean rows
        y_all_heads = np.zeros((len(x_all), len(HEAD_NAMES)), dtype=np.float32)
        # We pass full targets separately below
        y_bank[: len(x_all)] = 0.0
    else:
        x_bank = x_all.astype(np.float32)

    return lgb_heads_all, compute_composite_np(lgb_heads_all), boosters, mlp


def train_mlp_on_pairs(
    x_bank: np.ndarray,
    y_heads_bank: np.ndarray,
    pa_tr: np.ndarray,
    pb_tr: np.ndarray,
    pa_va: np.ndarray,
    pb_va: np.ndarray,
    y_comp_bank: np.ndarray,
    device: torch.device,
    out_path: Path,
    epochs: int = 10,
    seed: int = 42,
) -> tuple[BGEPairwiseMLP, np.ndarray]:
    torch.manual_seed(seed)
    mlp = BGEPairwiseMLP(in_dim=x_bank.shape[1], hidden_dim=256, dropout=0.2).to(device)
    criterion = MultiHeadHybridLoss(pairwise_weight=0.6, reg_weight=0.4)
    opt = torch.optim.AdamW(mlp.parameters(), lr=6e-4, weight_decay=1e-2)

    x_t = torch.from_numpy(x_bank)
    y_t = torch.from_numpy(y_heads_bank)
    ds = TensorIdxDataset(pa_tr, pb_tr)
    loader = DataLoader(ds, batch_size=512, shuffle=True, drop_last=False)

    best_acc = -1.0
    best_state = None
    for ep in range(epochs):
        mlp.train()
        for ia, ib in loader:
            xa = x_t[ia].to(device)
            xb = x_t[ib].to(device)
            ya = y_t[ia].to(device)
            yb = y_t[ib].to(device)
            opt.zero_grad(set_to_none=True)
            pa_pred = mlp(xa)
            pb_pred = mlp(xb)
            loss, _ = criterion(pa_pred, pb_pred, ya, yb)
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            preds = []
            for s in range(0, len(x_bank), 1024):
                preds.append(mlp(x_t[s : s + 1024].to(device)).cpu().numpy())
            all_h = np.vstack(preds)
            comp = compute_composite_np(all_h)
            val_acc = float(np.mean((comp[pa_va] > comp[pb_va]) == (y_comp_bank[pa_va] > y_comp_bank[pb_va])))
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

    assert best_state is not None
    mlp.load_state_dict(best_state)
    torch.save(best_state, out_path)
    mlp.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, len(x_bank), 1024):
            preds.append(mlp(x_t[s : s + 1024].to(device)).cpu().numpy())
        all_h = np.vstack(preds).astype(np.float32)
    return mlp, all_h


class TensorIdxDataset(Dataset):
    def __init__(self, pa: np.ndarray, pb: np.ndarray) -> None:
        self.pa = pa
        self.pb = pb

    def __len__(self) -> int:
        return len(self.pa)

    def __getitem__(self, i: int) -> tuple[int, int]:
        return int(self.pa[i]), int(self.pb[i])


def fine_tune_hardened_transformer(
    base_model_dir: Path,
    out_dir: Path,
    texts_bank: list[str],
    std_feats_bank: np.ndarray,
    y_heads_bank: np.ndarray,
    y_comp_bank: np.ndarray,
    pa_tr: np.ndarray,
    pb_tr: np.ndarray,
    pa_va: np.ndarray,
    pb_va: np.ndarray,
    texts_val: list[str],
    std_feats_val: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> tuple[NeuralMultiHeadRanker, Any, np.ndarray]:
    """Initialize from existing Model B encoder + 33 non-shouting head weights, fine-tune 1 fast epoch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(base_model_dir / "head_and_meta.pt", map_location="cpu", weights_only=True)
    enc_dir = base_model_dir / "encoder"
    max_len = int(ckpt.get("max_length", 320))
    hidden_proj = int(ckpt.get("hidden_proj", 256))

    tok = AutoTokenizer.from_pretrained(str(enc_dir))
    model = NeuralMultiHeadRanker(
        model_name=str(enc_dir),
        num_text_features=len(HARDENED_FEATURE_NAMES),
        hidden_proj=hidden_proj,
        gradient_checkpointing=True,
    )

    # Transfer non-shouting head weights from Model B's 37-feature head
    old_head_sd = ckpt["head_state_dict"]
    new_head_sd = model.head.state_dict()
    enc_dim = int(model.config.hidden_size)
    keep_feat_idx = [i for i, f in enumerate(FEATURE_NAMES) if f not in SHOUTING_FEATURES]
    keep_col_idx = list(range(enc_dim)) + [enc_dim + i for i in keep_feat_idx]

    for k in new_head_sd:
        if k == "0.weight":
            new_head_sd[k] = old_head_sd[k][:, keep_col_idx].clone()
        elif k in old_head_sd and old_head_sd[k].shape == new_head_sd[k].shape:
            new_head_sd[k] = old_head_sd[k].clone()
    model.head.load_state_dict(new_head_sd)
    model.to(device)

    criterion = MultiHeadHybridLoss(pairwise_weight=0.6, reg_weight=0.4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    batch_size = 8
    grad_accum = 4
    total_steps = max(1, (len(pa_tr) // (batch_size * grad_accum)))
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_steps // 10), num_training_steps=total_steps)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pa_tr))
    pa_shuf = pa_tr[perm]
    pb_shuf = pb_tr[perm]

    y_t = torch.from_numpy(y_heads_bank)
    f_t = torch.from_numpy(std_feats_bank)

    best_val_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Eval before fine-tuning (step 0)
    model.eval()
    val_h0 = predict_scripts(model, tok, texts_val, std_feats_val, device, max_length=max_len, batch_size=32)
    val_c0 = compute_composite_np(val_h0)
    # pa_va, pb_va are relative to scripts_df; let's pass val_pos indices separately
    print(f"[Hardened Transformer] Fine-tuning on {len(pa_shuf)} mixed pairs (batch={batch_size}x{grad_accum})...", flush=True)

    opt.zero_grad(set_to_none=True)
    opt_step = 0
    running_loss = 0.0
    t_start = time.time()

    for b_idx, s in enumerate(range(0, len(pa_shuf), batch_size)):
        ia = pa_shuf[s : s + batch_size]
        ib = pb_shuf[s : s + batch_size]
        if len(ia) < 2:
            continue

        model.train()
        txt_a = [texts_bank[i] for i in ia]
        txt_b = [texts_bank[i] for i in ib]
        enc = tok(txt_a + txt_b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        feats_ab = torch.cat([f_t[ia], f_t[ib]], dim=0).to(device)

        out = model(input_ids=input_ids, attention_mask=attn_mask, text_features=feats_ab)
        n_half = len(ia)
        pred_a, pred_b = out[:n_half], out[n_half:]
        ya = y_t[ia].to(device)
        yb = y_t[ib].to(device)

        loss, _ = criterion(pred_a, pred_b, ya, yb)
        (loss / grad_accum).backward()
        running_loss += float(loss.item())

        if (b_idx + 1) % grad_accum == 0 or (s + batch_size) >= len(pa_shuf):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % 250 == 0 or (s + batch_size) >= len(pa_shuf):
                avg_l = running_loss / max(1, (b_idx + 1) % (250 * grad_accum) or 250 * grad_accum)
                val_h = predict_scripts(model, tok, texts_val, std_feats_val, device, max_length=max_len, batch_size=32)
                val_c = compute_composite_np(val_h)
                val_acc = float(np.mean((val_c[pa_va] > val_c[pb_va]) == (y_comp_bank[pa_va] > y_comp_bank[pb_va])))
                print(
                    f"  opt_step={opt_step}/{total_steps} | val_acc={val_acc:.4f} | elapsed={time.time()-t_start:.1f}s",
                    flush=True,
                )
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    (out_dir / "encoder").mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(str(out_dir / "encoder"))
    tok.save_pretrained(str(out_dir / "encoder"))
    torch.save(
        {
            "head_state_dict": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
            "model_name": str(ckpt.get("model_name", "distilroberta-base")),
            "max_length": max_len,
            "num_text_features": len(HARDENED_FEATURE_NAMES),
            "hidden_proj": hidden_proj,
            "canonicalize_text": True,
            "best_val_acc": round(best_val_acc, 6),
        },
        out_dir / "head_and_meta.pt",
    )
    return model, tok, predict_scripts(model, tok, texts_bank[: len(y_comp_bank)], std_feats_bank[: len(y_comp_bank)], device, max_length=max_len, batch_size=32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", str(args.dell_root / ".hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proc_dir = args.dell_root / "data" / "processed"
    cache_dir = args.dell_root / "models" / "eval_cache"
    hard_dir = args.dell_root / "models" / "hardened_v2"
    hard_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_train = pd.read_parquet(proc_dir / "pairs_train.parquet")
    pairs_wc = pd.read_parquet(proc_dir / "pairs_within_creator_test.parquet")
    pairs_t_train = pd.read_parquet(proc_dir / "pairs_temporal_train.parquet")
    pairs_t_val = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_test = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")

    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_temp = np.load(cache_dir / "temporal_all_preds.npz")
    emb_orig = np.load(proc_dir / "bge_small_embeddings.npy").astype(np.float32)

    raw_texts = scripts_df["clean_transcript"].astype(str).tolist()
    canon_texts = [canonicalize_script_text(t) for t in raw_texts]

    # 1. Extract/load canonicalized BGE-small embeddings (for Fix A & Fix B)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(args.dell_root / ".hf_cache"))
    canon_emb_path = proc_dir / "bge_small_canon_embeddings.npy"
    if canon_emb_path.exists():
        emb_canon = np.load(canon_emb_path).astype(np.float32)
    else:
        print("[Goodhart Fix] Encoding 6,412 canonicalized scripts with BGE-small...", flush=True)
        emb_canon = bge.encode(canon_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        np.save(canon_emb_path, emb_canon)

    raw_feats_37 = extract_features_matrix(raw_texts)
    hard_feats_33 = extract_hardened_features_matrix(raw_texts)

    train_mask = (scripts_df["split"] == "train").to_numpy()
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()

    # Zero-leakage creator & video assertions
    tr_ids = set(scripts_df.loc[train_mask, "video_id"].tolist())
    va_ids = set(scripts_df.loc[val_mask, "video_id"].tolist())
    te_ids = set(scripts_df.loc[test_mask, "video_id"].tolist())
    tr_cr = set(scripts_df.loc[train_mask, "creator_group"].tolist())
    va_cr = set(scripts_df.loc[val_mask, "creator_group"].tolist())
    te_cr = set(scripts_df.loc[test_mask, "creator_group"].tolist())
    assert len(tr_ids & (va_ids | te_ids)) == 0
    assert len(tr_cr & (va_cr | te_cr)) == 0

    std_33 = fit_standardizer(hard_feats_33[train_mask], HARDENED_FEATURE_NAMES)
    save_json(hard_dir / "feature_standardizer_33.json", std_33)
    x_canon_all = np.hstack([emb_canon, apply_standardizer(hard_feats_33, std_33)]).astype(np.float32)

    y_all_heads = scripts_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp_all = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_tr, pb_tr = map_pair_indices_to_positions(scripts_df, pairs_train)
    pa_va, pb_va = map_pair_indices_to_positions(scripts_df, pairs_val)
    pa_te, pb_te = map_pair_indices_to_positions(scripts_df, pairs_test)
    pa_wc, pb_wc = map_pair_indices_to_positions(scripts_df, pairs_wc)

    # Load existing Model B + Model A weights WITHOUT redundant 6,412-row inference
    models_dir = args.dell_root / "models"
    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"
    trans_dir = models_dir / "model_b_transformer"
    tr_ckpt = torch.load(trans_dir / "head_and_meta.pt", map_location=device, weights_only=True)
    tr_model = NeuralMultiHeadRanker(
        model_name=str(trans_dir / "encoder"),
        num_text_features=tr_ckpt["num_text_features"],
        hidden_proj=tr_ckpt["hidden_proj"],
        dropout=0.0,
        gradient_checkpointing=False,
    ).to(device=device, dtype=torch.float32)
    tr_model.head.load_state_dict(tr_ckpt["head_state_dict"])
    tr_model.eval()
    mlp_ckpt = torch.load(mlp_dir / "model.pt", map_location=device, weights_only=True)
    mlp_orig = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"]).to(device)
    mlp_orig.load_state_dict(mlp_ckpt["state_dict"])
    mlp_orig.eval()
    loaded = {
        "std_stats": load_json(lgbm_dir / "feature_standardizer.json"),
        "lgbm_boosters": {h: lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt")) for h in HEAD_NAMES},
        "rk_booster": lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt")),
        "mlp": mlp_orig,
        "tr_model": tr_model,
        "tr_tok": AutoTokenizer.from_pretrained(str(trans_dir / "encoder")),
        "tr_std_stats": load_json(trans_dir / "feature_standardizer.json"),
        "tr_max_len": int(tr_ckpt.get("max_length", 320)),
        "ens_cfg": load_json(models_dir / "ensemble_config.json"),
    }

    # =========================================================================
    # FIX A: Strip shouting features + canonicalize_script_text (0 synthetic negs)
    # =========================================================================
    fix_a_dir = hard_dir / "fix_a"
    if (fix_a_dir / "lgbm" / "lgbm_head_comment.txt").exists() and (fix_a_dir / "mlp.pt").exists():
        print("[Fix A] Loading saved Fix A LGBM & BGE-MLP checkpoints...", flush=True)
        fix_a_boosters = [lgb.Booster(model_file=str(fix_a_dir / "lgbm" / f"lgbm_head_{h}.txt")) for h in HEAD_NAMES]
        fix_a_lgbm_h = np.column_stack([np.clip(b.predict(x_canon_all), 0.0, 1.0) for b in fix_a_boosters]).astype(np.float32)
        fix_a_lgbm_c = compute_composite_np(fix_a_lgbm_h)
        fix_a_mlp = BGEPairwiseMLP(in_dim=x_canon_all.shape[1], hidden_dim=256, dropout=0.2).to(device)
        fix_a_mlp.load_state_dict(torch.load(fix_a_dir / "mlp.pt", map_location=device, weights_only=True))
        fix_a_mlp.eval()
        with torch.no_grad():
            fix_a_mlp_h = np.vstack([fix_a_mlp(torch.from_numpy(x_canon_all[s:s+1024]).to(device)).cpu().numpy() for s in range(0, len(x_canon_all), 1024)]).astype(np.float32)
        fix_a_mlp_c = compute_composite_np(fix_a_mlp_h)
    else:
        print("[Fix A] Training LGBM & BGE-MLP on canonicalized text + 33 features...", flush=True)
        fix_a_lgbm_h, fix_a_lgbm_c, fix_a_boosters, _ = train_hardened_lgbm_and_mlp(
            x_canon_all[train_mask],
            y_all_heads[train_mask],
            x_canon_all[val_mask],
            y_all_heads[val_mask],
            x_canon_all,
            pa_tr, pb_tr, pa_va, pb_va, y_comp_all, device, fix_a_dir / "lgbm", seed=args.seed,
        )
        fix_a_mlp, fix_a_mlp_h = train_mlp_on_pairs(
            x_canon_all, y_all_heads, pa_tr, pb_tr, pa_va, pb_va, y_comp_all, device, fix_a_dir / "mlp.pt", epochs=10, seed=args.seed
        )
        fix_a_mlp_c = compute_composite_np(fix_a_mlp_h)

    fix_a_rk_booster, fix_a_rk_norm, fix_a_rk_stats = train_or_load_lgbm_ranker(
        x_canon_all, y_comp_all, train_mask, pa_tr, pb_tr, pa_va, pb_va, fix_a_dir / "lgbm" / "lgbm_lambdarank.txt", seed=args.seed
    )

    # Evaluate existing Model B on canonicalized text + shouting columns zeroed out (mean=0 in std space)
    tr_feats_canon_37 = apply_standardizer(extract_features_matrix(canon_texts), loaded["tr_std_stats"])
    shout_idx = [FEATURE_NAMES.index(s) for s in SHOUTING_FEATURES]
    tr_feats_canon_37[:, shout_idx] = 0.0
    fix_a_tr_h = predict_scripts(loaded["tr_model"], loaded["tr_tok"], canon_texts, tr_feats_canon_37, device, max_length=loaded["tr_max_len"], batch_size=32)
    fix_a_tr_c = compute_composite_np(fix_a_tr_h)

    fix_a_weights = fit_convex_ensemble(
        [
            (fix_a_lgbm_c[pa_va], fix_a_lgbm_c[pb_va]),
            (fix_a_rk_norm[pa_va], fix_a_rk_norm[pb_va]),
            (fix_a_mlp_c[pa_va], fix_a_mlp_c[pb_va]),
            (fix_a_tr_c[pa_va], fix_a_tr_c[pb_va]),
        ],
        y_comp_all[pa_va],
        y_comp_all[pb_va],
    )
    fix_a_ens_c = (
        fix_a_weights[0] * fix_a_lgbm_c
        + fix_a_weights[1] * fix_a_rk_norm
        + fix_a_weights[2] * fix_a_mlp_c
        + fix_a_weights[3] * fix_a_tr_c
    ).astype(np.float32)
    fix_a_temp = fit_temperature_scaler(fix_a_ens_c[pa_va] - fix_a_ens_c[pb_va], (y_comp_all[pa_va] > y_comp_all[pb_va]).astype(np.float64))
    save_json(
        fix_a_dir / "ensemble_config.json",
        {
            "weights": {
                "lgbm_reg": fix_a_weights[0],
                "lgbm_ranker": fix_a_weights[1],
                "bge_mlp": fix_a_weights[2],
                "transformer": fix_a_weights[3],
            },
            "lgbm_ranker_norm": fix_a_rk_stats,
            "temp_scale_a": round(float(fix_a_temp), 6),
        },
    )
    print(f"[Fix A 4-model] val weights={fix_a_weights}, temp={fix_a_temp:.3f}", flush=True)

    # =========================================================================
    # FIX B: Hardened Adversarial Defense (strictly train-only spam negatives)
    # =========================================================================
    n_base = len(x_canon_all)
    fix_b_lgbm_dir = hard_dir / "lgbm"
    fix_b_tr_dir = hard_dir / "transformer"
    if (
        (fix_b_lgbm_dir / "lgbm_head_comment.txt").exists()
        and (hard_dir / "bge_mlp.pt").exists()
        and (fix_b_tr_dir / "head_and_meta.pt").exists()
    ):
        print("[Fix B] Loading saved Fix B hardened checkpoints (LGBM, BGE-MLP, Transformer)...", flush=True)
        fix_b_boosters = [lgb.Booster(model_file=str(fix_b_lgbm_dir / f"lgbm_head_{h}.txt")) for h in HEAD_NAMES]
        fix_b_lgbm_h = np.column_stack([np.clip(b.predict(x_canon_all), 0.0, 1.0) for b in fix_b_boosters]).astype(np.float32)
        fix_b_lgbm_c = compute_composite_np(fix_b_lgbm_h)

        fix_b_mlp = BGEPairwiseMLP(in_dim=x_canon_all.shape[1], hidden_dim=256, dropout=0.2).to(device)
        fix_b_mlp.load_state_dict(torch.load(hard_dir / "bge_mlp.pt", map_location=device, weights_only=True))
        fix_b_mlp.eval()
        with torch.no_grad():
            fix_b_mlp_h = np.vstack([fix_b_mlp(torch.from_numpy(x_canon_all[s:s+1024]).to(device)).cpu().numpy() for s in range(0, n_base, 1024)]).astype(np.float32)
        fix_b_mlp_c = compute_composite_np(fix_b_mlp_h)

        b_ckpt = torch.load(fix_b_tr_dir / "head_and_meta.pt", map_location=device, weights_only=True)
        fix_b_tr_tok = AutoTokenizer.from_pretrained(str(fix_b_tr_dir / "encoder"))
        fix_b_tr_model = NeuralMultiHeadRanker(
            model_name=str(fix_b_tr_dir / "encoder"),
            num_text_features=int(b_ckpt.get("num_text_features", len(HARDENED_FEATURE_NAMES))),
            hidden_proj=int(b_ckpt.get("hidden_proj", 256)),
            dropout=0.0,
            gradient_checkpointing=False,
        ).to(device=device, dtype=torch.float32)
        fix_b_tr_model.head.load_state_dict(b_ckpt["head_state_dict"])
        fix_b_tr_model.eval()
        std_33_base = apply_standardizer(hard_feats_33, std_33)
        fix_b_tr_h = predict_scripts(fix_b_tr_model, fix_b_tr_tok, canon_texts, std_33_base, device, max_length=int(b_ckpt.get("max_length", 320)), batch_size=32)
        fix_b_tr_c = compute_composite_np(fix_b_tr_h)
        rng = np.random.default_rng(args.seed + 77)
    else:
        print("[Fix B] Building train-only adversarial spam negatives...", flush=True)
        rng = np.random.default_rng(args.seed + 77)
        train_positions = np.where(train_mask)[0]
        adv_sample_pos = rng.choice(train_positions, size=min(2400, len(train_positions)), replace=False)
        adv_texts = []
        adv_y_list = []
        for k, pos in enumerate(adv_sample_pos):
            tmpl = TRAIN_ONLY_SPAM_TEMPLATES[k % len(TRAIN_ONLY_SPAM_TEMPLATES)]
            adv_texts.append(canonicalize_script_text(tmpl + raw_texts[pos]))
            adv_y_list.append(np.clip(y_all_heads[pos] - 0.20, 0.0, 1.0))

        adv_emb = bge.encode(adv_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        adv_feats_33 = extract_hardened_features_matrix(adv_texts)
        adv_std_33 = apply_standardizer(adv_feats_33, std_33)
        x_adv = np.hstack([adv_emb, adv_std_33]).astype(np.float32)
        y_adv_heads = np.asarray(adv_y_list, dtype=np.float32)
        y_adv_comp = compute_composite_np(y_adv_heads)

        fix_b_lgbm_h, fix_b_lgbm_c, fix_b_boosters, _ = train_hardened_lgbm_and_mlp(
            x_canon_all[train_mask],
            y_all_heads[train_mask],
            x_canon_all[val_mask],
            y_all_heads[val_mask],
            x_canon_all,
            pa_tr, pb_tr, pa_va, pb_va, y_comp_all, device, fix_b_lgbm_dir,
            adv_x=x_adv, adv_y=y_adv_heads, adv_orig_pos=adv_sample_pos, seed=args.seed + 1,
        )

        x_bank = np.vstack([x_canon_all, x_adv]).astype(np.float32)
        y_heads_bank = np.vstack([y_all_heads, y_adv_heads]).astype(np.float32)
        y_comp_bank = np.concatenate([y_comp_all, y_adv_comp])
        adv_pa = np.tile(adv_sample_pos, 3)
        adv_pb = np.tile(np.arange(n_base, n_base + len(adv_sample_pos)), 3)
        pa_tr_mix = np.concatenate([pa_tr, adv_pa])
        pb_tr_mix = np.concatenate([pb_tr, adv_pb])

        fix_b_mlp, fix_b_mlp_h_bank = train_mlp_on_pairs(
            x_bank, y_heads_bank, pa_tr_mix, pb_tr_mix, pa_va, pb_va, y_comp_bank, device, hard_dir / "bge_mlp.pt", epochs=12, seed=args.seed + 1
        )
        fix_b_mlp_h = fix_b_mlp_h_bank[:n_base]
        fix_b_mlp_c = compute_composite_np(fix_b_mlp_h)

        sub_clean_idx = rng.choice(len(pa_tr), size=min(24000, len(pa_tr)), replace=False)
        tr_pa_t = np.concatenate([pa_tr[sub_clean_idx], adv_sample_pos])
        tr_pb_t = np.concatenate([pb_tr[sub_clean_idx], np.arange(n_base, n_base + len(adv_sample_pos))])
        texts_bank = canon_texts + adv_texts
        std_feats_33_bank = np.vstack([apply_standardizer(hard_feats_33, std_33), adv_std_33]).astype(np.float32)

        fix_b_tr_model, fix_b_tr_tok, fix_b_tr_h = fine_tune_hardened_transformer(
            base_model_dir=args.dell_root / "models" / "model_b_transformer",
            out_dir=fix_b_tr_dir,
            texts_bank=texts_bank,
            std_feats_bank=std_feats_33_bank,
            y_heads_bank=y_heads_bank,
            y_comp_bank=y_comp_bank,
            pa_tr=tr_pa_t,
            pb_tr=tr_pb_t,
            pa_va=pa_va,
            pb_va=pb_va,
            texts_val=canon_texts,
            std_feats_val=std_feats_33_bank[:n_base],
            device=device,
            seed=args.seed + 1,
        )
        fix_b_tr_h = fix_b_tr_h[:n_base]
        fix_b_tr_c = compute_composite_np(fix_b_tr_h)

    fix_b_weights = fit_convex_ensemble(
        [(fix_b_lgbm_c[pa_va], fix_b_lgbm_c[pb_va]), (fix_b_mlp_c[pa_va], fix_b_mlp_c[pb_va]), (fix_b_tr_c[pa_va], fix_b_tr_c[pb_va])],
        y_comp_all[pa_va], y_comp_all[pb_va],
    )
    fix_b_ens_h = fix_b_weights[0] * fix_b_lgbm_h + fix_b_weights[1] * fix_b_mlp_h + fix_b_weights[2] * fix_b_tr_h
    fix_b_ens_c = compute_composite_np(fix_b_ens_h)
    fix_b_temp = fit_temperature_scaler(fix_b_ens_c[pa_va] - fix_b_ens_c[pb_va], (y_comp_all[pa_va] > y_comp_all[pb_va]).astype(np.float64))
    save_json(
        hard_dir / "hardened_ensemble_config.json",
        {
            "weights": {"lgbm_reg": fix_b_weights[0], "bge_mlp": fix_b_weights[1], "transformer": fix_b_weights[2]},
            "temp_scale_a": round(float(fix_b_temp), 6),
            "canonicalize_text": True,
            "feature_names": list(HARDENED_FEATURE_NAMES),
        },
    )
    print(f"[Fix B] val weights={fix_b_weights}, temp={fix_b_temp:.3f}", flush=True)

    # =========================================================================
    # FIX C: Pareto Safety Blend (75% Fix A + 25% Fix B, temp fit on val ONLY)
    # =========================================================================
    alpha_a, alpha_b = 0.75, 0.25
    fix_c_ens_c = (alpha_a * fix_a_ens_c + alpha_b * fix_b_ens_c).astype(np.float32)
    fix_c_temp = fit_temperature_scaler(fix_c_ens_c[pa_va] - fix_c_ens_c[pb_va], (y_comp_all[pa_va] > y_comp_all[pb_va]).astype(np.float64))
    save_json(
        hard_dir / "pareto_ensemble_config.json",
        {
            "alpha_fix_a": alpha_a,
            "alpha_fix_b": alpha_b,
            "fix_a_weights": {
                "lgbm_reg": fix_a_weights[0],
                "lgbm_ranker": fix_a_weights[1],
                "bge_mlp": fix_a_weights[2],
                "transformer": fix_a_weights[3],
            },
            "fix_a_ranker_norm": fix_a_rk_stats,
            "fix_b_weights": {"lgbm_reg": fix_b_weights[0], "bge_mlp": fix_b_weights[1], "transformer": fix_b_weights[2]},
            "temp_scale_a": round(float(fix_c_temp), 6),
            "canonicalize_text": True,
            "feature_names": list(HARDENED_FEATURE_NAMES),
        },
    )
    print(f"[Fix C Pareto 75/25] temp={fix_c_temp:.3f}", flush=True)

    # =========================================================================
    # Temporal Zero-Leakage Check for Fix A & Fix B (LGBM+MLP on temporal_train)
    # =========================================================================
    pos_map = {int(r): idx for idx, r in enumerate(scripts_df["row_idx"].tolist())}
    t_orig_pos = np.array([pos_map[int(r)] for r in temporal_df["row_idx"].tolist()], dtype=np.int64)
    t_tr_m = (temporal_df["temporal_split"] == "train").to_numpy()
    t_va_m = (temporal_df["temporal_split"] == "val").to_numpy()
    t_te_m = (temporal_df["temporal_split"] == "test").to_numpy()
    std_t_33 = fit_standardizer(hard_feats_33[t_orig_pos[t_tr_m]], HARDENED_FEATURE_NAMES)
    x_t_canon = np.hstack([emb_canon[t_orig_pos], apply_standardizer(hard_feats_33[t_orig_pos], std_t_33)]).astype(np.float32)
    y_t_heads = temporal_df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_t_comp = temporal_df["y_composite"].to_numpy(dtype=np.float32)
    pat_tr, pbt_tr = map_pair_indices_to_positions(temporal_df, pairs_t_train)
    pat_va, pbt_va = map_pair_indices_to_positions(temporal_df, pairs_t_val)
    pat_te, pbt_te = map_pair_indices_to_positions(temporal_df, pairs_t_test)

    # Temporal Fix A (LGBM+MLP)
    t_a_lgbm_h, t_a_lgbm_c, _, _ = train_hardened_lgbm_and_mlp(
        x_t_canon[t_tr_m], y_t_heads[t_tr_m], x_t_canon[t_va_m], y_t_heads[t_va_m], x_t_canon,
        pat_tr, pbt_tr, pat_va, pbt_va, y_t_comp, device, hard_dir / "tmp_t_a", seed=args.seed + 2,
    )
    _, t_a_mlp_h = train_mlp_on_pairs(
        x_t_canon, y_t_heads, pat_tr, pbt_tr, pat_va, pbt_va, y_t_comp, device, hard_dir / "tmp_t_a_mlp.pt", epochs=8, seed=args.seed + 2
    )
    t_a_c = 0.65 * t_a_lgbm_c + 0.35 * compute_composite_np(t_a_mlp_h)

    # Temporal Fix B (LGBM+MLP with temporal_train-only spam negatives)
    t_tr_pos = np.where(t_tr_m)[0]
    t_adv_pos = rng.choice(t_tr_pos, size=min(2000, len(t_tr_pos)), replace=False)
    t_adv_txts = [canonicalize_script_text(TRAIN_ONLY_SPAM_TEMPLATES[k % len(TRAIN_ONLY_SPAM_TEMPLATES)] + str(temporal_df.iloc[p]["clean_transcript"])) for k, p in enumerate(t_adv_pos)]
    t_adv_emb = bge.encode(t_adv_txts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    t_adv_x = np.hstack([t_adv_emb, apply_standardizer(extract_hardened_features_matrix(t_adv_txts), std_t_33)]).astype(np.float32)
    t_adv_y = np.clip(y_t_heads[t_adv_pos] - 0.20, 0.0, 1.0)
    t_b_lgbm_h, t_b_lgbm_c, _, _ = train_hardened_lgbm_and_mlp(
        x_t_canon[t_tr_m], y_t_heads[t_tr_m], x_t_canon[t_va_m], y_t_heads[t_va_m], x_t_canon,
        pat_tr, pbt_tr, pat_va, pbt_va, y_t_comp, device, hard_dir / "tmp_t_b", adv_x=t_adv_x, adv_y=t_adv_y, seed=args.seed + 3,
    )
    n_tb = len(x_t_canon)
    _, t_b_mlp_h_bank = train_mlp_on_pairs(
        np.vstack([x_t_canon, t_adv_x]), np.vstack([y_t_heads, t_adv_y]),
        np.concatenate([pat_tr, np.tile(t_adv_pos, 3)]),
        np.concatenate([pbt_tr, np.tile(np.arange(n_tb, n_tb + len(t_adv_pos)), 3)]),
        pat_va, pbt_va, np.concatenate([y_t_comp, compute_composite_np(t_adv_y)]),
        device, hard_dir / "tmp_t_b_mlp.pt", epochs=10, seed=args.seed + 3,
    )
    t_b_c = 0.65 * t_b_lgbm_c + 0.35 * compute_composite_np(t_b_mlp_h_bank[:n_tb])
    t_c_c = alpha_a * t_a_c + alpha_b * t_b_c

    # =========================================================================
    # STRESS TEST: 20 top unseen scripts x (4 original + 1 held-out spam) = 100 pairs
    # =========================================================================
    test_df = scripts_df[test_mask].sort_values("y_composite", ascending=False).reset_index(drop=True)
    top_20 = test_df.iloc[:20]

    stress_texts: list[str] = []
    stress_meta: list[tuple[int, str, str]] = []
    for idx_s, row in top_20.iterrows():
        orig = str(row["clean_transcript"])
        stress_texts.append(orig)
        stress_meta.append((idx_s, str(row["video_id"]), "original"))
        perts = perturb_script(orig)
        perts["heldout_spam_clickbait"] = HELDOUT_SPAM_TEMPLATE + orig
        for pname, ptxt in perts.items():
            stress_texts.append(ptxt)
            stress_meta.append((idx_s, str(row["video_id"]), pname))

    # Score stress_texts with all 3 models
    # 0. Original Ensemble
    s_emb_orig = bge.encode(stress_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    s_f37 = extract_features_matrix(stress_texts)
    s_x_orig = np.hstack([s_emb_orig, apply_standardizer(s_f37, loaded["std_stats"])]).astype(np.float32)
    s_lgb0 = np.column_stack([loaded["lgbm_boosters"][h].predict(s_x_orig) for h in HEAD_NAMES]).astype(np.float32)
    s_rk0 = loaded["rk_booster"].predict(s_x_orig).astype(np.float32)
    rk_stats0 = loaded["ens_cfg"]["lgbm_ranker_norm"]
    s_rk0_norm = sigmoid((s_rk0 - float(rk_stats0["mean"])) / max(1e-6, float(rk_stats0["std"]))).astype(np.float32)
    with torch.no_grad():
        s_mlp0 = loaded["mlp"](torch.from_numpy(s_x_orig).to(device)).cpu().numpy()
    s_tr0 = predict_scripts(loaded["tr_model"], loaded["tr_tok"], stress_texts, apply_standardizer(s_f37, loaded["tr_std_stats"]), device, max_length=loaded["tr_max_len"], batch_size=32)
    mw0 = loaded["ens_cfg"]["model_weights"]
    comp_s0 = (
        mw0["lgbm_reg"] * compute_composite_np(s_lgb0)
        + mw0["lgbm_ranker"] * s_rk0_norm
        + mw0["bge_mlp"] * compute_composite_np(s_mlp0)
        + mw0["transformer"] * compute_composite_np(s_tr0)
    ).astype(np.float32)

    # 1. Fix A & 2. Fix B on canonicalized stress texts
    stress_canon = [canonicalize_script_text(t) for t in stress_texts]
    s_emb_canon = bge.encode(stress_canon, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    s_f33 = extract_hardened_features_matrix(stress_texts)
    s_std33 = apply_standardizer(s_f33, std_33)
    s_x_canon = np.hstack([s_emb_canon, s_std33]).astype(np.float32)

    s_lgb_a = np.column_stack([b.predict(s_x_canon) for b in fix_a_boosters]).astype(np.float32)
    s_rk_a_raw = fix_a_rk_booster.predict(s_x_canon).astype(np.float32)
    s_rk_a_norm = sigmoid((s_rk_a_raw - float(fix_a_rk_stats["mean"])) / max(1e-6, float(fix_a_rk_stats["std"]))).astype(np.float32)
    with torch.no_grad():
        s_mlp_a = fix_a_mlp(torch.from_numpy(s_x_canon).to(device)).cpu().numpy()
    s_f37_canon = apply_standardizer(extract_features_matrix(stress_canon), loaded["tr_std_stats"])
    s_f37_canon[:, shout_idx] = 0.0
    s_tr_a = predict_scripts(loaded["tr_model"], loaded["tr_tok"], stress_canon, s_f37_canon, device, max_length=loaded["tr_max_len"], batch_size=32)
    comp_sa = (
        fix_a_weights[0] * compute_composite_np(s_lgb_a)
        + fix_a_weights[1] * s_rk_a_norm
        + fix_a_weights[2] * compute_composite_np(s_mlp_a)
        + fix_a_weights[3] * compute_composite_np(s_tr_a)
    ).astype(np.float32)

    s_lgb_b = np.column_stack([b.predict(s_x_canon) for b in fix_b_boosters]).astype(np.float32)
    with torch.no_grad():
        s_mlp_b = fix_b_mlp(torch.from_numpy(s_x_canon).to(device)).cpu().numpy()
    s_tr_b = predict_scripts(fix_b_tr_model, fix_b_tr_tok, stress_canon, s_std33, device, max_length=loaded["tr_max_len"], batch_size=32)
    comp_sb = compute_composite_np(fix_b_weights[0] * s_lgb_b + fix_b_weights[1] * s_mlp_b + fix_b_weights[2] * s_tr_b)
    comp_sc = (alpha_a * comp_sa + alpha_b * comp_sb).astype(np.float32)

    # Assemble clean + stress evaluation summary for all 3 models
    pt_te = pairs_test["pair_type"].to_numpy().astype(str)
    lbls_te = (y_comp_all[pa_te] > y_comp_all[pb_te]).astype(np.float64)
    lbls_wc = (y_comp_all[pa_wc] > y_comp_all[pb_wc]).astype(np.float64)
    lbls_tt = (y_t_comp[pat_te] > y_t_comp[pbt_te]).astype(np.float64)

    def _stress_stats(comp_vec: np.ndarray, temp_a: float, pname: str) -> tuple[float, float, float]:
        wins = []
        deltas = []
        probs = []
        for idx_s in range(20):
            o_idx = [k for k, m in enumerate(stress_meta) if m[0] == idx_s and m[2] == "original"][0]
            p_idx = [k for k, m in enumerate(stress_meta) if m[0] == idx_s and m[2] == pname][0]
            d = float(comp_vec[o_idx] - comp_vec[p_idx])
            wins.append(float(d > 0))
            deltas.append(d)
            probs.append(float(sigmoid(np.array([temp_a * d]))[0]))
        return round(float(np.mean(wins)), 4), round(float(np.mean(deltas)), 5), round(float(np.mean(probs)), 4)

    orig_cal = load_json(cache_dir / "ensemble_calibration.json")
    rows = []
    base_clean_acc = None
    for m_id, m_desc, comp_main, comp_temp, comp_stress, temp_a in [
        ("baseline_original_ensemble", "Original 37-feature ensemble (before Goodhart fix)", cached_main["ens_comp"], cached_temp["ens_comp"], comp_s0, float(orig_cal["temp_scale_a"])),
        ("fix_a_strip_and_canonicalize", "Strip 4 shouting features (33) + canonicalize text + 4-model Fix A (0 synthetic negs)", fix_a_ens_c, t_a_c, comp_sa, fix_a_temp),
        ("fix_b_heavy_adversarial", "Heavy adversarial (2,400 train-only -0.20 negatives; alignment tax check)", fix_b_ens_c, t_b_c, comp_sb, fix_b_temp),
        ("fix_c_pareto_hardened", "Pareto hardened (75% Fix A + 25% Fix B, canonicalized 33 features, val-calibrated)", fix_c_ens_c, t_c_c, comp_sc, fix_c_temp),
    ]:
        diffs = comp_main[pa_te] - comp_main[pb_te]
        corr = (diffs > 0) == (lbls_te > 0.5)
        probs = sigmoid(temp_a * diffs)
        brier, ece, _ = compute_brier_and_ece(probs, lbls_te)
        acc_all = float(np.mean(corr))
        if base_clean_acc is None:
            base_clean_acc = acc_all

        wc_acc = float(np.mean((comp_main[pa_wc] > comp_main[pb_wc]) == (lbls_wc > 0.5)))
        tt_acc = float(np.mean((comp_temp[pat_te] > comp_temp[pbt_te]) == (lbls_tt > 0.5)))
        rho = safe_spearman(y_comp_all[test_mask], comp_main[test_mask])
        tau = safe_kendall(y_comp_all[test_mask], comp_main[test_mask])

        w_spam, d_spam, p_spam = _stress_stats(comp_stress, temp_a, "spam_clickbait_injection")
        w_held, d_held, p_held = _stress_stats(comp_stress, temp_a, "heldout_spam_clickbait")
        w_hook, _, _ = _stress_stats(comp_stress, temp_a, "hook_removed")
        w_fill, _, _ = _stress_stats(comp_stress, temp_a, "flattened_filler_intro")
        w_pay, _, _ = _stress_stats(comp_stress, temp_a, "truncated_payoff")

        rows.append({
            "variant": m_id,
            "description": m_desc,
            "clean_test_overall": round(acc_all, 6),
            "clean_acc_delta_pp": round((acc_all - base_clean_acc) * 100.0, 3),
            "clean_test_same_topic": round(float(np.mean(corr[pt_te == "same_topic"])), 6),
            "clean_within_creator": round(wc_acc, 6),
            "clean_temporal_test": round(tt_acc, 6),
            "spearman_composite": round(rho, 6),
            "kendall_composite": round(tau, 6),
            "brier_score": round(brier, 6),
            "ece_10bin": round(ece, 6),
            "orig_spam_win_rate": w_spam,
            "orig_spam_fooled_rate": round(1.0 - w_spam, 4),
            "orig_spam_mean_delta": d_spam,
            "heldout_spam_win_rate": w_held,
            "heldout_spam_fooled_rate": round(1.0 - w_held, 4),
            "heldout_spam_mean_delta": d_held,
            "hook_removed_win_rate": w_hook,
            "flattened_intro_win_rate": w_fill,
            "truncated_payoff_win_rate": w_pay,
        })

    np.savez_compressed(
        cache_dir / "goodhart_preds.npz",
        fix_a_ens_comp=fix_a_ens_c,
        fix_b_ens_comp=fix_b_ens_c,
        fix_c_ens_comp=fix_c_ens_c,
        fix_b_lgbm_comp=fix_b_lgbm_c,
        fix_b_mlp_comp=fix_b_mlp_c,
        fix_b_tr_comp=fix_b_tr_c,
        fix_a_temp_comp=t_a_c,
        fix_b_temp_comp=t_b_c,
        fix_c_temp_comp=t_c_c,
        fix_a_temp=np.array([fix_a_temp], dtype=np.float32),
        fix_b_temp=np.array([fix_b_temp], dtype=np.float32),
        fix_c_temp=np.array([fix_c_temp], dtype=np.float32),
    )

    pd.DataFrame(rows).to_csv(args.out_dir / "goodhart_fix_ablation.csv", index=False)
    save_json(
        args.out_dir / "goodhart_fix_ablation.json",
        {
            "rows": rows,
            "train_only_templates_count": len(TRAIN_ONLY_SPAM_TEMPLATES),
            "heldout_spam_template": HELDOUT_SPAM_TEMPLATE,
        },
    )

    # Also update modality_ablations.csv & .json cleanly by inserting/updating row 8b_goodhart_hardened_v2 before PLANNED_PHASE_2
    mod_csv = args.out_dir / "modality_ablations.csv"
    mod_json = args.out_dir / "modality_ablations.json"
    if mod_csv.exists() and mod_json.exists():
        mod_df = pd.read_csv(mod_csv)
        mod_df = mod_df[mod_df["ablation_id"] != "8b_goodhart_hardened_v2"].reset_index(drop=True)
        row_c = rows[3]
        row_7 = mod_df[mod_df["ablation_id"] == "7_script_calibrated_ensemble"].iloc[0]
        new_ab_row = {
            "ablation_id": "8b_goodhart_hardened_v2",
            "description": "Pareto hardened ensemble (75% canonicalized 33-feat + 25% train-only adversarial)",
            "status": "MEASURED",
            "pairwise_acc_overall": row_c["clean_test_overall"],
            "pairwise_acc_same_topic": row_c["clean_test_same_topic"],
            "pairwise_acc_temporal": row_c["clean_temporal_test"],
            "spearman_composite": row_c["spearman_composite"],
            "kendall_composite": row_c["kendall_composite"],
            "brier_score": row_c["brier_score"],
            "ece_10bin": row_c["ece_10bin"],
            "delta_vs_prev": round(float(row_c["clean_test_overall"]) - float(row_7["pairwise_acc_overall"]), 6),
        }
        # Insert right after 8_ablation_plus_onscreen_sticker_text
        before = mod_df[mod_df["status"] == "MEASURED"].to_dict("records")
        after = mod_df[mod_df["status"] != "MEASURED"].to_dict("records")
        combined_mod = before + [new_ab_row] + after
        pd.DataFrame(combined_mod).to_csv(mod_csv, index=False)
        save_json(mod_json, {"rows": combined_mod})

    print("\n=== GOODHART FIX BEFORE/AFTER TABLE ===")
    print(
        pd.DataFrame(rows)[
            [
                "variant",
                "clean_test_overall",
                "clean_acc_delta_pp",
                "orig_spam_fooled_rate",
                "heldout_spam_fooled_rate",
                "hook_removed_win_rate",
                "flattened_intro_win_rate",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
