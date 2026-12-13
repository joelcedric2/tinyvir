#!/usr/bin/env python3
"""Train TinyVir-Sc-v1.1.0 on lingbow/tiktok-video-engagement-200k (creator-disjoint, exact day-14, follower-normalized).

Goodhart-hardened by default: uses `canonicalize_script_text` + 33 hardened features (`extract_hardened_features_matrix`).
Saves all checkpoints, standardizers, ensemble weights, and validation Platt temperature to
`/home/cedricjoel2/tinyvir/models/tinyvir_sc_v1_1_0/`.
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
from scipy.optimize import minimize
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    HEAD_NAMES,
    MultiHeadHybridLoss,
    TARGET_COLS,
    compute_composite_np,
    compute_pairwise_metrics,
    compute_spearman_metrics,
    map_pair_indices_to_positions,
    save_json,
)
from eval_confounder_and_calibration import compute_brier_and_ece, fit_temperature_scaler, sigmoid
from features import apply_standardizer, extract_hardened_features_matrix, fit_standardizer
from train_baseline_lgbm import BGEPairwiseMLP
from train_neural_ranker import LengthBucketBatchSampler, NeuralMultiHeadRanker, predict_scripts


def _vid_pair_pos(df: pd.DataFrame, pairs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vmap = {str(v): i for i, v in enumerate(df["video_id"].astype(str).tolist())}
    pa = np.array([vmap[str(v)] for v in pairs_df["video_id_a"].tolist()], dtype=np.int64)
    pb = np.array([vmap[str(v)] for v in pairs_df["video_id_b"].tolist()], dtype=np.int64)
    return pa, pb


def _eval_comp(
    name: str,
    df: pd.DataFrame,
    mask: np.ndarray,
    comp_all: np.ndarray,
    pairs_df: pd.DataFrame,
    wc_pairs_df: pd.DataFrame | None = None,
    temp_a: float = 1.0,
) -> dict[str, float]:
    y_comp = df["y_composite"].to_numpy(dtype=np.float32)
    pa, pb = _vid_pair_pos(df, pairs_df)
    pt = pairs_df["pair_type"].to_numpy()
    pw = compute_pairwise_metrics(y_comp[pa], y_comp[pb], comp_all[pa], comp_all[pb], pair_types=pt)
    diffs = comp_all[pa] - comp_all[pb]
    lbls = (y_comp[pa] > y_comp[pb]).astype(np.float64)
    brier, ece, _ = compute_brier_and_ece(sigmoid(temp_a * diffs), lbls)
    from scipy.stats import spearmanr
    rho = float(spearmanr(y_comp[mask], comp_all[mask]).statistic)
    out = {
        "model": name,
        "pw_overall": round(float(pw["overall"]), 6),
        "pw_same_topic": round(float(pw.get("same_topic", 0.0)), 6),
        "pw_cross_topic": round(float(pw.get("cross_topic", 0.0)), 6),
        "pw_gap_ge_030": round(float(pw.get("gap_ge_030", 0.0)), 6),
        "brier": round(float(brier), 6),
        "ece": round(float(ece), 6),
        "spearman_composite": round(rho, 6),
    }
    if wc_pairs_df is not None and len(wc_pairs_df) > 0:
        wa, wb = _vid_pair_pos(df, wc_pairs_df)
        out["pw_within_creator"] = round(float(np.mean((comp_all[wa] > comp_all[wb]) == (y_comp[wa] > y_comp[wb]))), 6)
    print(f"[Eval] {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    parser.add_argument("--tr_pairs_transformer", type=int, default=60000)
    parser.add_argument("--tr_epochs_mlp", type=int, default=6)
    parser.add_argument("--max_len_tr", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = args.root / "data" / "lingbow_processed"
    out_dir = args.root / "models" / "tinyvir_sc_v1_1_0"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.root / ".hf_cache"
    os.environ["HF_HOME"] = str(cache_dir)

    df = pd.read_parquet(data_dir / "lingbow_scripts.parquet")
    emb = np.load(data_dir / "bge_small_canon_embeddings.npy").astype(np.float32)
    pairs_tr = pd.read_parquet(data_dir / "pairs_train.parquet")
    pairs_va = pd.read_parquet(data_dir / "pairs_val.parquet")
    pairs_te = pd.read_parquet(data_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(data_dir / "pairs_within_creator_test.parquet")

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()
    y_all = df[list(TARGET_COLS)].to_numpy(dtype=np.float32)
    y_comp = df["y_composite"].to_numpy(dtype=np.float32)

    pa_tr, pb_tr = _vid_pair_pos(df, pairs_tr)
    pa_va, pb_va = _vid_pair_pos(df, pairs_va)
    pa_te, pb_te = _vid_pair_pos(df, pairs_te)

    print(f"[Features] Extracting 33 hardened features for {len(df)} scripts...")
    raw_f = extract_hardened_features_matrix(df["canon_transcript"].astype(str).tolist())
    std_stats = fit_standardizer(raw_f[tr_mask])
    std_f = apply_standardizer(raw_f, std_stats)
    save_json(out_dir / "feature_standardizer.json", std_stats)
    X_all = np.hstack([emb, std_f]).astype(np.float32)

    # ------------------------------------------------------------------
    # 0. Confounder Baseline: Naive Raw Views LightGBM
    # ------------------------------------------------------------------
    print("[Train] 0. baseline_naive_raw_views_lgbm...")
    y_views = np.log1p(df["play_count"].to_numpy(dtype=np.float32))
    naive_m = lgb.LGBMRegressor(
        n_estimators=800, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.7,
        random_state=args.seed, n_jobs=-1, verbose=-1,
    )
    naive_m.fit(
        X_all[tr_mask], y_views[tr_mask],
        eval_set=[(X_all[va_mask], y_views[va_mask])],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    pred_naive = naive_m.predict(X_all).astype(np.float32)
    joblib.dump(naive_m, out_dir / "naive_raw_views_lgbm.joblib")

    # ------------------------------------------------------------------
    # 1. Model A1: 5-Head Rate-Normalized & Follower-Normalized LightGBM
    # ------------------------------------------------------------------
    print("[Train] 1. model_a_lgbm (5 heads)...")
    lgbm_dir = out_dir / "model_a_lgbm"
    lgbm_dir.mkdir(parents=True, exist_ok=True)
    pred_lgbm_h = np.zeros((len(df), len(HEAD_NAMES)), dtype=np.float32)
    for hi, h in enumerate(HEAD_NAMES):
        reg = lgb.LGBMRegressor(
            n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=2.0,
            random_state=args.seed + hi, n_jobs=-1, verbose=-1,
        )
        reg.fit(
            X_all[tr_mask], y_all[tr_mask, hi],
            eval_set=[(X_all[va_mask], y_all[va_mask, hi])],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        reg.booster_.save_model(str(lgbm_dir / f"lgbm_{h}.txt"))
        pred_lgbm_h[:, hi] = np.clip(reg.predict(X_all), 0.0, 1.0).astype(np.float32)
    pred_lgbm = compute_composite_np(pred_lgbm_h)

    # ------------------------------------------------------------------
    # 2. Model A2: LightGBM LambdaRank (grouped by topic)
    # ------------------------------------------------------------------
    print("[Train] 2. model_a_lambdarank...")
    tr_df_s = df.loc[tr_mask].copy()
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    order_tr = np.argsort(tr_df_s["topic"].astype(str).to_numpy())
    order_va = np.argsort(df.loc[va_mask, "topic"].astype(str).to_numpy())
    grp_tr = np.unique(tr_df_s["topic"].astype(str).to_numpy()[order_tr], return_counts=True)[1]
    grp_va = np.unique(df.loc[va_mask, "topic"].astype(str).to_numpy()[order_va], return_counts=True)[1]
    rel_tr = np.floor(y_comp[tr_idx[order_tr]] * 10.0).astype(np.int32).clip(0, 9)
    rel_va = np.floor(y_comp[va_idx[order_va]] * 10.0).astype(np.int32).clip(0, 9)
    rk = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=800, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0, random_state=args.seed, n_jobs=-1, verbose=-1,
    )
    rk.fit(
        X_all[tr_idx[order_tr]], rel_tr, group=grp_tr,
        eval_set=[(X_all[va_idx[order_va]], rel_va)], eval_group=[grp_va],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    rk.booster_.save_model(str(lgbm_dir / "lgbm_lambdarank.txt"))
    rk_raw = rk.predict(X_all).astype(np.float32)
    rk_mu, rk_sd = float(np.mean(rk_raw[va_mask])), float(np.std(rk_raw[va_mask]) + 1e-6)
    pred_rk = sigmoid((rk_raw - rk_mu) / rk_sd).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Model A3: PyTorch BGEPairwiseMLP (200K pairs)
    # ------------------------------------------------------------------
    print("[Train] 3. model_a_bge_mlp (200K pairs)...")
    mlp = BGEPairwiseMLP(in_dim=X_all.shape[1], hidden_dim=256, dropout=0.25).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=2e-2)
    crit = MultiHeadHybridLoss()
    ds_mlp = TensorDataset(
        torch.from_numpy(pa_tr.astype(np.int64)),
        torch.from_numpy(pb_tr.astype(np.int64)),
    )
    dl_mlp = DataLoader(ds_mlp, batch_size=512, shuffle=True, drop_last=False)
    X_t = torch.from_numpy(X_all).to(device)
    Y_t = torch.from_numpy(y_all).to(device)
    YC_t = torch.from_numpy(y_comp).to(device)

    best_va_acc = -1.0
    best_mlp_state = None
    for ep in range(args.tr_epochs_mlp):
        mlp.train()
        for bia, bib in dl_mlp:
            bia, bib = bia.to(device), bib.to(device)
            opt.zero_grad()
            pa_out = mlp(X_t[bia])
            pb_out = mlp(X_t[bib])
            loss, _ = crit(pa_out, pb_out, Y_t[bia], Y_t[bib], YC_t[bia], YC_t[bib])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()
        mlp.eval()
        with torch.no_grad():
            p_h = mlp(X_t).cpu().numpy()
            p_c = compute_composite_np(p_h)
            va_acc = float(np.mean((p_c[pa_va] > p_c[pb_va]) == (y_comp[pa_va] > y_comp[pb_va])))
            print(f"  [MLP ep {ep+1}/{args.tr_epochs_mlp}] val_pw_acc={va_acc:.4f}")
            if va_acc > best_va_acc:
                best_va_acc = va_acc
                best_mlp_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(best_mlp_state)
    mlp.eval()
    with torch.no_grad():
        pred_mlp_h = mlp(X_t).cpu().numpy()
    pred_mlp = compute_composite_np(pred_mlp_h)
    torch.save(
        {"state_dict": best_mlp_state, "in_dim": int(X_all.shape[1]), "hidden_dim": 256, "dropout": 0.25},
        out_dir / "bge_mlp.pt",
    )

    # ------------------------------------------------------------------
    # 4. Model B: Fine-tuned distilroberta-base (FP32, length-bucketed)
    # ------------------------------------------------------------------
    print(f"[Train] 4. model_b_transformer (distilroberta-base, {args.tr_pairs_transformer} pairs, FP32)...")
    model_name = "distilroberta-base"
    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
    canon_texts = df["canon_transcript"].astype(str).tolist()
    enc_lens = np.array([len(tok(t, truncation=True, max_length=args.max_len_tr)["input_ids"]) for t in canon_texts], dtype=np.int32)

    sub_rng = np.random.default_rng(args.seed)
    tr_sel = sub_rng.choice(len(pa_tr), size=min(args.tr_pairs_transformer, len(pa_tr)), replace=False)
    pa_tr_s, pb_tr_s = pa_tr[tr_sel], pb_tr[tr_sel]
    pair_max_lens = np.maximum(enc_lens[pa_tr_s], enc_lens[pb_tr_s])
    sampler = LengthBucketBatchSampler(pair_max_lens, batch_size=8, seed=args.seed)

    tr_model = NeuralMultiHeadRanker(
        model_name=model_name,
        num_text_features=std_f.shape[1],
        hidden_proj=256,
        dropout=0.15,
        gradient_checkpointing=True,
    ).to(device)
    opt_tr = torch.optim.AdamW(
        [
            {"params": tr_model.encoder.parameters(), "lr": 2e-5, "weight_decay": 0.01},
            {"params": tr_model.head.parameters(), "lr": 2e-4, "weight_decay": 0.01},
        ]
    )
    grad_accum = 4
    total_steps = max(1, len(sampler) // grad_accum)
    sched = get_cosine_schedule_with_warmup(opt_tr, int(0.08 * total_steps), total_steps)
    crit_tr = MultiHeadHybridLoss()

    t_tr0 = time.time()
    tr_model.train()
    opt_tr.zero_grad()
    running_loss = 0.0
    n_batches = 0
    for step_i, batch_idxs in enumerate(sampler):
        ia = pa_tr_s[batch_idxs]
        ib = pb_tr_s[batch_idxs]
        ta = [canon_texts[k] for k in ia]
        tb = [canon_texts[k] for k in ib]
        ea = tok(ta, padding=True, truncation=True, max_length=args.max_len_tr, return_tensors="pt")
        eb = tok(tb, padding=True, truncation=True, max_length=args.max_len_tr, return_tensors="pt")
        fa = torch.from_numpy(std_f[ia]).to(device)
        fb = torch.from_numpy(std_f[ib]).to(device)
        out_a = tr_model(ea["input_ids"].to(device), ea["attention_mask"].to(device), fa)
        out_b = tr_model(eb["input_ids"].to(device), eb["attention_mask"].to(device), fb)
        loss, _ = crit_tr(out_a, out_b, Y_t[ia], Y_t[ib], YC_t[ia], YC_t[ib])
        (loss / grad_accum).backward()
        running_loss += float(loss.item())
        n_batches += 1
        if (step_i + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(tr_model.parameters(), 1.0)
            opt_tr.step()
            sched.step()
            opt_tr.zero_grad()
        if (step_i + 1) % 1000 == 0:
            print(f"  [Transformer] batch {step_i+1}/{len(sampler)} loss={running_loss/max(1,n_batches):.4f} elapsed={time.time()-t_tr0:.0f}s")
            running_loss, n_batches = 0.0, 0

    print(f"[Transformer] Finished training in {time.time()-t_tr0:.1f}s. Predicting all {len(df)} scripts...")
    pred_tr_h = predict_scripts(tr_model, tok, canon_texts, std_f, device, max_length=args.max_len_tr, batch_size=64)
    pred_tr = compute_composite_np(pred_tr_h)

    tr_dir = out_dir / "model_b_transformer"
    tr_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in tr_model.state_dict().items()},
            "model_name": model_name,
            "num_text_features": int(std_f.shape[1]),
            "hidden_proj": 256,
            "dropout": 0.15,
            "max_length": args.max_len_tr,
        },
        tr_dir / "model.pt",
    )
    tok.save_pretrained(str(tr_dir / "tokenizer"))
    del tr_model
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Fit Ensemble Weights & Platt Temperature strictly on `val`
    # ------------------------------------------------------------------
    comps_mat = np.column_stack([pred_lgbm, pred_rk, pred_mlp, pred_tr]).astype(np.float64)
    diff_va = comps_mat[pa_va] - comps_mat[pb_va]
    lbl_va = (y_comp[pa_va] > y_comp[pb_va]).astype(np.float64)

    def _nll(params: np.ndarray) -> float:
        raw_w = np.exp(params[:4] - np.max(params[:4]))
        w = raw_w / np.sum(raw_w)
        temp = float(np.exp(np.clip(params[4], -2.0, 4.0)))
        z = temp * (diff_va @ w)
        p = np.clip(sigmoid(z), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(lbl_va * np.log(p) + (1.0 - lbl_va) * np.log(1.0 - p)))

    opt_res = minimize(_nll, x0=np.array([0.0, -0.5, -0.5, 0.3, 1.5]), method="Nelder-Mead", options={"maxiter": 600})
    w_raw = np.exp(opt_res.x[:4] - np.max(opt_res.x[:4]))
    w_opt = (w_raw / np.sum(w_raw)).astype(np.float64)
    temp_opt = float(np.exp(np.clip(opt_res.x[4], -2.0, 4.0)))
    pred_ens = (comps_mat @ w_opt).astype(np.float32)

    # Also fit per-model temp on val for fair Brier/ECE
    t_naive = fit_temperature_scaler(pred_naive[pa_va] - pred_naive[pb_va], lbl_va)
    t_lgbm = fit_temperature_scaler(pred_lgbm[pa_va] - pred_lgbm[pb_va], lbl_va)
    t_rk = fit_temperature_scaler(pred_rk[pa_va] - pred_rk[pb_va], lbl_va)
    t_mlp = fit_temperature_scaler(pred_mlp[pa_va] - pred_mlp[pb_va], lbl_va)
    t_tr = fit_temperature_scaler(pred_tr[pa_va] - pred_tr[pb_va], lbl_va)

    results = [
        _eval_comp("baseline_naive_raw_views_lgbm", df, te_mask, pred_naive, pairs_te, pairs_wc, t_naive),
        _eval_comp("model_a_lgbm_5head", df, te_mask, pred_lgbm, pairs_te, pairs_wc, t_lgbm),
        _eval_comp("model_a_lambdarank", df, te_mask, pred_rk, pairs_te, pairs_wc, t_rk),
        _eval_comp("model_a_bge_mlp", df, te_mask, pred_mlp, pairs_te, pairs_wc, t_mlp),
        _eval_comp("model_b_transformer", df, te_mask, pred_tr, pairs_te, pairs_wc, t_tr),
        _eval_comp("tinyvir_sc_v1_1_0_ensemble", df, te_mask, pred_ens, pairs_te, pairs_wc, temp_opt),
    ]

    ens_cfg = {
        "model_version": "TinyVir-Sc-v1.1.0",
        "training_dataset": "lingbow/tiktok-video-engagement-200k (day-14 snapshot, follower-normalized)",
        "weights": {
            "lgbm": round(float(w_opt[0]), 6),
            "lambdarank": round(float(w_opt[1]), 6),
            "bge_mlp": round(float(w_opt[2]), 6),
            "transformer": round(float(w_opt[3]), 6),
        },
        "temp_scale_a": round(temp_opt, 6),
        "rk_norm": {"mean": round(rk_mu, 6), "std": round(rk_sd, 6)},
        "val_temp_scales": {
            "naive": round(t_naive, 6),
            "lgbm": round(t_lgbm, 6),
            "rk": round(t_rk, 6),
            "mlp": round(t_mlp, 6),
            "tr": round(t_tr, 6),
        },
        "test_metrics": results,
        "total_train_sec": round(time.time() - t0, 1),
    }
    save_json(out_dir / "ensemble_config.json", ens_cfg)

    np.savez_compressed(
        out_dir / "lingbow_all_preds.npz",
        naive_comp=pred_naive,
        lgbm_heads=pred_lgbm_h,
        lgbm_comp=pred_lgbm,
        rk_comp=pred_rk,
        mlp_heads=pred_mlp_h,
        mlp_comp=pred_mlp,
        tr_heads=pred_tr_h,
        tr_comp=pred_tr,
        ens_comp=pred_ens,
    )
    print(f"[Done] TinyVir-Sc-v1.1.0 saved to {out_dir} in {time.time() - t0:.1f}s")
    print("Ensemble weights:", ens_cfg["weights"], "temp_scale_a:", ens_cfg["temp_scale_a"])


if __name__ == "__main__":
    main()
