#!/usr/bin/env python3
"""Finalize TinyVir-Sc-v1.1.0 ensemble on Dell using saved Model A artifacts + Colab-trained Model B transformer."""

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
from scipy.stats import spearmanr
from transformers import AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import HEAD_NAMES, TARGET_COLS, compute_composite_np, compute_pairwise_metrics, load_json, save_json
from eval_confounder_and_calibration import compute_brier_and_ece, fit_temperature_scaler, sigmoid
from features import apply_standardizer, extract_hardened_features_matrix
from train_baseline_lgbm import BGEPairwiseMLP
from train_neural_ranker import NeuralMultiHeadRanker, predict_scripts


def _vid_pair_pos(df: pd.DataFrame, pairs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vmap = {str(v): i for i, v in enumerate(df["video_id"].astype(str).tolist())}
    pa = np.array([vmap[str(v)] for v in pairs_df["video_id_a"].tolist()], dtype=np.int64)
    pb = np.array([vmap[str(v)] for v in pairs_df["video_id_b"].tolist()], dtype=np.int64)
    return pa, pb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = args.root / ".hf_cache"
    os.environ["HF_HOME"] = str(cache_dir)

    data_dir = args.root / "data" / "lingbow_processed"
    out_dir = args.root / "models" / "tinyvir_sc_v1_1_0"

    df = pd.read_parquet(data_dir / "lingbow_scripts.parquet")
    emb = np.load(data_dir / "bge_small_canon_embeddings.npy").astype(np.float32)
    pairs_va = pd.read_parquet(data_dir / "pairs_val.parquet")
    pairs_te = pd.read_parquet(data_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(data_dir / "pairs_within_creator_test.parquet")

    std_stats = load_json(out_dir / "feature_standardizer.json")
    canon_texts = df["canon_transcript"].astype(str).tolist()
    std_f = apply_standardizer(extract_hardened_features_matrix(canon_texts), std_stats).astype(np.float32)
    X_all = np.hstack([emb, std_f]).astype(np.float32)

    y_comp = df["y_composite"].to_numpy(dtype=np.float32)
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()
    pa_va, pb_va = _vid_pair_pos(df, pairs_va)
    pa_te, pb_te = _vid_pair_pos(df, pairs_te)
    wa, wb = _vid_pair_pos(df, pairs_wc)

    # Load Model A artifacts
    naive_m = joblib.load(out_dir / "naive_raw_views_lgbm.joblib")
    pred_naive = naive_m.predict(X_all).astype(np.float32)

    lgbm_dir = out_dir / "model_a_lgbm"
    pred_lgbm_h = np.column_stack([
        np.clip(lgb.Booster(model_file=str(lgbm_dir / f"lgbm_{h}.txt")).predict(X_all), 0.0, 1.0)
        for h in HEAD_NAMES
    ]).astype(np.float32)
    pred_lgbm = compute_composite_np(pred_lgbm_h)

    rk_raw = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt")).predict(X_all).astype(np.float32)
    rk_mu, rk_sd = float(np.mean(rk_raw[va_mask])), float(np.std(rk_raw[va_mask]) + 1e-6)
    pred_rk = sigmoid((rk_raw - rk_mu) / rk_sd).astype(np.float32)

    mlp_ckpt = torch.load(out_dir / "bge_mlp.pt", map_location=device, weights_only=True)
    mlp = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"]).to(device)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()
    with torch.no_grad():
        pred_mlp_h = mlp(torch.from_numpy(X_all).to(device)).cpu().numpy()
    pred_mlp = compute_composite_np(pred_mlp_h)

    # Predict only val + test (10,854 scripts instead of 48,927 -> 4.5x faster!) and cache to disk
    vt_mask = va_mask | te_mask
    vt_idx = np.where(vt_mask)[0]
    tr_cache = out_dir / "tr_preds_val_test.npz"
    if tr_cache.exists():
        pred_tr_h = np.load(tr_cache)["pred_tr_h"]
        print(f"[Finalize] Loaded cached {tr_cache}")
    else:
        tr_dir = out_dir / "model_b_transformer"
        tr_ckpt = torch.load(tr_dir / "model.pt", map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(str(tr_dir / "tokenizer"))
        tr = NeuralMultiHeadRanker(
            model_name=tr_ckpt["model_name"],
            num_text_features=tr_ckpt["num_text_features"],
            hidden_proj=tr_ckpt["hidden_proj"],
            dropout=tr_ckpt["dropout"],
            gradient_checkpointing=False,
        ).to(device)
        tr.load_state_dict(tr_ckpt["state_dict"])
        tr.eval()
        print(f"[Finalize] Predicting {len(vt_idx)} val+test scripts with Colab-trained {tr_ckpt['model_name']} on {device}...")
        vt_texts = [canon_texts[i] for i in vt_idx]
        vt_h = predict_scripts(tr, tok, vt_texts, std_f[vt_idx], device, max_length=int(tr_ckpt["max_length"]), batch_size=32)
        pred_tr_h = np.zeros((len(df), len(HEAD_NAMES)), dtype=np.float32)
        pred_tr_h[vt_idx] = vt_h
        np.savez_compressed(tr_cache, pred_tr_h=pred_tr_h)
        del tr
        torch.cuda.empty_cache()
    pred_tr = compute_composite_np(pred_tr_h)

    # Fit ensemble weights + temperature strictly on val
    comps_mat = np.column_stack([pred_lgbm, pred_rk, pred_mlp, pred_tr]).astype(np.float64)
    diff_va = comps_mat[pa_va] - comps_mat[pb_va]
    lbl_va = (y_comp[pa_va] > y_comp[pb_va]).astype(np.float64)

    def _nll(params: np.ndarray) -> float:
        raw_w = np.exp(params[:4] - np.max(params[:4]))
        w = raw_w / np.sum(raw_w)
        temp = float(np.exp(np.clip(params[4], -2.0, 4.0)))
        p = np.clip(sigmoid(temp * (diff_va @ w)), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(lbl_va * np.log(p) + (1.0 - lbl_va) * np.log(1.0 - p)))

    res = minimize(_nll, x0=np.array([0.0, -0.5, -0.5, 0.3, 1.5]), method="Nelder-Mead", options={"maxiter": 600})
    w_raw = np.exp(res.x[:4] - np.max(res.x[:4]))
    w_opt = (w_raw / np.sum(w_raw)).astype(np.float64)
    temp_opt = float(np.exp(np.clip(res.x[4], -2.0, 4.0)))
    pred_ens = (comps_mat @ w_opt).astype(np.float32)

    t_scales = {
        "naive": round(fit_temperature_scaler(pred_naive[pa_va] - pred_naive[pb_va], lbl_va), 6),
        "lgbm": round(fit_temperature_scaler(pred_lgbm[pa_va] - pred_lgbm[pb_va], lbl_va), 6),
        "rk": round(fit_temperature_scaler(pred_rk[pa_va] - pred_rk[pb_va], lbl_va), 6),
        "mlp": round(fit_temperature_scaler(pred_mlp[pa_va] - pred_mlp[pb_va], lbl_va), 6),
        "tr": round(fit_temperature_scaler(pred_tr[pa_va] - pred_tr[pb_va], lbl_va), 6),
    }

    lbl_te = (y_comp[pa_te] > y_comp[pb_te]).astype(np.float64)
    lbl_wc = (y_comp[wa] > y_comp[wb]).astype(np.float64)
    pt_te = pairs_te["pair_type"].to_numpy()
    metrics = []
    for name, vec, ts in [
        ("baseline_naive_raw_views_lgbm", pred_naive, t_scales["naive"]),
        ("model_a_lgbm_5head", pred_lgbm, t_scales["lgbm"]),
        ("model_a_lambdarank", pred_rk, t_scales["rk"]),
        ("model_a_bge_mlp", pred_mlp, t_scales["mlp"]),
        ("model_b_transformer", pred_tr, t_scales["tr"]),
        ("tinyvir_sc_v1_1_0_ensemble", pred_ens, temp_opt),
    ]:
        pw = compute_pairwise_metrics(y_comp[pa_te], y_comp[pb_te], vec[pa_te], vec[pb_te], pair_types=pt_te)
        gap_mask = np.abs(y_comp[pa_te] - y_comp[pb_te]) >= 0.30
        gap_acc = float(np.mean((vec[pa_te[gap_mask]] > vec[pb_te[gap_mask]]) == (y_comp[pa_te[gap_mask]] > y_comp[pb_te[gap_mask]]))) if np.any(gap_mask) else 0.0
        brier, ece, _ = compute_brier_and_ece(sigmoid(ts * (vec[pa_te] - vec[pb_te])), lbl_te)
        wc_acc = float(np.mean((vec[wa] > vec[wb]) == (lbl_wc > 0.5)))
        rho = float(spearmanr(y_comp[te_mask], vec[te_mask]).statistic)
        row = {
            "model": name,
            "pw_overall": round(float(pw["pairwise_overall"]), 6),
            "pw_same_topic": round(float(pw.get("pairwise_same_topic", 0.0)), 6),
            "pw_cross_topic": round(float(pw.get("pairwise_cross_topic", 0.0)), 6),
            "pw_gap_ge_030": round(gap_acc, 6),
            "pw_within_creator": round(wc_acc, 6),
            "brier": round(float(brier), 6),
            "ece": round(float(ece), 6),
            "spearman_composite": round(rho, 6),
        }
        print("[Test]", row)
        metrics.append(row)

    cfg = {
        "model_version": "TinyVir-Sc-v1.1.0",
        "training_dataset": "lingbow/tiktok-video-engagement-200k (48,927 scripts, exact day-14, follower-normalized)",
        "weights": {
            "lgbm": round(float(w_opt[0]), 6),
            "lambdarank": round(float(w_opt[1]), 6),
            "bge_mlp": round(float(w_opt[2]), 6),
            "transformer": round(float(w_opt[3]), 6),
        },
        "temp_scale_a": round(temp_opt, 6),
        "rk_norm": {"mean": round(rk_mu, 6), "std": round(rk_sd, 6)},
        "val_temp_scales": t_scales,
        "test_metrics": metrics,
        "transformer_trained_on": "Colab L4 GPU (200K balanced pairs, AMP BF16/FP16)",
        "finalize_sec": round(time.time() - t0, 1),
    }
    save_json(out_dir / "ensemble_config.json", cfg)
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
    print(f"[Done] Saved ensemble_config.json & lingbow_all_preds.npz | weights={cfg['weights']} temp={cfg['temp_scale_a']}")


if __name__ == "__main__":
    main()
