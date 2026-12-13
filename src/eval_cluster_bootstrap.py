#!/usr/bin/env python3
"""Cluster-Bootstrapped 95% Confidence Intervals across ALL 4 Benchmarks + Frontier (Step 3).

Resamples independent CREATORS / CHANNELS / VIDEOS with replacement (B = 1000),
NEVER naive i.i.d. pair resampling, so correlated pairs sharing creators/scripts
do not artificially shrink confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import compute_composite_np, load_json, map_pair_indices_to_positions, save_json
from eval_confounder_and_calibration import fit_temperature_scaler, sigmoid
from features import apply_standardizer, extract_features_matrix, fit_standardizer
from train_baseline_lgbm import BGEPairwiseMLP


def _weighted_brier_and_ece(probs: np.ndarray, labels: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    w_sum = max(1e-12, float(np.sum(weights)))
    brier = float(np.sum(weights * (probs - labels) ** 2) / w_sum)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        bw = weights[mask]
        bw_sum = float(np.sum(bw))
        if bw_sum <= 0:
            continue
        mp = float(np.sum(bw * probs[mask]) / bw_sum)
        my = float(np.sum(bw * labels[mask]) / bw_sum)
        ece += abs(mp - my) * (bw_sum / w_sum)
    return brier, ece


def cluster_bootstrap_pairs(
    cid_a: np.ndarray,
    cid_b: np.ndarray,
    n_clusters: int,
    correct: np.ndarray,
    probs: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    subsets: dict[str, np.ndarray] | None = None,
    B: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Two-way creator-cluster bootstrap for pairwise metrics, Brier, and ECE.

    For each replicate b, draw `n_clusters` creators with replacement -> multiplicity `w[c]`.
    Pair weight is `w[c_a] * w[c_b]` for cross-creator pairs, or `w[c_a]` for same-creator pairs.
    """
    rng = np.random.default_rng(seed)
    same_c = cid_a == cid_b
    corr_f = correct.astype(np.float64)

    res: dict[str, list[float]] = {"overall": []}
    if subsets:
        for k in subsets:
            res[k] = []
    if probs is not None and labels is not None:
        res["brier"] = []
        res["ece"] = []

    # Point estimates
    points: dict[str, float] = {"overall": float(np.mean(corr_f))}
    if subsets:
        for k, m in subsets.items():
            points[k] = float(np.mean(corr_f[m])) if np.any(m) else 0.5
    if probs is not None and labels is not None:
        pb, pe = _weighted_brier_and_ece(probs, labels, np.ones(len(probs), dtype=np.float64))
        points["brier"] = pb
        points["ece"] = pe

    for _ in range(B):
        draws = rng.integers(0, n_clusters, size=n_clusters)
        w = np.bincount(draws, minlength=n_clusters).astype(np.float64)
        pw = np.where(same_c, w[cid_a], w[cid_a] * w[cid_b])
        tot_w = float(np.sum(pw))
        if tot_w <= 0:
            continue
        res["overall"].append(float(np.sum(pw * corr_f) / tot_w))
        if subsets:
            for k, m in subsets.items():
                sw = float(np.sum(pw[m]))
                if sw > 0:
                    res[k].append(float(np.sum(pw[m] * corr_f[m]) / sw))
        if probs is not None and labels is not None:
            bb, ee = _weighted_brier_and_ece(probs, labels, pw)
            res["brier"].append(bb)
            res["ece"].append(ee)

    out: dict[str, tuple[float, float, float]] = {}
    for k, vals in res.items():
        arr = np.asarray(vals, dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = (round(points[k], 6), round(float(lo), 6), round(float(hi), 6))
    return out


def cluster_bootstrap_spearman(
    cluster_ids: np.ndarray,
    n_clusters: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Creator-cluster bootstrap for Spearman rho on script-level predictions."""
    rng = np.random.default_rng(seed)
    pt = float(spearmanr(y_true, y_pred).statistic)
    if np.isnan(pt):
        pt = 0.0

    # Group indices by cluster
    groups: list[np.ndarray] = [np.where(cluster_ids == c)[0] for c in range(n_clusters)]
    vals = []
    for _ in range(B):
        sampled_c = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[c] for c in sampled_c if len(groups[c]) > 0])
        if len(idx) < 5:
            continue
        r = float(spearmanr(y_true[idx], y_pred[idx]).statistic)
        if not np.isnan(r):
            vals.append(r)
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return round(pt, 6), round(float(lo), 6), round(float(hi), 6)


def run_yt_bootstrap(
    yt_df: pd.DataFrame,
    yt_emb: np.ndarray,
    yt_preds_npz: np.lib.npyio.NpzFile,
    yt_naive: np.ndarray,
    yt_mlp: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Video-level stratified bootstrap (within channel) on Cedric's 89 scripted YouTube videos."""
    yt_s = yt_df[yt_df["transcript"].fillna("").str.strip().ne("")].copy().reset_index(drop=True)
    # Also compute 5-fold CV Ridge OOF predictions on frozen BGE + features.py
    raw_f = extract_features_matrix(yt_s["transcript"].astype(str).tolist())
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    y_ox = np.log1p(yt_s["channel_outlier_x"].to_numpy(dtype=np.float64))
    y_vw = np.log1p(yt_s["views"].to_numpy(dtype=np.float64))
    oof_ox = np.zeros(len(yt_s), dtype=np.float64)
    oof_vw = np.zeros(len(yt_s), dtype=np.float64)
    for tr_idx, va_idx in kf.split(yt_emb):
        std = fit_standardizer(raw_f[tr_idx])
        x_tr = np.hstack([yt_emb[tr_idx], apply_standardizer(raw_f[tr_idx], std)])
        x_va = np.hstack([yt_emb[va_idx], apply_standardizer(raw_f[va_idx], std)])
        m_ox = Ridge(alpha=25.0).fit(x_tr, y_ox[tr_idx])
        m_vw = Ridge(alpha=25.0).fit(x_tr, y_vw[tr_idx])
        oof_ox[va_idx] = m_ox.predict(x_va)
        oof_vw[va_idx] = m_vw.predict(x_va)

    ch = yt_s["channel_label"].astype(str).to_numpy()
    ch_names = sorted(np.unique(ch).tolist())
    ch_indices = {c: np.where(ch == c)[0] for c in ch_names}

    ox_true = yt_s["channel_outlier_x"].to_numpy(dtype=np.float64)
    vw_true = yt_s["views"].to_numpy(dtype=np.float64)
    ret_true = yt_s["averageViewPercentage"].to_numpy(dtype=np.float64)
    ret_valid = ~np.isnan(ret_true)

    def _within_ch_pw_acc(pred: np.ndarray, target: np.ndarray, idx_map: np.ndarray | None = None) -> float:
        # idx_map gives original video indices to skip identical resampled copies
        wins, tot = 0, 0
        for c in ch_names:
            m = np.where(ch == c if idx_map is None else ch[idx_map] == c)[0]
            for a_pos in range(len(m)):
                i = m[a_pos]
                for b_pos in range(a_pos + 1, len(m)):
                    j = m[b_pos]
                    if idx_map is not None and idx_map[i] == idx_map[j]:
                        continue
                    if target[i] == target[j]:
                        continue
                    tot += 1
                    if (pred[i] > pred[j]) == (target[i] > target[j]):
                        wins += 1
        return wins / max(1, tot)

    model_specs = [
        ("baseline_naive_raw_views_lgbm", yt_naive),
        ("model_pairwise_mlp", yt_mlp),
        ("model_calibrated_ensemble", yt_preds_npz["yt_ens_comp"]),
        ("in_domain_5fold_ridge_cv", oof_ox),
    ]

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for m_name, pred_vec in model_specs:
        pt_pw = _within_ch_pw_acc(pred_vec, ox_true)
        pt_rho_ox = float(spearmanr(ox_true, pred_vec).statistic)
        pt_rho_ret = float(spearmanr(ret_true[ret_valid], pred_vec[ret_valid]).statistic)
        pt_rho_vw = float(spearmanr(vw_true, pred_vec).statistic)

        b_pw, b_ox, b_ret, b_vw = [], [], [], []
        for _ in range(B):
            parts = [rng.choice(ch_indices[c], size=len(ch_indices[c]), replace=True) for c in ch_names]
            idx = np.concatenate(parts)
            b_pw.append(_within_ch_pw_acc(pred_vec[idx], ox_true[idx], idx_map=idx))
            r_ox = float(spearmanr(ox_true[idx], pred_vec[idx]).statistic)
            if not np.isnan(r_ox):
                b_ox.append(r_ox)
            rv = ~np.isnan(ret_true[idx])
            if np.sum(rv) >= 10:
                r_rt = float(spearmanr(ret_true[idx][rv], pred_vec[idx][rv]).statistic)
                if not np.isnan(r_rt):
                    b_ret.append(r_rt)
            r_vw = float(spearmanr(vw_true[idx], pred_vec[idx]).statistic)
            if not np.isnan(r_vw):
                b_vw.append(r_vw)

        for metric_name, pt, arr in [
            ("pw_within_channel_outlier_x", pt_pw, b_pw),
            ("spearman_outlier_x", pt_rho_ox, b_ox),
            ("spearman_averageViewPercentage", pt_rho_ret, b_ret),
            ("spearman_views", pt_rho_vw, b_vw),
        ]:
            lo, hi = np.percentile(np.asarray(arr, dtype=np.float64), [2.5, 97.5])
            rows.append({
                "benchmark": "split3_cedric_youtube",
                "metric": metric_name,
                "model": m_name,
                "point_estimate": round(pt, 6),
                "ci_95_low": round(float(lo), 6),
                "ci_95_high": round(float(hi), 6),
                "n_pairs_or_rows": len(yt_s),
                "n_clusters": len(yt_s),
                "cluster_unit": "video_stratified_by_channel",
            })
    return rows


def run_cross_niche_bootstrap(
    cn_df: pd.DataFrame,
    yt_preds_npz: np.lib.npyio.NpzFile,
    cn_naive: np.ndarray,
    cn_mlp: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Channel-cluster bootstrap on 211 Cross-Niche Shorts across 181 unique channels."""
    ch_ids_raw = cn_df["channel_id"].astype(str).tolist()
    uniq_ch = sorted(set(ch_ids_raw))
    ch_to_int = {c: i for i, c in enumerate(uniq_ch)}
    ch_int = np.array([ch_to_int[c] for c in ch_ids_raw], dtype=np.int64)
    n_ch = len(uniq_ch)

    ox = cn_df["outlier_x"].to_numpy(dtype=np.float64)
    cr = cn_df["comment_rate"].to_numpy(dtype=np.float64)
    lr = cn_df["like_rate"].to_numpy(dtype=np.float64)
    niche = cn_df["niche_tag"].astype(str).to_numpy()

    # Prebuild all distinct video pairs (i < j)
    ii, jj = np.triu_indices(len(cn_df), k=1)
    valid = ox[ii] != ox[jj]
    ii, jj = ii[valid], jj[valid]
    lbl_ox = (ox[ii] > ox[jj]).astype(np.float64)
    same_niche = niche[ii] == niche[jj]
    cid_a = ch_int[ii]
    cid_b = ch_int[jj]

    # Pre-check channel bootstrap on comment_rate & like_rate spearman + outlier_x pw
    models = [
        ("baseline_naive_raw_views_lgbm", cn_naive, None),
        ("model_pairwise_mlp", cn_mlp, None),
        ("model_calibrated_ensemble", yt_preds_npz["cn_ens_comp"], yt_preds_npz["cn_ens_heads"][:, 0]),
    ]
    rows: list[dict[str, Any]] = []
    for m_name, comp_vec, comm_head in models:
        corr = (comp_vec[ii] > comp_vec[jj]) == (lbl_ox > 0.5)
        ci_pw = cluster_bootstrap_pairs(
            cid_a, cid_b, n_ch, corr, subsets={"within_niche": same_niche}, B=B, seed=seed
        )
        for sub_k, m_label in [("overall", "pw_outlier_x_all"), ("within_niche", "pw_outlier_x_within_niche")]:
            pt, lo, hi = ci_pw[sub_k]
            rows.append({
                "benchmark": "split4_youtube_cross_niche",
                "metric": m_label,
                "model": m_name,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": len(ii),
                "n_clusters": n_ch,
                "cluster_unit": "youtube_channel",
            })

        pred_for_comm = comm_head if comm_head is not None else comp_vec
        pt_c, lo_c, hi_c = cluster_bootstrap_spearman(ch_int, n_ch, cr, pred_for_comm, B=B, seed=seed)
        rows.append({
            "benchmark": "split4_youtube_cross_niche",
            "metric": "spearman_comment_rate",
            "model": m_name,
            "point_estimate": pt_c,
            "ci_95_low": lo_c,
            "ci_95_high": hi_c,
            "n_pairs_or_rows": len(cn_df),
            "n_clusters": n_ch,
            "cluster_unit": "youtube_channel",
        })
        pt_l, lo_l, hi_l = cluster_bootstrap_spearman(ch_int, n_ch, lr, comp_vec, B=B, seed=seed)
        rows.append({
            "benchmark": "split4_youtube_cross_niche",
            "metric": "spearman_like_rate",
            "model": m_name,
            "point_estimate": pt_l,
            "ci_95_low": lo_l,
            "ci_95_high": hi_l,
            "n_pairs_or_rows": len(cn_df),
            "n_clusters": n_ch,
            "cluster_unit": "youtube_channel",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/Users/joelc/.gemini/antigravity/scratch/virality-s1/experiments"))
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    proc_dir = args.dell_root / "data" / "processed"
    eval_dir = args.dell_root / "data" / "eval"
    cache_dir = args.dell_root / "models" / "eval_cache"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(proc_dir / "pairs_within_creator_test.parquet")
    pairs_t_val = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_test = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")

    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_temp = np.load(cache_dir / "temporal_all_preds.npz")
    cached_goodhart = np.load(cache_dir / "goodhart_preds.npz") if (cache_dir / "goodhart_preds.npz").exists() else None
    cached_yt = np.load(cache_dir / "youtube_preds.npz")
    yt_df = pd.read_parquet(eval_dir / "my_youtube_channels.parquet")
    cn_df = pd.read_parquet(eval_dir / "youtube_cross_niche.parquet")
    yt_emb = np.load(eval_dir / "my_youtube_bge_emb.npy")

    all_rows: list[dict[str, Any]] = []

    # =========================================================================
    # 1. Split 1: Creator-Disjoint Holdout (pairs_test, 20K pairs, 434 creators)
    # =========================================================================
    test_mask = (scripts_df["split"] == "test").to_numpy()
    te_creators = sorted(set(scripts_df.loc[test_mask, "creator_group"].astype(str).tolist()))
    te_cmap = {c: i for i, c in enumerate(te_creators)}
    script_cid_te = np.array([te_cmap.get(str(c), -1) for c in scripts_df["creator_group"]], dtype=np.int64)
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)

    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    vt = y_comp[pa_t] != y_comp[pb_t]
    pa_t, pb_t = pa_t[vt], pb_t[vt]
    cid_a_t = script_cid_te[pa_t]
    cid_b_t = script_cid_te[pb_t]
    lbl_t = (y_comp[pa_t] > y_comp[pb_t]).astype(np.float64)
    pt_t = pairs_test["pair_type"].to_numpy().astype(str)[vt]
    gap_t = np.abs(y_comp[pa_t] - y_comp[pb_t])
    dur30_t = (scripts_df["in_target_30_120s"].to_numpy()[pa_t] & scripts_df["in_target_30_120s"].to_numpy()[pb_t])

    subsets_s1 = {
        "same_topic": pt_t == "same_topic",
        "cross_topic": pt_t == "cross_topic",
        "gap_ge_030": gap_t >= 0.30,
        "dur_30_120s": dur30_t,
    }

    split1_models: list[tuple[str, np.ndarray]] = [
        ("baseline_wordcount_only", cached_main["wc_comp"]),
        ("baseline_naive_raw_views_lgbm", cached_main["naive_comp"]),
        ("model_rate_normalized_lgbm", cached_main["lgbm_comp"]),
        ("model_pairwise_mlp", cached_main["mlp_comp"]),
        ("model_pairwise_transformer", cached_main["tr_comp"]),
        ("model_calibrated_ensemble", cached_main["ens_comp"]),
    ]
    if cached_goodhart is not None:
        split1_models.append(("fix_a_strip_and_canonicalize", cached_goodhart["fix_a_ens_comp"]))
        split1_models.append(("fix_b_heavy_adversarial", cached_goodhart["fix_b_ens_comp"]))
        if "fix_c_ens_comp" in cached_goodhart:
            split1_models.append(("fix_c_pareto_hardened", cached_goodhart["fix_c_ens_comp"]))

    for m_name, comp in split1_models:
        temp_a = fit_temperature_scaler(comp[pa_v[vv]] - comp[pb_v[vv]], (y_comp[pa_v[vv]] > y_comp[pb_v[vv]]).astype(np.float64))
        diffs = comp[pa_t] - comp[pb_t]
        probs = sigmoid(temp_a * diffs)
        corr = (diffs > 0) == (lbl_t > 0.5)
        ci_dict = cluster_bootstrap_pairs(
            cid_a_t, cid_b_t, len(te_creators), corr, probs=probs, labels=lbl_t, subsets=subsets_s1, B=args.B, seed=args.seed
        )
        for mk, (pt, lo, hi) in ci_dict.items():
            all_rows.append({
                "benchmark": "split1_creator_disjoint_test",
                "metric": f"pw_{mk}" if mk not in ("brier", "ece") else mk,
                "model": m_name,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": len(pa_t),
                "n_clusters": len(te_creators),
                "cluster_unit": "tiktok_creator",
            })
        pt_r, lo_r, hi_r = cluster_bootstrap_spearman(
            script_cid_te[test_mask], len(te_creators), y_comp[test_mask], comp[test_mask], B=args.B, seed=args.seed
        )
        all_rows.append({
            "benchmark": "split1_creator_disjoint_test",
            "metric": "spearman_composite",
            "model": m_name,
            "point_estimate": pt_r,
            "ci_95_low": lo_r,
            "ci_95_high": hi_r,
            "n_pairs_or_rows": int(np.sum(test_mask)),
            "n_clusters": len(te_creators),
            "cluster_unit": "tiktok_creator",
        })

    # =========================================================================
    # 2. Within-Creator Confounder Test (2,249 pairs across 61 unseen creators)
    # =========================================================================
    pa_w, pb_w = map_pair_indices_to_positions(scripts_df, pairs_wc)
    vw = y_comp[pa_w] != y_comp[pb_w]
    pa_w, pb_w = pa_w[vw], pb_w[vw]
    wc_creator_names_a = scripts_df.iloc[pa_w]["creator_group"].astype(str).tolist()
    wc_creator_names_b = scripts_df.iloc[pb_w]["creator_group"].astype(str).tolist()
    assert wc_creator_names_a == wc_creator_names_b, "Expected strictly same-creator pairs in pairs_wc"
    wc_creators = sorted(set(wc_creator_names_a))
    wc_cmap = {c: i for i, c in enumerate(wc_creators)}
    cid_a_w = np.array([wc_cmap[c] for c in wc_creator_names_a], dtype=np.int64)
    cid_b_w = np.array([wc_cmap[c] for c in wc_creator_names_b], dtype=np.int64)
    lbl_w = (y_comp[pa_w] > y_comp[pb_w]).astype(np.float64)
    wc_test_only = (scripts_df["split"].to_numpy()[pa_w] == "test")

    # Quantify creator pair concentration (explains asymmetric pair-weighted CIs)
    creator_counts = pd.Series(wc_creator_names_a).value_counts()
    n_wc_total = int(len(pa_w))
    n_wc_creators = int(len(wc_creators))
    within_creator_concentration = {
        "n_pairs": n_wc_total,
        "n_creators": n_wc_creators,
        "top_creators": [
            {"creator": str(k), "n_pairs": int(v), "share_pct": round(100.0 * int(v) / n_wc_total, 2)}
            for k, v in creator_counts.head(5).items()
        ],
        "top_3_share_pct": round(100.0 * int(creator_counts.head(3).sum()) / n_wc_total, 2),
        "note": (
            f"Creator '{creator_counts.index[0]}' alone contributes {int(creator_counts.iloc[0])}/{n_wc_total} "
            f"({100.0 * int(creator_counts.iloc[0]) / n_wc_total:.1f}%) pairs and top-3 creators contribute "
            f"{100.0 * int(creator_counts.head(3).sum()) / n_wc_total:.1f}%, which pulls pair-weighted "
            "creator-bootstrap lower bounds down whenever espn is omitted or down-weighted in a resample; "
            "pw_within_creator_macro_by_creator weights all 61 creators equally (1/61)."
        ),
    }

    for m_name, comp in split1_models:
        corr_w = (comp[pa_w] > comp[pb_w]) == (lbl_w > 0.5)
        ci_w = cluster_bootstrap_pairs(
            cid_a_w, cid_b_w, n_wc_creators, corr_w, subsets={"test_only": wc_test_only}, B=args.B, seed=args.seed
        )
        for mk, m_lbl in [("overall", "pw_within_creator_all"), ("test_only", "pw_within_creator_test_only")]:
            pt, lo, hi = ci_w[mk]
            all_rows.append({
                "benchmark": "split1_within_creator",
                "metric": m_lbl,
                "model": m_name,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": int(np.sum(wc_test_only)) if mk == "test_only" else n_wc_total,
                "n_clusters": n_wc_creators,
                "cluster_unit": "tiktok_creator",
            })

        # Equal-weight creator-macro average across all 61 unseen creators
        per_creator_acc = np.array(
            [float(np.mean(corr_w[cid_a_w == c_idx])) for c_idx in range(n_wc_creators)],
            dtype=np.float64,
        )
        pt_macro = float(np.mean(per_creator_acc))
        rng_m = np.random.default_rng(args.seed + 17)
        macro_boots = np.array(
            [float(np.mean(per_creator_acc[rng_m.integers(0, n_wc_creators, size=n_wc_creators)])) for _ in range(args.B)],
            dtype=np.float64,
        )
        lo_m, hi_m = np.percentile(macro_boots, [2.5, 97.5])
        all_rows.append({
            "benchmark": "split1_within_creator",
            "metric": "pw_within_creator_macro_by_creator",
            "model": m_name,
            "point_estimate": round(pt_macro, 6),
            "ci_95_low": round(float(lo_m), 6),
            "ci_95_high": round(float(hi_m), 6),
            "n_pairs_or_rows": n_wc_total,
            "n_clusters": n_wc_creators,
            "cluster_unit": "tiktok_creator_equal_weight",
        })

    # =========================================================================
    # 3. Split 2: Temporal Forward + Creator-Disjoint (20K pairs, 611 creators)
    # =========================================================================
    tt_mask = (temporal_df["temporal_split"] == "test").to_numpy()
    tt_creators = sorted(set(temporal_df.loc[tt_mask, "creator_group"].astype(str).tolist()))
    tt_cmap = {c: i for i, c in enumerate(tt_creators)}
    script_cid_tt = np.array([tt_cmap.get(str(c), -1) for c in temporal_df["creator_group"]], dtype=np.int64)
    yt_comp = temporal_df["y_composite"].to_numpy(dtype=np.float32)

    pa_tv, pb_tv = map_pair_indices_to_positions(temporal_df, pairs_t_val)
    vtv = yt_comp[pa_tv] != yt_comp[pb_tv]
    pa_tt, pb_tt = map_pair_indices_to_positions(temporal_df, pairs_t_test)
    vtt = yt_comp[pa_tt] != yt_comp[pb_tt]
    pa_tt, pb_tt = pa_tt[vtt], pb_tt[vtt]
    cid_a_tt = script_cid_tt[pa_tt]
    cid_b_tt = script_cid_tt[pb_tt]
    lbl_tt = (yt_comp[pa_tt] > yt_comp[pb_tt]).astype(np.float64)
    pt_tt = pairs_t_test["pair_type"].to_numpy().astype(str)[vtt]

    temp_models: list[tuple[str, np.ndarray]] = [
        ("baseline_wordcount_only", cached_temp["wc_comp"]),
        ("baseline_naive_raw_views_lgbm", cached_temp["naive_comp"]),
        ("model_rate_normalized_lgbm", cached_temp["lgbm_comp"]),
        ("model_pairwise_mlp", cached_temp["mlp_comp"]),
        ("model_pairwise_transformer", cached_temp["tr_comp"]),
        ("model_calibrated_ensemble", cached_temp["ens_comp"]),
    ]
    if cached_goodhart is not None:
        temp_models.append(("fix_a_strip_and_canonicalize", cached_goodhart["fix_a_temp_comp"]))
        temp_models.append(("fix_b_heavy_adversarial", cached_goodhart["fix_b_temp_comp"]))
        if "fix_c_temp_comp" in cached_goodhart:
            temp_models.append(("fix_c_pareto_hardened", cached_goodhart["fix_c_temp_comp"]))

    for m_name, comp in temp_models:
        temp_a = fit_temperature_scaler(comp[pa_tv[vtv]] - comp[pb_tv[vtv]], (yt_comp[pa_tv[vtv]] > yt_comp[pb_tv[vtv]]).astype(np.float64))
        diffs = comp[pa_tt] - comp[pb_tt]
        probs = sigmoid(temp_a * diffs)
        corr = (diffs > 0) == (lbl_tt > 0.5)
        ci_tt = cluster_bootstrap_pairs(
            cid_a_tt, cid_b_tt, len(tt_creators), corr, probs=probs, labels=lbl_tt,
            subsets={"same_topic": pt_tt == "same_topic"}, B=args.B, seed=args.seed,
        )
        for mk, (pt, lo, hi) in ci_tt.items():
            all_rows.append({
                "benchmark": "split2_temporal_forward_test",
                "metric": f"pw_{mk}" if mk not in ("brier", "ece") else mk,
                "model": m_name,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": len(pa_tt),
                "n_clusters": len(tt_creators),
                "cluster_unit": "tiktok_creator",
            })
        pt_r, lo_r, hi_r = cluster_bootstrap_spearman(
            script_cid_tt[tt_mask], len(tt_creators), yt_comp[tt_mask], comp[tt_mask], B=args.B, seed=args.seed
        )
        all_rows.append({
            "benchmark": "split2_temporal_forward_test",
            "metric": "spearman_composite",
            "model": m_name,
            "point_estimate": pt_r,
            "ci_95_low": lo_r,
            "ci_95_high": hi_r,
            "n_pairs_or_rows": int(np.sum(tt_mask)),
            "n_clusters": len(tt_creators),
            "cluster_unit": "tiktok_creator",
        })

    # =========================================================================
    # 4. Frontier Benchmark (300 & 150 pairs): System 1 vs OpenRouter Frontier S2 vs TinyJev-4B
    # =========================================================================
    frontier_json_path = args.out_dir / "frontier_system1_vs_system2.json"
    f300_path = eval_dir / "frontier_300_pairs.parquet"
    if frontier_json_path.exists() and f300_path.exists():
        fdata = load_json(frontier_json_path)
        f300 = pd.read_parquet(f300_path)
        f_creators = sorted(set(f300["creator_a"].astype(str)) | set(f300["creator_b"].astype(str)))
        f_cmap = {c: i for i, c in enumerate(f_creators)}
        cid_a_f = np.array([f_cmap[str(c)] for c in f300["creator_a"]], dtype=np.int64)
        cid_b_f = np.array([f_cmap[str(c)] for c in f300["creator_b"]], dtype=np.int64)
        lbl_f = f300["label_composite"].to_numpy(dtype=np.float64)

        s1_probs_300 = fdata.get("s1_probs_300", {})
        for skey, sname in [
            ("model_a_bge_mlp", "system1_model_a_bge_mlp"),
            ("model_b_transformer", "system1_model_b_transformer"),
            ("calibrated_ensemble", "system1_calibrated_ensemble"),
        ]:
            if skey in s1_probs_300:
                p_arr = np.asarray(s1_probs_300[skey], dtype=np.float64)
                corr_f = (p_arr >= 0.5) == (lbl_f > 0.5)
                ci_f = cluster_bootstrap_pairs(
                    cid_a_f, cid_b_f, len(f_creators), corr_f, probs=p_arr, labels=lbl_f, B=args.B, seed=args.seed
                )
                for mk, (pt, lo, hi) in ci_f.items():
                    all_rows.append({
                        "benchmark": "frontier_300",
                        "metric": "pairwise_acc" if mk == "overall" else mk,
                        "model": sname,
                        "point_estimate": pt,
                        "ci_95_low": lo,
                        "ci_95_high": hi,
                        "n_pairs_or_rows": len(f300),
                        "n_clusters": len(f_creators),
                        "cluster_unit": "tiktok_creator",
                    })

        # OpenRouter frontier System 2 + paired difference CIs
        id_to_idx = {pid: idx for idx, pid in enumerate(f300["frontier_pair_id"].tolist())}
        ens_p300 = np.asarray(s1_probs_300.get("calibrated_ensemble", []), dtype=np.float64)
        for model_id, recs in fdata.get("openrouter_pair_predictions", {}).items():
            if not recs:
                continue
            idxs = np.array([id_to_idx[r["frontier_pair_id"]] for r in recs], dtype=np.int64)
            p_or = np.array([r["p_orig_a_gt_b"] for r in recs], dtype=np.float64)
            l_or = lbl_f[idxs]
            corr_or = (p_or >= 0.5) == (l_or > 0.5)
            sub_creators = sorted(set(f300.iloc[idxs]["creator_a"].astype(str)) | set(f300.iloc[idxs]["creator_b"].astype(str)))
            sc_map = {c: i for i, c in enumerate(sub_creators)}
            ca = np.array([sc_map[str(c)] for c in f300.iloc[idxs]["creator_a"]], dtype=np.int64)
            cb = np.array([sc_map[str(c)] for c in f300.iloc[idxs]["creator_b"]], dtype=np.int64)
            ci_or = cluster_bootstrap_pairs(ca, cb, len(sub_creators), corr_or, probs=p_or, labels=l_or, B=args.B, seed=args.seed)
            sys_name = f"openrouter_{model_id.split('/')[-1].replace(':free', '')}"
            for mk, (pt, lo, hi) in ci_or.items():
                all_rows.append({
                    "benchmark": f"frontier_{len(recs)}",
                    "metric": "pairwise_acc" if mk == "overall" else mk,
                    "model": sys_name,
                    "point_estimate": pt,
                    "ci_95_low": lo,
                    "ci_95_high": hi,
                    "n_pairs_or_rows": len(recs),
                    "n_clusters": len(sub_creators),
                    "cluster_unit": "tiktok_creator",
                })

            # Paired difference Acc(S1) - Acc(OpenRouter_S2) under exact same cluster resamples!
            if len(ens_p300) == len(f300):
                corr_s1_m = (ens_p300[idxs] >= 0.5) == (l_or > 0.5)
                diff_vec = corr_s1_m.astype(np.float64) - corr_or.astype(np.float64)
                rng_d = np.random.default_rng(args.seed + 99)
                same_c = ca == cb
                pt_diff = float(np.mean(diff_vec))
                b_diffs = []
                for _ in range(args.B):
                    w = np.bincount(rng_d.integers(0, len(sub_creators), size=len(sub_creators)), minlength=len(sub_creators)).astype(np.float64)
                    pw = np.where(same_c, w[ca], w[ca] * w[cb])
                    tw = float(np.sum(pw))
                    if tw > 0:
                        b_diffs.append(float(np.sum(pw * diff_vec) / tw))
                lo_d, hi_d = np.percentile(np.asarray(b_diffs), [2.5, 97.5])
                all_rows.append({
                    "benchmark": f"frontier_{len(recs)}_paired_diff",
                    "metric": "acc_diff_s1_minus_s2",
                    "model": f"ensemble_minus_{sys_name}",
                    "point_estimate": round(pt_diff, 6),
                    "ci_95_low": round(float(lo_d), 6),
                    "ci_95_high": round(float(hi_d), 6),
                    "n_pairs_or_rows": len(recs),
                    "n_clusters": len(sub_creators),
                    "cluster_unit": "tiktok_creator",
                })

        # Open-weight decision / reward models (n=300) + paired diff vs System 1
        f_pt = f300["pair_type"].to_numpy().astype(str)
        for rm_id, recs in fdata.get("decision_model_pair_predictions", {}).items():
            if not recs:
                continue
            idxs_rm = np.array([id_to_idx[r["frontier_pair_id"]] for r in recs], dtype=np.int64)
            p_rm = np.array([r["p_a_gt_b"] for r in recs], dtype=np.float64)
            l_rm = lbl_f[idxs_rm]
            # Use strict score comparison for ties if margins exist; fallback to p_rm >= 0.5
            if "r_a" in recs[0] and "r_b" in recs[0]:
                r_a = np.array([r["r_a"] for r in recs], dtype=np.float64)
                r_b = np.array([r["r_b"] for r in recs], dtype=np.float64)
                corr_rm = (r_a > r_b) == (l_rm > 0.5)
            else:
                corr_rm = (p_rm >= 0.5) == (l_rm > 0.5)
            rm_creators = sorted(set(f300.iloc[idxs_rm]["creator_a"].astype(str)) | set(f300.iloc[idxs_rm]["creator_b"].astype(str)))
            rm_map = {c: i for i, c in enumerate(rm_creators)}
            ca_r = np.array([rm_map[str(c)] for c in f300.iloc[idxs_rm]["creator_a"]], dtype=np.int64)
            cb_r = np.array([rm_map[str(c)] for c in f300.iloc[idxs_rm]["creator_b"]], dtype=np.int64)
            pt_sub = f_pt[idxs_rm]
            ci_rm = cluster_bootstrap_pairs(
                ca_r,
                cb_r,
                len(rm_creators),
                corr_rm,
                probs=p_rm,
                labels=l_rm,
                subsets={"same_topic": pt_sub == "same_topic", "cross_topic": pt_sub == "cross_topic"},
                B=args.B,
                seed=args.seed,
            )
            for mk, (pt, lo, hi) in ci_rm.items():
                metric_name = "pairwise_acc" if mk == "overall" else (f"pw_{mk}" if mk in ("same_topic", "cross_topic") else mk)
                all_rows.append({
                    "benchmark": f"frontier_{len(recs)}",
                    "metric": metric_name,
                    "model": rm_id,
                    "point_estimate": pt,
                    "ci_95_low": lo,
                    "ci_95_high": hi,
                    "n_pairs_or_rows": len(recs),
                    "n_clusters": len(rm_creators),
                    "cluster_unit": "tiktok_creator",
                })
            if len(ens_p300) == len(f300):
                corr_s1_m = (ens_p300[idxs_rm] >= 0.5) == (l_rm > 0.5)
                diff_vec = corr_s1_m.astype(np.float64) - corr_rm.astype(np.float64)
                rng_d = np.random.default_rng(args.seed + 99)
                same_c = ca_r == cb_r
                pt_diff = float(np.mean(diff_vec))
                b_diffs = []
                for _ in range(args.B):
                    w = np.bincount(rng_d.integers(0, len(rm_creators), size=len(rm_creators)), minlength=len(rm_creators)).astype(np.float64)
                    pw = np.where(same_c, w[ca_r], w[ca_r] * w[cb_r])
                    tw = float(np.sum(pw))
                    if tw > 0:
                        b_diffs.append(float(np.sum(pw * diff_vec) / tw))
                lo_d, hi_d = np.percentile(np.asarray(b_diffs), [2.5, 97.5])
                all_rows.append({
                    "benchmark": f"frontier_{len(recs)}_paired_diff",
                    "metric": "acc_diff_s1_minus_rm",
                    "model": f"ensemble_minus_{rm_id}",
                    "point_estimate": round(pt_diff, 6),
                    "ci_95_low": round(float(lo_d), 6),
                    "ci_95_high": round(float(hi_d), 6),
                    "n_pairs_or_rows": len(recs),
                    "n_clusters": len(rm_creators),
                    "cluster_unit": "tiktok_creator",
                })

        # TinyJev-4B (n=150) + paired diff
        tj_recs = fdata.get("s2_pair_predictions", [])
        if tj_recs:
            idxs_tj = np.array([id_to_idx[r["frontier_pair_id"]] for r in tj_recs], dtype=np.int64)
            p_tj = np.array([r["p_orig_a_gt_b"] for r in tj_recs], dtype=np.float64)
            l_tj = lbl_f[idxs_tj]
            corr_tj = (p_tj >= 0.5) == (l_tj > 0.5)
            tj_creators = sorted(set(f300.iloc[idxs_tj]["creator_a"].astype(str)) | set(f300.iloc[idxs_tj]["creator_b"].astype(str)))
            tj_map = {c: i for i, c in enumerate(tj_creators)}
            ca_t = np.array([tj_map[str(c)] for c in f300.iloc[idxs_tj]["creator_a"]], dtype=np.int64)
            cb_t = np.array([tj_map[str(c)] for c in f300.iloc[idxs_tj]["creator_b"]], dtype=np.int64)
            ci_tj = cluster_bootstrap_pairs(ca_t, cb_t, len(tj_creators), corr_tj, probs=p_tj, labels=l_tj, B=args.B, seed=args.seed)
            for mk, (pt, lo, hi) in ci_tj.items():
                all_rows.append({
                    "benchmark": "frontier_150",
                    "metric": "pairwise_acc" if mk == "overall" else mk,
                    "model": "system2_local_tinyjev_4b_q4",
                    "point_estimate": pt,
                    "ci_95_low": lo,
                    "ci_95_high": hi,
                    "n_pairs_or_rows": len(tj_recs),
                    "n_clusters": len(tj_creators),
                    "cluster_unit": "tiktok_creator",
                })

    # =========================================================================
    # 5. Split 3 & Split 4 YouTube Cluster Bootstraps
    # =========================================================================
    yt_s = yt_df[yt_df["transcript"].fillna("").str.strip().ne("")].copy().reset_index(drop=True)
    cn_emb = np.load(eval_dir / "youtube_cross_niche_bge_emb.npy")
    std_main = load_json(args.dell_root / "models" / "model_a_lgbm" / "feature_standardizer.json")
    naive_reg = joblib.load(cache_dir / "naive_raw_views_lgbm.joblib")
    mlp_ckpt = torch.load(args.dell_root / "models" / "model_a_bge_mlp" / "model.pt", map_location="cpu", weights_only=True)
    mlp_cpu = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"])
    mlp_cpu.load_state_dict(mlp_ckpt["state_dict"])
    mlp_cpu.eval()

    x_yt = np.hstack([yt_emb, apply_standardizer(extract_features_matrix(yt_s["transcript"].astype(str).tolist()), std_main)]).astype(np.float32)
    x_cn = np.hstack([cn_emb, apply_standardizer(extract_features_matrix(cn_df["transcript"].astype(str).tolist()), std_main)]).astype(np.float32)
    yt_naive = naive_reg.predict(x_yt).astype(np.float32)
    cn_naive = naive_reg.predict(x_cn).astype(np.float32)
    with torch.no_grad():
        yt_mlp = compute_composite_np(mlp_cpu(torch.from_numpy(x_yt)).numpy())
        cn_mlp = compute_composite_np(mlp_cpu(torch.from_numpy(x_cn)).numpy())

    all_rows.extend(run_yt_bootstrap(yt_df, yt_emb, cached_yt, yt_naive, yt_mlp, B=args.B, seed=args.seed))
    all_rows.extend(run_cross_niche_bootstrap(cn_df, cached_yt, cn_naive, cn_mlp, B=args.B, seed=args.seed))

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(args.out_dir / "cluster_bootstrap_ci.csv", index=False)
    save_json(
        args.out_dir / "cluster_bootstrap_ci.json",
        {
            "bootstrap_replicates": args.B,
            "seed": args.seed,
            "within_creator_concentration": within_creator_concentration,
            "rows": all_rows,
        },
    )
    print(f"[Cluster Bootstrap] Saved {len(all_rows)} 95% CIs in {time.time() - t0:.1f}s")
    print(
        df_out[
            df_out["model"].isin(
                ["model_calibrated_ensemble", "fix_c_pareto_hardened", "fix_a_strip_and_canonicalize", "in_domain_5fold_ridge_cv", "system1_calibrated_ensemble", "system2_local_tinyjev_4b_q4"]
            )
            | df_out["model"].str.startswith("openrouter_")
            | df_out["model"].str.startswith("ensemble_minus_")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
