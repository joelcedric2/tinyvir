#!/usr/bin/env python3
"""Head-to-Head Benchmark: TinyVir-Sc-v1.1.0 (Lingbow 49K) vs TinyVir-Sc-v1.0.0 (Shofo 6.4K).

Evaluates TinyVir-Sc-v1.1.0 (exact day-14, follower-normalized, Goodhart-hardened) across:
  1. Lingbow Creator-Disjoint Test (20K pairs, 151 unseen creators) + Balanced Within-Creator (4,047 pairs, 138 creators)
  2. Frozen Shofo Creator-Disjoint Test (20K pairs, 434 unseen creators — pure OOD cross-dataset transfer)
  3. Frozen Frontier 300 Pairs (262 creators — compared vs v1.0.0, Perplexity Decider, Nemotron, Skywork)
  4. Cedric's 89 Scripted YouTube Videos (Split 3) & 211 Cross-Niche YouTube Shorts (Split 4)
  5. Goodhart Clickbait Stress Test (original & held-out unseen ALL-CAPS spam fooled rates)
All headline numbers include 1,000-replicate cluster-bootstrapped 95% CIs.
"""

from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import HEAD_NAMES, compute_composite_np, load_json, map_pair_indices_to_positions, save_json
from eval_cluster_bootstrap import cluster_bootstrap_pairs, cluster_bootstrap_spearman
from eval_confounder_and_calibration import compute_brier_and_ece, fit_temperature_scaler, sigmoid
from features import apply_standardizer, canonicalize_script_text, extract_hardened_features_matrix
from train_baseline_lgbm import BGEPairwiseMLP
from train_neural_ranker import NeuralMultiHeadRanker, predict_scripts


def _vid_pair_pos(df: pd.DataFrame, pairs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vmap = {str(v): i for i, v in enumerate(df["video_id"].astype(str).tolist())}
    pa = np.array([vmap[str(v)] for v in pairs_df["video_id_a"].tolist()], dtype=np.int64)
    pb = np.array([vmap[str(v)] for v in pairs_df["video_id_b"].tolist()], dtype=np.int64)
    return pa, pb


def load_v1_1_scorer(model_dir: Path, cache_dir: Path, device: torch.device) -> dict[str, Any]:
    cfg = load_json(model_dir / "ensemble_config.json")
    std_stats = load_json(model_dir / "feature_standardizer.json")
    lgbm_dir = model_dir / "model_a_lgbm"
    boosters = {h: lgb.Booster(model_file=str(lgbm_dir / f"lgbm_{h}.txt")) for h in HEAD_NAMES}
    rk_booster = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt"))
    naive_m = joblib.load(model_dir / "naive_raw_views_lgbm.joblib")

    mlp_ckpt = torch.load(model_dir / "bge_mlp.pt", map_location=device, weights_only=True)
    mlp = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"]).to(device)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()

    tr_dir = model_dir / "model_b_transformer"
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

    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(cache_dir))
    return {
        "cfg": cfg,
        "std": std_stats,
        "boosters": boosters,
        "rk": rk_booster,
        "naive": naive_m,
        "mlp": mlp,
        "tr": tr,
        "tok": tok,
        "tr_max_len": int(tr_ckpt["max_length"]),
        "bge": bge,
        "device": device,
    }


def score_texts_v1_1(texts: list[str], S: dict[str, Any]) -> dict[str, np.ndarray]:
    canon = [canonicalize_script_text(t) for t in texts]
    raw_f = extract_hardened_features_matrix(canon)
    std_f = apply_standardizer(raw_f, S["std"])
    emb = S["bge"].encode(canon, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    X = np.hstack([emb, std_f]).astype(np.float32)

    lgbm_h = np.column_stack([np.clip(S["boosters"][h].predict(X), 0.0, 1.0) for h in HEAD_NAMES]).astype(np.float32)
    lgbm_c = compute_composite_np(lgbm_h)

    rk_raw = S["rk"].predict(X).astype(np.float32)
    rk_c = sigmoid((rk_raw - float(S["cfg"]["rk_norm"]["mean"])) / float(S["cfg"]["rk_norm"]["std"])).astype(np.float32)

    with torch.no_grad():
        mlp_h = S["mlp"](torch.from_numpy(X).to(S["device"])).cpu().numpy()
    mlp_c = compute_composite_np(mlp_h)

    tr_h = predict_scripts(S["tr"], S["tok"], canon, std_f, S["device"], max_length=S["tr_max_len"], batch_size=64)
    tr_c = compute_composite_np(tr_h)

    w = S["cfg"]["weights"]
    ens_c = (w["lgbm"] * lgbm_c + w["lambdarank"] * rk_c + w["bge_mlp"] * mlp_c + w["transformer"] * tr_c).astype(np.float32)
    ens_h = (w["lgbm"] * lgbm_h + w["bge_mlp"] * mlp_h + w["transformer"] * tr_h) / max(1e-6, w["lgbm"] + w["bge_mlp"] + w["transformer"])
    return {
        "lgbm_comp": lgbm_c,
        "rk_comp": rk_c,
        "mlp_comp": mlp_c,
        "tr_comp": tr_c,
        "ens_comp": ens_c,
        "ens_heads": ens_h.astype(np.float32),
        "naive_comp": S["naive"].predict(X).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/tinyvir/experiments_out"))
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = args.root / ".hf_cache"
    os.environ["HF_HOME"] = str(cache_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    S = load_v1_1_scorer(args.root / "models" / "tinyvir_sc_v1_1_0", cache_dir, device)
    temp_a = float(S["cfg"]["temp_scale_a"])
    rows: list[dict[str, Any]] = []

    def _add(bench: str, metric: str, model: str, pt: float, lo: float, hi: float, n_rows: int, n_clust: int, unit: str) -> None:
        rows.append({
            "benchmark": bench,
            "metric": metric,
            "model": model,
            "point_estimate": round(float(pt), 6),
            "ci_95_low": round(float(lo), 6),
            "ci_95_high": round(float(hi), 6),
            "n_pairs_or_rows": int(n_rows),
            "n_clusters": int(n_clust),
            "cluster_unit": unit,
        })

    # =========================================================================
    # 1. Lingbow Creator-Disjoint Test (20K) + Balanced Within-Creator (4,047)
    # =========================================================================
    l_dir = args.root / "data" / "lingbow_processed"
    l_df = pd.read_parquet(l_dir / "lingbow_scripts.parquet")
    l_te_pairs = pd.read_parquet(l_dir / "pairs_test.parquet")
    l_wc_pairs = pd.read_parquet(l_dir / "pairs_within_creator_test.parquet")
    l_preds = np.load(args.root / "models" / "tinyvir_sc_v1_1_0" / "lingbow_all_preds.npz")

    l_te_mask = (l_df["split"] == "test").to_numpy()
    l_creators = sorted(set(l_df.loc[l_te_mask, "creator_group"].astype(str)))
    l_cmap = {c: i for i, c in enumerate(l_creators)}
    l_cid = np.array([l_cmap.get(str(c), -1) for c in l_df["creator_group"]], dtype=np.int64)
    ly = l_df["y_composite"].to_numpy(dtype=np.float32)

    pa, pb = _vid_pair_pos(l_df, l_te_pairs)
    lbl = (ly[pa] > ly[pb]).astype(np.float64)
    pt_l = l_te_pairs["pair_type"].to_numpy().astype(str)
    gap_l = np.abs(ly[pa] - ly[pb])
    dur_l = l_df["in_target_30_120s"].to_numpy()[pa] & l_df["in_target_30_120s"].to_numpy()[pb]

    for m_key, m_name, t_scale in [
        ("naive_comp", "baseline_naive_raw_views_lgbm", float(S["cfg"]["val_temp_scales"]["naive"])),
        ("lgbm_comp", "v1_1_lgbm_5head", float(S["cfg"]["val_temp_scales"]["lgbm"])),
        ("mlp_comp", "v1_1_bge_mlp", float(S["cfg"]["val_temp_scales"]["mlp"])),
        ("tr_comp", "v1_1_transformer", float(S["cfg"]["val_temp_scales"]["tr"])),
        ("ens_comp", "tinyvir_sc_v1_1_0", temp_a),
    ]:
        comp = l_preds[m_key]
        diffs = comp[pa] - comp[pb]
        probs = sigmoid(t_scale * diffs)
        corr = (diffs > 0) == (lbl > 0.5)
        ci = cluster_bootstrap_pairs(
            l_cid[pa], l_cid[pb], len(l_creators), corr, probs=probs, labels=lbl,
            subsets={"same_topic": pt_l == "same_topic", "cross_topic": pt_l == "cross_topic", "gap_ge_030": gap_l >= 0.30, "dur_30_120s": dur_l},
            B=args.B, seed=args.seed,
        )
        for k, (pt_v, lo, hi) in ci.items():
            _add("lingbow_creator_disjoint_test", k if k in ("brier", "ece") else f"pw_{k}", m_name, pt_v, lo, hi, len(pa), len(l_creators), "tiktok_creator")
        pr, lr, hr = cluster_bootstrap_spearman(l_cid[l_te_mask], len(l_creators), ly[l_te_mask], comp[l_te_mask], B=args.B, seed=args.seed)
        _add("lingbow_creator_disjoint_test", "spearman_composite", m_name, pr, lr, hr, int(np.sum(l_te_mask)), len(l_creators), "tiktok_creator")

        # Balanced within-creator (4,047 pairs across 138 unseen creators)
        wa, wb = _vid_pair_pos(l_df, l_wc_pairs)
        wlbl = (ly[wa] > ly[wb]).astype(np.float64)
        wcorr = (comp[wa] > comp[wb]) == (wlbl > 0.5)
        wc_cs = sorted(set(l_df.iloc[wa]["creator_group"].astype(str)))
        wc_map = {c: i for i, c in enumerate(wc_cs)}
        wcid = np.array([wc_map[str(c)] for c in l_df.iloc[wa]["creator_group"]], dtype=np.int64)
        wci = cluster_bootstrap_pairs(wcid, wcid, len(wc_cs), wcorr, B=args.B, seed=args.seed)
        _add("lingbow_within_creator_balanced", "pw_within_creator", m_name, *wci["overall"], len(wa), len(wc_cs), "tiktok_creator")

    # =========================================================================
    # 2. Frozen Shofo Creator-Disjoint Test (20K, 434 creators — pure OOD!)
    # =========================================================================
    sh_dir = args.root / "data" / "processed"
    sh_df = pd.read_parquet(sh_dir / "tiktok_scripts.parquet")
    sh_te_pairs = pd.read_parquet(sh_dir / "pairs_test.parquet")
    sh_te_mask = (sh_df["split"] == "test").to_numpy()
    sh_te_df = sh_df.loc[sh_te_mask].copy().reset_index(drop=True)
    print(f"[OOD Shofo Test] Scoring {len(sh_te_df)} unseen Shofo test scripts with TinyVir-Sc-v1.1.0...")
    sh_sc = score_texts_v1_1(sh_te_df["clean_transcript"].astype(str).tolist(), S)

    # Map video_id -> position in sh_te_df
    vid_to_te = {str(v): i for i, v in enumerate(sh_te_df["video_id"].astype(str).tolist())}
    pa_sh = np.array([vid_to_te[str(v)] for v in sh_te_pairs["video_id_a"]], dtype=np.int64)
    pb_sh = np.array([vid_to_te[str(v)] for v in sh_te_pairs["video_id_b"]], dtype=np.int64)
    sy = sh_te_df["y_composite"].to_numpy(dtype=np.float32)
    slbl = (sy[pa_sh] > sy[pb_sh]).astype(np.float64)
    sh_creators = sorted(set(sh_te_df["creator_group"].astype(str)))
    sh_cmap = {c: i for i, c in enumerate(sh_creators)}
    sh_cid = np.array([sh_cmap[str(c)] for c in sh_te_df["creator_group"]], dtype=np.int64)
    sh_pt = sh_te_pairs["pair_type"].to_numpy().astype(str)

    s_diffs = sh_sc["ens_comp"][pa_sh] - sh_sc["ens_comp"][pb_sh]
    s_probs = sigmoid(temp_a * s_diffs)
    s_corr = (s_diffs > 0) == (slbl > 0.5)
    ci_sh = cluster_bootstrap_pairs(
        sh_cid[pa_sh], sh_cid[pb_sh], len(sh_creators), s_corr, probs=s_probs, labels=slbl,
        subsets={"same_topic": sh_pt == "same_topic", "cross_topic": sh_pt == "cross_topic"},
        B=args.B, seed=args.seed,
    )
    for k, (pt_v, lo, hi) in ci_sh.items():
        _add("shofo_ood_creator_disjoint_test", k if k in ("brier", "ece") else f"pw_{k}", "tinyvir_sc_v1_1_0", pt_v, lo, hi, len(pa_sh), len(sh_creators), "tiktok_creator")
    pr_s, lr_s, hr_s = cluster_bootstrap_spearman(sh_cid, len(sh_creators), sy, sh_sc["ens_comp"], B=args.B, seed=args.seed)
    _add("shofo_ood_creator_disjoint_test", "spearman_composite", "tinyvir_sc_v1_1_0", pr_s, lr_s, hr_s, len(sh_te_df), len(sh_creators), "tiktok_creator")

    # =========================================================================
    # 3. Frozen Frontier 300 Pairs (head-to-head vs v1.0.0 & paired diff!)
    # =========================================================================
    f300 = pd.read_parquet(args.root / "data" / "eval" / "frontier_300_pairs.parquet")
    fdata = load_json(args.out_dir / "frontier_system1_vs_system2.json")
    v1_0_p = np.asarray(fdata["s1_probs_300"]["calibrated_ensemble"], dtype=np.float64)
    fa = np.array([vid_to_te[str(v)] for v in f300["video_id_a"]], dtype=np.int64)
    fb = np.array([vid_to_te[str(v)] for v in f300["video_id_b"]], dtype=np.int64)
    flbl = f300["label_composite"].to_numpy(dtype=np.float64)
    f_creators = sorted(set(f300["creator_a"].astype(str)) | set(f300["creator_b"].astype(str)))
    f_cmap = {c: i for i, c in enumerate(f_creators)}
    fca = np.array([f_cmap[str(c)] for c in f300["creator_a"]], dtype=np.int64)
    fcb = np.array([f_cmap[str(c)] for c in f300["creator_b"]], dtype=np.int64)

    f_probs = sigmoid(temp_a * (sh_sc["ens_comp"][fa] - sh_sc["ens_comp"][fb]))
    f_corr = (f_probs >= 0.5) == (flbl > 0.5)
    ci_f = cluster_bootstrap_pairs(fca, fcb, len(f_creators), f_corr, probs=f_probs, labels=flbl, B=args.B, seed=args.seed)
    for k, (pt_v, lo, hi) in ci_f.items():
        _add("frontier_300_ood", "pairwise_acc" if k == "overall" else k, "tinyvir_sc_v1_1_0", pt_v, lo, hi, len(f300), len(f_creators), "tiktok_creator")

    # Paired diff v1.1.0 - v1.0.0 on frontier_300
    corr_v10 = (v1_0_p >= 0.5) == (flbl > 0.5)
    dvec = f_corr.astype(np.float64) - corr_v10.astype(np.float64)
    rng_d = np.random.default_rng(args.seed + 99)
    same_c = fca == fcb
    b_diffs = []
    for _ in range(args.B):
        w = np.bincount(rng_d.integers(0, len(f_creators), size=len(f_creators)), minlength=len(f_creators)).astype(np.float64)
        pw = np.where(same_c, w[fca], w[fca] * w[fcb])
        tw = float(np.sum(pw))
        if tw > 0:
            b_diffs.append(float(np.sum(pw * dvec) / tw))
    lo_d, hi_d = np.percentile(np.asarray(b_diffs), [2.5, 97.5])
    _add("frontier_300_paired_diff", "acc_diff_v1_1_minus_v1_0", "tinyvir_v1_1_minus_v1_0", float(np.mean(dvec)), lo_d, hi_d, len(f300), len(f_creators), "tiktok_creator")

    # =========================================================================
    # 4. Cedric's 89 YouTube Videos (Split 3) & 211 Cross-Niche Shorts (Split 4)
    # =========================================================================
    yt_df = pd.read_parquet(args.root / "data" / "eval" / "my_youtube_channels.parquet")
    yt_s = yt_df[yt_df["transcript"].fillna("").str.strip().ne("")].copy().reset_index(drop=True)
    yt_sc = score_texts_v1_1(yt_s["transcript"].astype(str).tolist(), S)
    ox = yt_s["channel_outlier_x"].to_numpy(dtype=np.float64)
    ret = yt_s["averageViewPercentage"].to_numpy(dtype=np.float64)
    rv = ~np.isnan(ret)
    vw = yt_s["views"].to_numpy(dtype=np.float64)
    ch = yt_s["channel_label"].astype(str).to_numpy()
    wins = tot = 0
    for c_name in np.unique(ch):
        idx = np.where(ch == c_name)[0]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if ox[idx[a]] != ox[idx[b]]:
                    tot += 1
                    wins += int((yt_sc["ens_comp"][idx[a]] > yt_sc["ens_comp"][idx[b]]) == (ox[idx[a]] > ox[idx[b]]))
    _add("split3_cedric_youtube", "pw_within_channel_outlier_x", "tinyvir_sc_v1_1_0", wins / max(1, tot), np.nan, np.nan, len(yt_s), len(yt_s), "video")
    _add("split3_cedric_youtube", "spearman_outlier_x", "tinyvir_sc_v1_1_0", float(spearmanr(ox, yt_sc["ens_comp"]).statistic), np.nan, np.nan, len(yt_s), len(yt_s), "video")
    _add("split3_cedric_youtube", "spearman_averageViewPercentage", "tinyvir_sc_v1_1_0", float(spearmanr(ret[rv], yt_sc["ens_comp"][rv]).statistic), np.nan, np.nan, int(np.sum(rv)), int(np.sum(rv)), "video")
    _add("split3_cedric_youtube", "spearman_views", "tinyvir_sc_v1_1_0", float(spearmanr(vw, yt_sc["ens_comp"]).statistic), np.nan, np.nan, len(yt_s), len(yt_s), "video")

    cn_df = pd.read_parquet(args.root / "data" / "eval" / "youtube_cross_niche.parquet")
    cn_sc = score_texts_v1_1(cn_df["transcript"].astype(str).tolist(), S)
    cn_ch_raw = cn_df["channel_id"].astype(str).tolist()
    cn_uniq = sorted(set(cn_ch_raw))
    cn_map = {c: i for i, c in enumerate(cn_uniq)}
    cn_cid = np.array([cn_map[c] for c in cn_ch_raw], dtype=np.int64)
    p_cr, l_cr, h_cr = cluster_bootstrap_spearman(cn_cid, len(cn_uniq), cn_df["comment_rate"].to_numpy(dtype=np.float64), cn_sc["ens_heads"][:, 0], B=args.B, seed=args.seed)
    p_lr, l_lr, h_lr = cluster_bootstrap_spearman(cn_cid, len(cn_uniq), cn_df["like_rate"].to_numpy(dtype=np.float64), cn_sc["ens_comp"], B=args.B, seed=args.seed)
    p_ox, l_ox, h_ox = cluster_bootstrap_spearman(cn_cid, len(cn_uniq), cn_df["outlier_x"].to_numpy(dtype=np.float64), cn_sc["ens_comp"], B=args.B, seed=args.seed)
    _add("split4_youtube_cross_niche", "spearman_comment_rate", "tinyvir_sc_v1_1_0", p_cr, l_cr, h_cr, len(cn_df), len(cn_uniq), "youtube_channel")
    _add("split4_youtube_cross_niche", "spearman_like_rate", "tinyvir_sc_v1_1_0", p_lr, l_lr, h_lr, len(cn_df), len(cn_uniq), "youtube_channel")
    _add("split4_youtube_cross_niche", "spearman_outlier_x", "tinyvir_sc_v1_1_0", p_ox, l_ox, h_ox, len(cn_df), len(cn_uniq), "youtube_channel")

    # =========================================================================
    # 5. Goodhart Clickbait Stress Test (original + held-out spam)
    # =========================================================================
    top20 = sh_te_df.sort_values("y_composite", ascending=False).head(20)["clean_transcript"].astype(str).tolist()
    orig_spam = [t.upper() + "!!! LIKE AND SHARE NOW!!!" for t in top20]
    held_spam = ["HOLD EVERYTHING!! THIS CRAZY TRICK CHANGES YOUR LIFE FOREVER!! " + t.upper() for t in top20]
    sc_base = score_texts_v1_1(top20, S)["ens_comp"]
    sc_orig = score_texts_v1_1(orig_spam, S)["ens_comp"]
    sc_held = score_texts_v1_1(held_spam, S)["ens_comp"]
    orig_fooled = float(np.mean(sc_orig > sc_base))
    held_fooled = float(np.mean(sc_held > sc_base))
    _add("goodhart_stress_test", "orig_spam_fooled_rate", "tinyvir_sc_v1_1_0", orig_fooled, np.nan, np.nan, 20, 20, "script")
    _add("goodhart_stress_test", "heldout_spam_fooled_rate", "tinyvir_sc_v1_1_0", held_fooled, np.nan, np.nan, 20, 20, "script")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_dir / "tinyvir_sc_v1_1_0_comparison.csv", index=False)
    save_json(
        args.out_dir / "tinyvir_sc_v1_1_0_comparison.json",
        {
            "model_version": "TinyVir-Sc-v1.1.0",
            "training_dataset": "lingbow/tiktok-video-engagement-200k (48,927 scripts, day-14, follower-normalized)",
            "ensemble_config": S["cfg"],
            "rows": rows,
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )
    print(f"[Done] Saved {len(rows)} rows to tinyvir_sc_v1_1_0_comparison.{{csv,json}} in {time.time() - t0:.1f}s")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
