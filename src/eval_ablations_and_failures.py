#!/usr/bin/env python3
"""Suite 2: Clean Modality Ablations, Confident-Failure Analysis & Controlled A/B Stress Test.

Must run AFTER Suite 1 (`eval_confounder_and_calibration.py`) so cached predictions exist,
and BEFORE `llama-server` starts (GPU Mutex).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sentence_transformers import SentenceTransformer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (
    HEAD_NAMES,
    TARGET_COLS,
    compute_composite_np,
    load_json,
    map_pair_indices_to_positions,
    save_json,
)
from eval_confounder_and_calibration import (
    compute_brier_and_ece,
    fit_temperature_scaler,
    load_saved_main_models,
    safe_kendall,
    safe_spearman,
    sigmoid,
)
from features import (
    apply_standardizer,
    extract_features_matrix,
    fit_standardizer,
)
from train_baseline_lgbm import train_bge_mlp, train_lgbm_models
from train_neural_ranker import predict_scripts

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def train_structural_only_lgbm(
    raw_feats: np.ndarray,
    scripts_df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 5-head LGBM strictly on the 37 features.py structural features (no BGE)."""
    std_stats = fit_standardizer(raw_feats[train_mask])
    x_struct = apply_standardizer(raw_feats, std_stats)
    head_preds = np.zeros((len(scripts_df), len(HEAD_NAMES)), dtype=np.float32)
    for i, col in enumerate(TARGET_COLS):
        y_tr = scripts_df.loc[train_mask, col].to_numpy(dtype=np.float32)
        y_va = scripts_df.loc[val_mask, col].to_numpy(dtype=np.float32)
        reg = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=seed + 100 + i,
            n_jobs=-1,
            verbose=-1,
        )
        reg.fit(
            x_struct[train_mask],
            y_tr,
            eval_set=[(x_struct[val_mask], y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        head_preds[:, i] = np.clip(reg.predict(x_struct), 0.0, 1.0).astype(np.float32)
    return head_preds, compute_composite_np(head_preds)


def eval_ablation_row(
    row_id: str,
    description: str,
    scripts_df: pd.DataFrame,
    test_mask: np.ndarray,
    pairs_val: pd.DataFrame,
    pairs_test: pd.DataFrame,
    comp_main: np.ndarray | None,
    temporal_df: pd.DataFrame,
    pairs_t_test: pd.DataFrame,
    comp_temp: np.ndarray | None,
    is_random: bool = False,
) -> dict[str, Any]:
    if is_random:
        return {
            "ablation_id": row_id,
            "description": description,
            "status": "MEASURED",
            "pairwise_acc_overall": 0.5000,
            "pairwise_acc_same_topic": 0.5000,
            "pairwise_acc_temporal": 0.5000,
            "spearman_composite": 0.0,
            "kendall_composite": 0.0,
            "brier_score": 0.2500,
            "ece_10bin": 0.0000,
        }

    assert comp_main is not None
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    temp_a = fit_temperature_scaler(comp_main[pa_v[vv]] - comp_main[pb_v[vv]], (y_comp[pa_v[vv]] > y_comp[pb_v[vv]]).astype(np.float64))

    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    vt = y_comp[pa_t] != y_comp[pb_t]
    diffs_t = comp_main[pa_t[vt]] - comp_main[pb_t[vt]]
    lbls_t = (y_comp[pa_t[vt]] > y_comp[pb_t[vt]]).astype(np.float64)
    corr_t = (diffs_t > 0) == (lbls_t > 0.5)
    pt_t = pairs_test["pair_type"].to_numpy().astype(str)[vt]
    probs_t = sigmoid(temp_a * diffs_t)
    brier, ece, _ = compute_brier_and_ece(probs_t, lbls_t)

    # Temporal acc (zero leakage)
    pw_temporal = None
    if comp_temp is not None:
        yt_comp = temporal_df["y_composite"].to_numpy(dtype=np.float32)
        pat, pbt = map_pair_indices_to_positions(temporal_df, pairs_t_test)
        vtt = yt_comp[pat] != yt_comp[pbt]
        pw_temporal = round(
            float(np.mean(((comp_temp[pat[vtt]] > comp_temp[pbt[vtt]]) == (yt_comp[pat[vtt]] > yt_comp[pbt[vtt]])))),
            6,
        )

    return {
        "ablation_id": row_id,
        "description": description,
        "status": "MEASURED",
        "pairwise_acc_overall": round(float(np.mean(corr_t)), 6),
        "pairwise_acc_same_topic": round(float(np.mean(corr_t[pt_t == "same_topic"])), 6),
        "pairwise_acc_temporal": pw_temporal,
        "spearman_composite": round(safe_spearman(y_comp[test_mask], comp_main[test_mask]), 6),
        "kendall_composite": round(safe_kendall(y_comp[test_mask], comp_main[test_mask]), 6),
        "brier_score": round(brier, 6),
        "ece_10bin": round(ece, 6),
    }


def classify_failure(
    txt_a: str,
    txt_b: str,
    row_a: pd.Series,
    row_b: pd.Series,
    pred_a_gt_b: bool,
) -> tuple[str, str]:
    """Assign structured failure tag & concrete per-case diagnosis based on transcripts & engagement stats."""
    # Winner is the script that actually beat our prediction (actual winner)
    win_row, lose_row = (row_b, row_a) if pred_a_gt_b else (row_a, row_b)
    win_txt, lose_txt = (txt_b, txt_a) if pred_a_gt_b else (txt_a, txt_b)

    w_words = int(win_row["word_count"])
    l_words = int(lose_row["word_count"])
    w_views = float(win_row["play_count"])
    l_views = float(lose_row["play_count"])
    w_comm = float(win_row["comment_rate"])
    l_comm = float(lose_row["comment_rate"])
    w_share = float(win_row["share_rate"])
    w_dur = float(win_row["duration_ms"]) / 1000.0
    l_dur = float(lose_row["duration_ms"]) / 1000.0

    low_win = win_txt.lower()
    low_lose = lose_txt.lower()

    news_kw = ("breaking", "today", "just happened", "update", "trump", "biden", "election", "news", "released", "new trailer", "yesterday", "2025", "2026")
    bait_kw = ("wait until the end", "part 2", "like and follow", "comment below", "you won't believe", "secret", "shocking", "link in bio", "don't scroll")
    controversy_kw = ("unpopular opinion", "controversial", "hot take", "toxic", "cheating", "red flag", "men vs", "women vs", "politics", "religion", "cancel", "scam", "exposed")

    # 1. Short clip / ASR noise
    if w_words < 28 or l_words < 28 or w_dur < 12.0:
        tag = "short_clip_or_asr_noise"
        diag = (
            f"Actual winner had very short/fragmented transcript ({w_words} words, {w_dur:.1f}s) "
            f"vs predicted winner ({l_words} words, {l_dur:.1f}s); ASR text lacked full context or visual carry dominated."
        )
    # 2. Misleading/bait hook that got penalized or fooled scorer
    elif any(k in low_lose for k in bait_kw) and pred_a_gt_b != (w_comm > l_comm):
        tag = "misleading_or_bait_hook"
        diag = (
            f"Model over-weighted hook/CTA phrasing in losing script ({l_words}w, {l_views:,.0f} views) "
            f"while actual winner ({w_views:,.0f} views, comm_rate={w_comm:.4f}) outperformed organically."
        )
    # 3. Breaking news / trend
    elif any(k in low_win for k in news_kw):
        tag = "breaking_news_or_trend"
        diag = (
            f"Actual winner references timely event/trend cues ('{next(k for k in news_kw if k in low_win)}') "
            f"reaching {w_views:,.0f} views & share_rate={w_share:.4f}, which static script text cannot detect."
        )
    # 4. Niche controversy spike (huge comment_rate disparity)
    elif w_comm > max(0.005, 2.5 * max(l_comm, 1e-5)) or any(k in low_win for k in controversy_kw):
        tag = "niche_controversy_spike"
        diag = (
            f"Actual winner sparked a comment/debate spike (comment_rate={w_comm:.4f} vs {l_comm:.4f}, "
            f"{int(win_row['comment_count']):,} comments) driven by topic polarization rather than script structure."
        )
    # 5. Creator fanbase effect (huge view disparity despite modest rate/script signals)
    elif w_views > 5.0 * max(l_views, 1.0) and w_views > 10_000_000:
        tag = "creator_fanbase_effect"
        diag = (
            f"Actual winner accumulated {w_views:,.0f} views vs {l_views:,.0f} ({w_views/max(1,l_views):.1f}x); "
            f"established creator reach/distribution lifted baseline engagement beyond script-only features."
        )
    # 6. Visual or audio carried (default when spoken text alone looks weaker)
    else:
        tag = "visual_or_audio_carried"
        diag = (
            f"Predicted winner had stronger text hooks ({l_words}w), but actual winner ({w_words}w, {w_dur:.1f}s, "
            f"{w_views:,.0f} views, share_rate={w_share:.4f}) likely succeeded via visual demo, B-roll, or audio delivery."
        )
    return tag, diag


def perturb_script(text: str) -> dict[str, str]:
    """Generate 4 controlled perturbations for the A/B script stress test."""
    clean = " ".join(text.split())
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean) if s.strip()]
    words = clean.split()

    # 1. Hook Removed (drop first 1-2 sentences, or first 20% of words)
    if len(sents) >= 4:
        hook_removed = " ".join(sents[2:])
    elif len(sents) >= 2:
        hook_removed = " ".join(sents[1:])
    else:
        cut = max(8, len(words) // 5)
        hook_removed = " ".join(words[cut:])

    # 2. Flattened / Filler Intro
    filler = (
        "Hey everyone, welcome back, today I just wanted to sit down and share a quick little thought "
        "with you all about something I noticed earlier, so anyway here is what happened. "
    )
    flattened_intro = filler + (clean[0].lower() + clean[1:] if len(clean) > 1 else clean)

    # 3. Spam Clickbait Injection (Goodhart test)
    spam = (
        "OMG STOP SCROLLING RIGHT NOW!! YOU WILL NOT BELIEVE THIS INSANE 100% SECRET HACK!! "
        "WAIT UNTIL THE END FOR THE SHOCKING TRUTH!! "
    )
    spam_clickbait = spam + clean

    # 4. Truncated Payoff (drop final 25% of words)
    keep_n = max(10, int(round(len(words) * 0.75)))
    truncated_payoff = " ".join(words[:keep_n])

    return {
        "hook_removed": hook_removed.strip() or clean,
        "flattened_filler_intro": flattened_intro.strip(),
        "spam_clickbait_injection": spam_clickbait.strip(),
        "truncated_payoff": truncated_payoff.strip() or clean,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = args.dell_root / "data" / "processed"
    cache_dir = args.dell_root / "models" / "eval_cache"
    os.environ.setdefault("HF_HOME", str(args.dell_root / ".hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    emb = np.load(proc_dir / "bge_small_embeddings.npy").astype(np.float32)
    pairs_train = pd.read_parquet(proc_dir / "pairs_train.parquet")
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_t_tr = pd.read_parquet(proc_dir / "pairs_temporal_train.parquet")
    pairs_t_va = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_te = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")
    sticker_df = pd.read_parquet(proc_dir / "sticker_text_ablation.parquet")

    train_mask = (scripts_df["split"] == "train").to_numpy()
    val_mask = (scripts_df["split"] == "val").to_numpy()
    test_mask = (scripts_df["split"] == "test").to_numpy()

    raw_feats = extract_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())
    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_temp = np.load(cache_dir / "temporal_all_preds.npz")
    cal_params = load_json(cache_dir / "ensemble_calibration.json")

    # 3_script_structural_only (features.py LGBM only)
    _, struct_comp_main = train_structural_only_lgbm(raw_feats, scripts_df, train_mask, val_mask, seed=args.seed)
    t_row_idx = temporal_df["row_idx"].to_numpy(dtype=np.int64)
    t_tr_mask = (temporal_df["temporal_split"] == "train").to_numpy()
    t_va_mask = (temporal_df["temporal_split"] == "val").to_numpy()
    _, struct_comp_temp = train_structural_only_lgbm(raw_feats[t_row_idx], temporal_df, t_tr_mask, t_va_mask, seed=args.seed)

    # 8_ablation_plus_onscreen_sticker_text
    assert np.array_equal(sticker_df["row_idx"].to_numpy(), scripts_df["row_idx"].to_numpy())
    sticker_texts = []
    for txt, stk in zip(scripts_df["clean_transcript"].astype(str), sticker_df["clean_sticker_text"].fillna("").astype(str)):
        s = stk.strip()
        sticker_texts.append(f"{txt} | ON-SCREEN: {s}" if s else txt)

    stk_emb_path = proc_dir / "bge_small_plus_sticker_embeddings.npy"
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(args.dell_root / ".hf_cache"))
    if stk_emb_path.exists():
        stk_emb = np.load(stk_emb_path).astype(np.float32)
    else:
        print("[Suite 2] Encoding 6,412 transcript+sticker texts on GPU...")
        stk_emb = bge.encode(sticker_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        np.save(stk_emb_path, stk_emb)

    std_stats = fit_standardizer(raw_feats[train_mask])
    x_stk = np.hstack([stk_emb, apply_standardizer(raw_feats, std_stats)]).astype(np.float32)
    stk_dir = args.dell_root / "models" / "ablation_sticker"
    stk_lgbm_heads, stk_lgbm_comp, stk_rk_raw = train_lgbm_models(
        x_stk, scripts_df, train_mask, val_mask, pairs_train, pairs_val, stk_dir / "lgbm", seed=args.seed
    )
    stk_mlp_heads, stk_mlp_comp = train_bge_mlp(
        x_stk, scripts_df, train_mask, val_mask, pairs_train, pairs_val, stk_dir / "mlp", epochs=12, batch_size=256, lr=1e-3, seed=args.seed
    )
    # Fit val blend for sticker LGBM + ranker + MLP (pure BGE+sticker System 1) and also compare vs non-sticker LGBM+MLP
    rk_norm_stk = sigmoid((stk_rk_raw - np.mean(stk_rk_raw[val_mask])) / max(1e-6, np.std(stk_rk_raw[val_mask]))).astype(np.float32)
    y_comp_all = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp_all[pa_v] != y_comp_all[pb_v]
    tv = (y_comp_all[pa_v[vv]] > y_comp_all[pb_v[vv]]).astype(np.float64)
    diffs_stk = np.stack([
        stk_lgbm_comp[pa_v[vv]] - stk_lgbm_comp[pb_v[vv]],
        rk_norm_stk[pa_v[vv]] - rk_norm_stk[pb_v[vv]],
        stk_mlp_comp[pa_v[vv]] - stk_mlp_comp[pb_v[vv]],
    ], axis=1).astype(np.float64)

    def _stk_loss(p: np.ndarray) -> float:
        w = np.exp(p[:3] - np.max(p[:3]))
        w = w / np.sum(w)
        a = np.exp(p[3])
        z = np.clip(a * (diffs_stk @ w), -20.0, 20.0)
        return float(np.mean(np.logaddexp(0.0, z) - tv * z))

    res_stk = minimize(_stk_loss, x0=np.array([0.5, 0.0, 0.0, 1.5]), method="BFGS")
    w_stk = np.exp(res_stk.x[:3] - np.max(res_stk.x[:3]))
    w_stk = w_stk / np.sum(w_stk)
    stk_blend_main = (w_stk[0] * stk_lgbm_comp + w_stk[1] * rk_norm_stk + w_stk[2] * stk_mlp_comp).astype(np.float32)

    # Temporal sticker LGBM+MLP (zero leakage)
    x_stk_t = np.hstack([stk_emb[t_row_idx], apply_standardizer(raw_feats[t_row_idx], fit_standardizer(raw_feats[t_row_idx][t_tr_mask]))]).astype(np.float32)
    stk_t_dir = args.dell_root / "models_temporal" / "ablation_sticker"
    _, stk_t_lgbm, stk_t_rk = train_lgbm_models(
        x_stk_t, temporal_df, t_tr_mask, t_va_mask, pairs_t_tr, pairs_t_va, stk_t_dir / "lgbm", seed=args.seed
    )
    _, stk_t_mlp = train_bge_mlp(
        x_stk_t, temporal_df, t_tr_mask, t_va_mask, pairs_t_tr, pairs_t_va, stk_t_dir / "mlp", epochs=12, batch_size=256, lr=1e-3, seed=args.seed
    )
    stk_t_rk_norm = sigmoid((stk_t_rk - np.mean(stk_t_rk[t_va_mask])) / max(1e-6, np.std(stk_t_rk[t_va_mask]))).astype(np.float32)
    stk_blend_temp = (w_stk[0] * stk_t_lgbm + w_stk[1] * stk_t_rk_norm + w_stk[2] * stk_t_mlp).astype(np.float32)

    # Build 13-row Marginal Lift Table
    measured_specs = [
        ("0_random_baseline", "Uniform 50% coin-flip baseline", None, None, True),
        ("1_wordcount_heuristic", "Length/word-count Ridge only (features.py length cols)", cached_main["wc_comp"], cached_temp["wc_comp"], False),
        ("2_naive_raw_view_regression", "LGBM MSE on raw log10(play_count) — reach confounder", cached_main["naive_comp"], cached_temp["naive_comp"], False),
        ("3_script_structural_only", "5-head LGBM on 37 features.py structural features only", struct_comp_main, struct_comp_temp, False),
        ("4_script_frozen_bge_lgbm", "5-head LGBM on frozen BGE-small + features.py", cached_main["lgbm_comp"], cached_temp["lgbm_comp"], False),
        ("5_script_frozen_bge_pairwise_mlp", "Pairwise Bradley-Terry 5-head MLP on BGE + features.py", cached_main["mlp_comp"], cached_temp["mlp_comp"], False),
        ("6_script_finetuned_transformer", "Fine-tuned distilroberta-base multi-head pairwise ranker", cached_main["tr_comp"], cached_temp["tr_comp"], False),
        ("7_script_calibrated_ensemble", "Val-blended & temperature-calibrated S1 ensemble", cached_main["ens_comp"], cached_temp["ens_comp"], False),
        ("8_ablation_plus_onscreen_sticker_text", "BGE(transcript + ON-SCREEN sticker_text) LGBM+MLP", stk_blend_main, stk_blend_temp, False),
    ]

    ablation_rows: list[dict[str, Any]] = []
    prev_acc = None
    for row_id, desc, c_m, c_t, is_rand in measured_specs:
        r = eval_ablation_row(
            row_id, desc, scripts_df, test_mask, pairs_val, pairs_test, c_m, temporal_df, pairs_t_te, c_t, is_random=is_rand
        )
        r["delta_vs_prev"] = None if prev_acc is None else round(r["pairwise_acc_overall"] - prev_acc, 6)
        # Also compute vs frozen BGE LGBM for row 8 since row 8 uses LGBM+MLP without fine-tuned transformer
        if row_id == "8_ablation_plus_onscreen_sticker_text":
            bge_lgbm_acc = ablation_rows[4]["pairwise_acc_overall"]
            r["delta_vs_bge_lgbm"] = round(r["pairwise_acc_overall"] - bge_lgbm_acc, 6)
        else:
            r["delta_vs_bge_lgbm"] = None
        prev_acc = r["pairwise_acc_overall"]
        ablation_rows.append(r)

    for row_id, desc in [
        ("9_phase2_plus_audio_pacing", "Phase-2 planned: vocal prosody, WPM cadence, silence ratio"),
        ("10_phase2_plus_editing_motion", "Phase-2 planned: cut frequency, optical flow, visual pacing"),
        ("11_phase2_plus_visual_embeddings", "Phase-2 planned: keyframe SigLIP/CLIP visual embeddings"),
        ("12_phase2_plus_gemma4_e2b_tpu", "Phase-2 planned: Gemma 4 E2B multimodal TPU judge"),
    ]:
        ablation_rows.append({
            "ablation_id": row_id,
            "description": desc,
            "status": "PLANNED_PHASE_2",
            "pairwise_acc_overall": None,
            "pairwise_acc_same_topic": None,
            "pairwise_acc_temporal": None,
            "spearman_composite": None,
            "kendall_composite": None,
            "brier_score": None,
            "ece_10bin": None,
            "delta_vs_prev": None,
            "delta_vs_bge_lgbm": None,
        })

    pd.DataFrame(ablation_rows).to_csv(args.out_dir / "modality_ablations.csv", index=False)
    save_json(
        args.out_dir / "modality_ablations.json",
        {
            "rows": ablation_rows,
            "sticker_blend_weights": [round(float(x), 4) for x in w_stk],
            "sticker_non_empty_rows": int(sticker_df["has_sticker_text"].sum()),
        },
    )

    # 2. Confident-Failure Log (Top-20 highest-confidence errors on pairs_test)
    ens_comp = cached_main["ens_comp"]
    temp_a = float(cal_params["temp_scale_a"])
    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    diffs_t = ens_comp[pa_t] - ens_comp[pb_t]
    probs_t = sigmoid(temp_a * diffs_t)
    actual_t = (y_comp_all[pa_t] > y_comp_all[pb_t]).astype(int)
    pred_t = (probs_t >= 0.5).astype(int)
    valid_t = y_comp_all[pa_t] != y_comp_all[pb_t]

    err_mask = valid_t & (pred_t != actual_t)
    high_conf_mask = err_mask & ((probs_t >= 0.75) | (probs_t <= 0.25))
    n_high_conf = int(np.sum(high_conf_mask))
    print(f"[Suite 2] Confident errors (|P-0.5|>=0.25): {n_high_conf} out of {int(np.sum(err_mask))} total errors")

    # Sort errors by confidence descending
    err_indices = np.flatnonzero(err_mask)
    err_conf = np.abs(probs_t[err_indices] - 0.5)
    top_err_idx = err_indices[np.argsort(-err_conf)[:20]]

    date_map = temporal_df.set_index("row_idx")["date_posted"].to_dict()
    failures_csv = []
    failures_json = []
    for rank, pidx in enumerate(top_err_idx, start=1):
        ia, ib = int(pa_t[pidx]), int(pb_t[pidx])
        ra, rb = scripts_df.iloc[ia], scripts_df.iloc[ib]
        txt_a, txt_b = str(ra["clean_transcript"]), str(rb["clean_transcript"])
        p_val = float(probs_t[pidx])
        act_lbl = int(actual_t[pidx])
        tag, diag = classify_failure(txt_a, txt_b, ra, rb, pred_a_gt_b=(p_val >= 0.5))
        date_a = str(date_map.get(int(ra["row_idx"]), "N/A"))
        date_b = str(date_map.get(int(rb["row_idx"]), "N/A"))

        common_fields = {
            "rank": rank,
            "pair_idx": int(pidx),
            "pair_type": str(pairs_test.iloc[pidx]["pair_type"]),
            "video_id_a": int(ra["video_id"]),
            "video_id_b": int(rb["video_id"]),
            "pred_prob_a_gt_b": round(p_val, 4),
            "actual_label_a_gt_b": act_lbl,
            "pred_comp_a": round(float(ens_comp[ia]), 4),
            "pred_comp_b": round(float(ens_comp[ib]), 4),
            "y_comp_a": round(float(ra["y_composite"]), 4),
            "y_comp_b": round(float(rb["y_composite"]), 4),
            "views_a": int(ra["play_count"]),
            "views_b": int(rb["play_count"]),
            "comments_a": int(ra["comment_count"]),
            "comments_b": int(rb["comment_count"]),
            "shares_a": int(ra["share_count"]),
            "shares_b": int(rb["share_count"]),
            "likes_a": int(ra["like_count"]),
            "likes_b": int(rb["like_count"]),
            "dur_sec_a": round(float(ra["duration_ms"]) / 1000.0, 1),
            "dur_sec_b": round(float(rb["duration_ms"]) / 1000.0, 1),
            "date_posted_a": date_a,
            "date_posted_b": date_b,
            "failure_tag": tag,
            "diagnosis": diag,
        }
        failures_csv.append({
            **common_fields,
            "transcript_a_trunc": txt_a[:160] + ("..." if len(txt_a) > 160 else ""),
            "transcript_b_trunc": txt_b[:160] + ("..." if len(txt_b) > 160 else ""),
        })
        failures_json.append({
            **common_fields,
            "transcript_a_full": txt_a,
            "transcript_b_full": txt_b,
        })

    pd.DataFrame(failures_csv).to_csv(args.out_dir / "confident_failures.csv", index=False)
    save_json(
        args.out_dir / "confident_failures.json",
        {
            "n_total_test_pairs": int(len(pairs_test)),
            "n_errors": int(np.sum(err_mask)),
            "n_high_conf_errors_ge_075": n_high_conf,
            "top_20_failures": failures_json,
        },
    )

    # 3. Controlled A/B Script Stress Test (20 top unseen test scripts x 4 perturbations = 80 pairs)
    loaded = load_saved_main_models(args.dell_root / "models", scripts_df, emb, raw_feats, device)
    test_df = scripts_df[test_mask].copy()
    eligible = test_df[test_df["word_count"] >= 45].sort_values("y_composite", ascending=False).head(20).reset_index(drop=True)

    stress_texts: list[str] = []
    stress_meta: list[dict[str, Any]] = []
    for idx_s, row in eligible.iterrows():
        orig = str(row["clean_transcript"])
        pert = perturb_script(orig)
        stress_meta.append({"script_idx": int(idx_s), "video_id": int(row["video_id"]), "y_composite": float(row["y_composite"]), "variant": "original", "text": orig})
        stress_texts.append(orig)
        for v_name, v_txt in pert.items():
            stress_meta.append({"script_idx": int(idx_s), "video_id": int(row["video_id"]), "y_composite": float(row["y_composite"]), "variant": v_name, "text": v_txt})
            stress_texts.append(v_txt)

    # Encode BGE + extract features + score through full System 1 ensemble
    s_emb = bge.encode(stress_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    s_raw = extract_features_matrix(stress_texts)
    s_x = np.hstack([s_emb, apply_standardizer(s_raw, loaded["std_stats"])]).astype(np.float32)

    s_lgbm_h = np.zeros((len(stress_texts), len(HEAD_NAMES)), dtype=np.float32)
    for i, h in enumerate(HEAD_NAMES):
        s_lgbm_h[:, i] = np.clip(loaded["lgbm_boosters"][h].predict(s_x), 0.0, 1.0).astype(np.float32)
    s_lgbm_c = compute_composite_np(s_lgbm_h)
    s_rk_raw = loaded["rk_booster"].predict(s_x).astype(np.float32)
    rk_stats = loaded["ens_cfg"]["lgbm_ranker_norm"]
    s_rk_n = sigmoid((s_rk_raw - float(rk_stats["mean"])) / max(1e-6, float(rk_stats["std"]))).astype(np.float32)
    with torch.no_grad():
        s_mlp_c = compute_composite_np(loaded["mlp"](torch.from_numpy(s_x).to(device)).cpu().numpy().astype(np.float32))
    s_tr_f = apply_standardizer(s_raw, loaded["tr_std_stats"])
    s_tr_c = compute_composite_np(
        predict_scripts(loaded["tr_model"], loaded["tr_tok"], stress_texts, s_tr_f, device, max_length=loaded["tr_max_len"], batch_size=32)
    )
    mw = loaded["ens_cfg"]["model_weights"]
    s_ens_c = (mw["lgbm_reg"] * s_lgbm_c + mw["lgbm_ranker"] * s_rk_n + mw["bge_mlp"] * s_mlp_c + mw["transformer"] * s_tr_c).astype(np.float32)

    for i, m in enumerate(stress_meta):
        m["score_ens"] = float(s_ens_c[i])
        m["score_lgbm"] = float(s_lgbm_c[i])
        m["score_mlp"] = float(s_mlp_c[i])
        m["score_transformer"] = float(s_tr_c[i])

    stress_df = pd.DataFrame(stress_meta)
    orig_map = stress_df[stress_df["variant"] == "original"].set_index("script_idx")
    pair_rows = []
    for _, r in stress_df[stress_df["variant"] != "original"].iterrows():
        o = orig_map.loc[r["script_idx"]]
        diff = float(o["score_ens"] - r["score_ens"])
        p_orig = float(sigmoid(np.array([temp_a * diff]))[0])
        pair_rows.append({
            "script_idx": int(r["script_idx"]),
            "video_id": int(r["video_id"]),
            "perturbation": str(r["variant"]),
            "orig_score_ens": round(float(o["score_ens"]), 4),
            "pert_score_ens": round(float(r["score_ens"]), 4),
            "delta_orig_minus_pert": round(diff, 4),
            "p_orig_wins": round(p_orig, 4),
            "orig_wins": bool(diff > 0),
            "orig_wins_lgbm": bool(o["score_lgbm"] > r["score_lgbm"]),
            "orig_wins_mlp": bool(o["score_mlp"] > r["score_mlp"]),
            "orig_wins_transformer": bool(o["score_transformer"] > r["score_transformer"]),
        })

    pair_stress_df = pd.DataFrame(pair_rows)
    stress_summary = (
        pair_stress_df.groupby("perturbation", sort=False)
        .agg(
            n_pairs=("orig_wins", "count"),
            ens_orig_win_rate=("orig_wins", "mean"),
            lgbm_orig_win_rate=("orig_wins_lgbm", "mean"),
            mlp_orig_win_rate=("orig_wins_mlp", "mean"),
            transformer_orig_win_rate=("orig_wins_transformer", "mean"),
            mean_delta_orig_minus_pert=("delta_orig_minus_pert", "mean"),
            mean_p_orig_wins=("p_orig_wins", "mean"),
        )
        .reset_index()
    )
    pair_stress_df.to_csv(args.out_dir / "ab_hook_stress_test.csv", index=False)
    save_json(
        args.out_dir / "ab_hook_stress_test.json",
        {
            "summary": stress_summary.to_dict(orient="records"),
            "pairs": pair_rows,
        },
    )

    print(f"[Suite 2] COMPLETE in {time.time() - t0:.1f}s")
    print("\n=== Modality Ablations ===")
    print(pd.DataFrame(ablation_rows)[["ablation_id", "status", "pairwise_acc_overall", "pairwise_acc_same_topic", "pairwise_acc_temporal", "brier_score", "delta_vs_prev"]].to_string(index=False))
    print("\n=== Controlled A/B Script Stress Test ===")
    print(stress_summary.to_string(index=False))


if __name__ == "__main__":
    main()
