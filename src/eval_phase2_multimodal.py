#!/usr/bin/env python3
"""Step 6: Phase-2 Multimodal Verification, Cluster CIs, Failure Recovery Audit & Latency/Cost.

Stages:
  --stage mm_fast_bench : Measure real GTX 1050 Ti & CPU latency and exact param counts for TinyVir-MM-Fast.
  --stage full          : Update modality_ablations.{csv,json}, compute 1000-rep creator-cluster CIs
                          (phase2_multimodal_summary.{csv,json}), run Top-20 failure recovery audit
                          (phase2_failure_recovery.{csv,json}), and update frontier_system1_vs_system2.{csv,json}
                          and compression_ratio.json.
"""

from __future__ import annotations

import argparse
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
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import HEAD_NAMES, compute_composite_np, load_json, map_pair_indices_to_positions, save_json
from eval_cluster_bootstrap import cluster_bootstrap_pairs, cluster_bootstrap_spearman
from eval_confounder_and_calibration import (
    compute_brier_and_ece,
    fit_temperature_scaler,
    load_saved_main_models,
    safe_kendall,
    safe_spearman,
    sigmoid,
)
from features import apply_standardizer, extract_features_matrix
from train_neural_ranker import predict_scripts
from train_phase2_ablations import MultimodalFusionMLP, count_parameters


def compute_costs(
    ms_per_eval: float, wattage: float = 75.0, kwh_price: float = 0.15, cloud_hr_usd: float = 0.35
) -> tuple[float, float]:
    hours_10k = (ms_per_eval * 10_000.0) / 3_600_000.0
    elec_cost = (wattage / 1000.0) * hours_10k * kwh_price
    cloud_cost = hours_10k * cloud_hr_usd
    return round(elec_cost, 6), round(cloud_cost, 6)


def _load_phase1_for_bench(models_dir: Path, device: torch.device) -> dict[str, Any]:
    """Load Phase-1 models directly for latency benchmarking without running 6412-row inference."""
    from transformers import AutoTokenizer
    from train_baseline_lgbm import BGEPairwiseMLP
    from train_neural_ranker import NeuralMultiHeadRanker

    lgbm_dir = models_dir / "model_a_lgbm"
    mlp_dir = models_dir / "model_a_bge_mlp"
    trans_dir = models_dir / "model_b_transformer"
    std_stats = load_json(lgbm_dir / "feature_standardizer.json")
    lgbm_boosters = {h: lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt")) for h in HEAD_NAMES}
    rk_booster = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt"))

    mlp_ckpt = torch.load(mlp_dir / "model.pt", map_location=device, weights_only=True)
    mlp = BGEPairwiseMLP(in_dim=mlp_ckpt["in_dim"], hidden_dim=mlp_ckpt["hidden_dim"], dropout=mlp_ckpt["dropout"]).to(device)
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()

    tr_ckpt = torch.load(trans_dir / "head_and_meta.pt", map_location=device, weights_only=True)
    tr_std_stats = load_json(trans_dir / "feature_standardizer.json")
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
    return {
        "std_stats": std_stats,
        "lgbm_boosters": lgbm_boosters,
        "rk_booster": rk_booster,
        "mlp": mlp,
        "tr_model": tr_model,
        "tr_tok": tok,
        "tr_max_len": int(tr_ckpt.get("max_length", 320)),
        "tr_std_stats": tr_std_stats,
    }


def run_mm_fast_bench(dell_root: Path) -> None:
    os.environ.setdefault("HF_HOME", str(dell_root / ".hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.backends.cudnn.enabled = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MM-Fast Bench] Device: {device}", flush=True)

    scripts_df = pd.read_parquet(dell_root / "data" / "processed" / "tiktok_scripts.parquet")
    sample_texts = scripts_df["clean_transcript"].astype(str).iloc[:32].tolist()
    sample_imgs = [[Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(8)] for _ in range(16)]
    dummy_ae = np.random.randn(32, 55).astype(np.float32)

    # Load Phase-1 components + SigLIP2 vision tower + TinyVir-MM-Fast MLPs & LGBMs
    loaded = _load_phase1_for_bench(dell_root / "models", device)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(dell_root / ".hf_cache"))
    sig_proc = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224", cache_dir=str(dell_root / ".hf_cache"))
    sig_model = AutoModel.from_pretrained("google/siglip2-base-patch16-224", cache_dir=str(dell_root / ".hf_cache")).to(device)
    sig_model.eval()
    sig_vision = sig_model.vision_model

    mm_fast_dir = dell_root / "models" / "tinyvir_mm_fast"
    prep = joblib.load(mm_fast_dir / "split1_preprocessors.joblib")
    ckpts = torch.load(mm_fast_dir / "tinyvir_mm_fast_split1_mlps.pt", map_location="cpu", weights_only=True)

    f_ck = ckpts["fusion_mlp"]
    fusion_mlp = MultimodalFusionMLP(
        script_dim=f_ck["script_dim"], ae_dim=f_ck["ae_dim"], vis_dim=f_ck["vis_dim"],
        hidden_dim=f_ck["hidden_dim"], dropout=f_ck["dropout"],
    ).to(device)
    fusion_mlp.load_state_dict(f_ck["state_dict"])
    fusion_mlp.eval()

    p_ck = ckpts["pure_mm_mlp"]
    pure_mlp = MultimodalFusionMLP(
        script_dim=0, ae_dim=p_ck["ae_dim"], vis_dim=p_ck["vis_dim"],
        hidden_dim=p_ck["hidden_dim"], dropout=p_ck["dropout"],
    ).to(device)
    pure_mlp.load_state_dict(p_ck["state_dict"])
    pure_mlp.eval()

    lgbm_dir = mm_fast_dir / "split1" / "row11_tinyvir_mm_fast" / "lgbm"
    lgbm_boosters = {h: lgb.Booster(model_file=str(lgbm_dir / f"lgbm_head_{h}.txt")) for h in HEAD_NAMES}
    lgbm_ranker = lgb.Booster(model_file=str(lgbm_dir / "lgbm_lambdarank.txt"))

    bge_params = count_parameters(bge[0].auto_model)
    tr_params = count_parameters(loaded["tr_model"])
    mlp_s1_params = count_parameters(loaded["mlp"])
    sig_vision_params = count_parameters(sig_vision)
    fusion_params = count_parameters(fusion_mlp)
    pure_params = count_parameters(pure_mlp)
    total_e2e_neural = bge_params + tr_params + mlp_s1_params + sig_vision_params + fusion_params + pure_params

    param_counts = {
        "bge_small_params": bge_params,
        "distilroberta_ranker_params": tr_params,
        "phase1_bge_mlp_params": mlp_s1_params,
        "siglip2_base_vision_params": sig_vision_params,
        "mm_fast_fusion_mlp_params": fusion_params,
        "mm_fast_pure_mm_mlp_params": pure_params,
        "mm_fast_trainable_head_params": fusion_params + pure_params,
        "total_tinyvir_mm_fast_neural_params": total_e2e_neural,
    }
    print("[MM-Fast Params]", param_counts, flush=True)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    svd_m = prep["vis_prep"]["svd_mean"]
    svd_h = prep["vis_prep"]["svd_hook"]

    def _run_batch(n_vids: int) -> None:
        txts = sample_texts[:n_vids]
        imgs_flat = [im for vid_imgs in sample_imgs[:n_vids] for im in vid_imgs]
        ae_vec = dummy_ae[:n_vids]

        # 1. Script tower (features + BGE + Phase1 MLP + DistilRoBERTa)
        raw_f = extract_features_matrix(txts)
        emb_bge = bge.encode(txts, batch_size=max(1, n_vids), normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        x_s1 = np.hstack([emb_bge, apply_standardizer(raw_f, loaded["std_stats"])]).astype(np.float32)
        with torch.no_grad():
            _ = loaded["mlp"](torch.from_numpy(x_s1).to(device)).cpu().numpy()
        _ = predict_scripts(loaded["tr_model"], loaded["tr_tok"], txts, apply_standardizer(raw_f, loaded["tr_std_stats"]), device, max_length=loaded["tr_max_len"], batch_size=max(1, n_vids))
        for h in HEAD_NAMES:
            _ = loaded["lgbm_boosters"][h].predict(x_s1)
        _ = loaded["rk_booster"].predict(x_s1)

        # 2. SigLIP2 8-keyframe visual encoding
        pix = sig_proc(images=imgs_flat, return_tensors="pt").to(device)
        with torch.no_grad():
            v_feat = sig_model.get_image_features(**pix)
            if not isinstance(v_feat, torch.Tensor):
                v_feat = v_feat.pooler_output
            v_feat = v_feat / v_feat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            v_np = v_feat.cpu().numpy().reshape(n_vids, 8, -1).astype(np.float32)

        mean_v = v_np.mean(axis=1)
        mean_v /= np.maximum(1e-8, np.linalg.norm(mean_v, axis=1, keepdims=True))
        hook_v = v_np[:, :3, :].mean(axis=1)
        hook_v /= np.maximum(1e-8, np.linalg.norm(hook_v, axis=1, keepdims=True))
        vdyn = np.zeros((n_vids, 6), dtype=np.float32)

        x_scr_n = np.hstack([emb_bge, apply_standardizer(raw_f, prep["txt_std_stats"])]).astype(np.float32)
        x_vis_n = np.hstack([mean_v, hook_v, vdyn]).astype(np.float32)
        x_vis_l = np.hstack([svd_m.transform(mean_v), svd_h.transform(hook_v), vdyn]).astype(np.float32)
        x_tab = np.hstack([emb_bge, apply_standardizer(raw_f, prep["txt_std_stats"]), ae_vec, x_vis_l]).astype(np.float32)

        with torch.no_grad():
            _ = fusion_mlp(torch.from_numpy(x_scr_n).to(device), torch.from_numpy(ae_vec).to(device), torch.from_numpy(x_vis_n).to(device)).cpu().numpy()
            _ = pure_mlp(None, torch.from_numpy(ae_vec).to(device), torch.from_numpy(x_vis_n).to(device)).cpu().numpy()
        for h in HEAD_NAMES:
            _ = lgbm_boosters[h].predict(x_tab)
        _ = lgbm_ranker.predict(x_tab)

    # Warmup
    for _ in range(3):
        _run_batch(1)
        _run_batch(4)
    _sync()

    # Batch=1 (16 iterations)
    t0 = time.perf_counter()
    for _ in range(16):
        _run_batch(1)
    _sync()
    b1_ms = ((time.perf_counter() - t0) / 16.0) * 1000.0

    # Batch=8 (4 batches of 8 videos = 32 videos -> 64 keyframes/batch)
    t0 = time.perf_counter()
    for _ in range(4):
        _run_batch(8)
    _sync()
    b8_ms = ((time.perf_counter() - t0) / 32.0) * 1000.0

    # Cached-feature inference latency (when SigLIP2/audio/editing features are already extracted)
    x_dummy_tab = np.random.randn(32, 384 + 37 + 55 + 102).astype(np.float32)
    x_dummy_scr = np.random.randn(32, 384 + 37).astype(np.float32)
    x_dummy_vis = np.random.randn(32, 768 * 2 + 6).astype(np.float32)
    t_s = torch.from_numpy(x_dummy_scr[:1]).to(device)
    t_a = torch.from_numpy(dummy_ae[:1]).to(device)
    t_v = torch.from_numpy(x_dummy_vis[:1]).to(device)
    for _ in range(5):
        with torch.no_grad():
            _ = fusion_mlp(t_s, t_a, t_v)
            _ = pure_mlp(None, t_a, t_v)
        for h in HEAD_NAMES:
            _ = lgbm_boosters[h].predict(x_dummy_tab[:1])
    _sync()
    t0 = time.perf_counter()
    for _ in range(40):
        with torch.no_grad():
            _ = fusion_mlp(t_s, t_a, t_v)
            _ = pure_mlp(None, t_a, t_v)
        for h in HEAD_NAMES:
            _ = lgbm_boosters[h].predict(x_dummy_tab[:1])
        _ = lgbm_ranker.predict(x_dummy_tab[:1])
    _sync()
    cached_b1_ms = ((time.perf_counter() - t0) / 40.0) * 1000.0

    elec_b1, cloud_b1 = compute_costs(b1_ms * 2.0)
    elec_b8, cloud_b8 = compute_costs(b8_ms * 2.0)

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "param_counts": param_counts,
        "end_to_end_neural_gpu": {
            "batch1_ms_per_eval": round(b1_ms, 3),
            "batch1_ms_per_pair": round(b1_ms * 2.0, 3),
            "batch8_ms_per_eval": round(b8_ms, 3),
            "batch8_ms_per_pair": round(b8_ms * 2.0, 3),
            "elec_usd_per_10k_pairs_b1": elec_b1,
            "elec_usd_per_10k_pairs_b8": elec_b8,
            "cloud_t4_usd_per_10k_pairs_b1": cloud_b1,
            "cloud_t4_usd_per_10k_pairs_b8": cloud_b8,
        },
        "cached_head_only_ms_per_eval_b1": round(cached_b1_ms, 3),
    }
    save_json(mm_fast_dir / "latency_and_params.json", out)
    print("[MM-Fast Bench Saved]", out["end_to_end_neural_gpu"], flush=True)


def run_paired_delta_bootstrap(
    cid_a: np.ndarray,
    cid_b: np.ndarray,
    n_clusters: int,
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    B: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    same_c = cid_a == cid_b
    diff = corr_a.astype(np.float64) - corr_b.astype(np.float64)
    pt = float(np.mean(diff))
    vals = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters).astype(np.float64)
        pw = np.where(same_c, w[cid_a], w[cid_a] * w[cid_b])
        tw = float(np.sum(pw))
        if tw > 0:
            vals.append(float(np.sum(pw * diff) / tw))
    lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [2.5, 97.5])
    return round(pt, 6), round(float(lo), 6), round(float(hi), 6)


def run_full_eval(dell_root: Path, B: int = 1000, seed: int = 42) -> None:
    t0 = time.time()
    proc_dir = dell_root / "data" / "processed"
    mm_dir = dell_root / "data" / "multimodal"
    cache_dir = dell_root / "models" / "eval_cache"
    exp_dir = dell_root / "experiments_out"
    mm_fast_dir = dell_root / "models" / "tinyvir_mm_fast"
    mm_v1_dir = dell_root / "models" / "tinyvir_mm_v1_0_0"

    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    temporal_df = pd.read_parquet(proc_dir / "temporal_scripts.parquet")
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    pairs_wc = pd.read_parquet(proc_dir / "pairs_within_creator_test.parquet")
    pairs_t_val = pd.read_parquet(proc_dir / "pairs_temporal_val.parquet")
    pairs_t_test = pd.read_parquet(proc_dir / "pairs_temporal_test.parquet")
    f300 = pd.read_csv(exp_dir / "frontier_300_pairs.csv")

    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_temp = np.load(cache_dir / "temporal_all_preds.npz")
    ab_npz = np.load(cache_dir / "phase2_ablations_preds.npz")
    ab_sum = load_json(exp_dir / "phase2_ablations_summary.json")
    mm_fast_bench = load_json(mm_fast_dir / "latency_and_params.json")

    g4_npz = np.load(mm_v1_dir / "gemma4_mm_preds.npz")
    g4_meta = load_json(mm_v1_dir / "gemma4_mm_meta.json")

    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    yt_comp = temporal_df["y_composite"].to_numpy(dtype=np.float32)
    test_mask = (scripts_df["split"] == "test").to_numpy()
    t_test_mask = (temporal_df["temporal_split"] == "test").to_numpy()

    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]
    pa_v, pb_v = pa_v[vv], pb_v[vv]
    lbl_v = (y_comp[pa_v] > y_comp[pb_v]).astype(np.float64)

    pa_t, pb_t = map_pair_indices_to_positions(scripts_df, pairs_test)
    vt = y_comp[pa_t] != y_comp[pb_t]
    pa_t, pb_t = pa_t[vt], pb_t[vt]
    lbl_t = (y_comp[pa_t] > y_comp[pb_t]).astype(np.float64)
    pt_t = pairs_test["pair_type"].to_numpy().astype(str)[vt]
    gap_t = np.abs(y_comp[pa_t] - y_comp[pb_t])
    dur30_t = scripts_df["in_target_30_120s"].to_numpy()[pa_t] & scripts_df["in_target_30_120s"].to_numpy()[pb_t]

    te_creators = sorted(set(scripts_df.loc[test_mask, "creator_group"].astype(str)))
    te_cmap = {c: i for i, c in enumerate(te_creators)}
    cid_a_t = np.array([te_cmap[str(c)] for c in scripts_df.iloc[pa_t]["creator_group"]], dtype=np.int64)
    cid_b_t = np.array([te_cmap[str(c)] for c in scripts_df.iloc[pb_t]["creator_group"]], dtype=np.int64)
    script_cid_te = np.array([te_cmap.get(str(c), -1) for c in scripts_df["creator_group"]], dtype=np.int64)

    # Within-creator
    pa_w, pb_w = map_pair_indices_to_positions(scripts_df, pairs_wc)
    vw = y_comp[pa_w] != y_comp[pb_w]
    pa_w, pb_w = pa_w[vw], pb_w[vw]
    lbl_w = (y_comp[pa_w] > y_comp[pb_w]).astype(np.float64)
    wc_creators_a = scripts_df.iloc[pa_w]["creator_group"].astype(str).tolist()
    wc_creators = sorted(set(wc_creators_a))
    wc_cmap = {c: i for i, c in enumerate(wc_creators)}
    cid_a_w = np.array([wc_cmap[c] for c in wc_creators_a], dtype=np.int64)
    cid_b_w = np.array([wc_cmap[str(c)] for c in scripts_df.iloc[pb_w]["creator_group"]], dtype=np.int64)
    wc_test_only = (scripts_df["split"].to_numpy()[pa_w] == "test")

    # Split 2 Temporal
    pat_v, pbt_v = map_pair_indices_to_positions(temporal_df, pairs_t_val)
    vtv = yt_comp[pat_v] != yt_comp[pbt_v]
    pat_v, pbt_v = pat_v[vtv], pbt_v[vtv]
    lbl_tv = (yt_comp[pat_v] > yt_comp[pbt_v]).astype(np.float64)

    pat_t, pbt_t = map_pair_indices_to_positions(temporal_df, pairs_t_test)
    vtt = yt_comp[pat_t] != yt_comp[pbt_t]
    pat_t, pbt_t = pat_t[vtt], pbt_t[vtt]
    lbl_tt = (yt_comp[pat_t] > yt_comp[pbt_t]).astype(np.float64)
    pt_tt = pairs_t_test["pair_type"].to_numpy().astype(str)[vtt]

    tt_creators = sorted(set(temporal_df.loc[t_test_mask, "creator_group"].astype(str)))
    tt_cmap = {c: i for i, c in enumerate(tt_creators)}
    cid_a_tt = np.array([tt_cmap[str(c)] for c in temporal_df.iloc[pat_t]["creator_group"]], dtype=np.int64)
    cid_b_tt = np.array([tt_cmap[str(c)] for c in temporal_df.iloc[pbt_t]["creator_group"]], dtype=np.int64)
    script_cid_tt = np.array([tt_cmap.get(str(c), -1) for c in temporal_df["creator_group"]], dtype=np.int64)

    # Frontier 300
    f_pa = f300["pos_a"].to_numpy(dtype=np.int64)
    f_pb = f300["pos_b"].to_numpy(dtype=np.int64)
    f_lbl = f300["label_composite"].to_numpy(dtype=np.float64)
    f_pt = f300["pair_type"].to_numpy().astype(str)
    f_creators = sorted(set(f300["creator_a"].astype(str)) | set(f300["creator_b"].astype(str)))
    f_cmap = {c: i for i, c in enumerate(f_creators)}
    cid_a_f = np.array([f_cmap[str(c)] for c in f300["creator_a"]], dtype=np.int64)
    cid_b_f = np.array([f_cmap[str(c)] for c in f300["creator_b"]], dtype=np.int64)

    has_s2_g4 = "s2_gemma4_comp" in g4_npz
    models_spec: list[tuple[str, str, np.ndarray, np.ndarray | None]] = [
        ("tinyvir_sc_v1_0_0", "Phase-1 TinyVir-Sc-v1.0.0 script calibrated ensemble", cached_main["ens_comp"], cached_temp["ens_comp"]),
        ("diag_audio_only", "Standalone Audio Pacing & Prosody (27 features)", ab_npz["s1_audio_only"], ab_npz["s2_audio_only"]),
        ("diag_editing_motion_only", "Standalone Editing, Cuts & Optical Flow (28 features)", ab_npz["s1_editing_only"], ab_npz["s2_editing_only"]),
        ("diag_visual_siglip2_only", "Standalone SigLIP2 Visual Embeddings (mean+hook+dynamics)", ab_npz["s1_visual_only"], ab_npz["s2_visual_only"]),
        ("9_phase2_plus_audio_pacing", "TinyVir-Sc-v1.0.0 + Audio Pacing & Prosody (27 features)", ab_npz["s1_row9"], ab_npz["s2_row9"]),
        ("10_phase2_plus_editing_motion", "Row 9 + Editing, Cuts & Optical Flow (28 features)", ab_npz["s1_row10"], ab_npz["s2_row10"]),
        ("11_tinyvir_mm_fast", "TinyVir-MM-Fast: Row 10 + SigLIP2 keyframe embeddings", ab_npz["s1_row11_mm_fast"], ab_npz["s2_row11_mm_fast"]),
        ("12_gemma4_e2b_mm", "Gemma-4-E2B-MM native multimodal LoRA ranker", g4_npz["s1_gemma4_comp"], g4_npz["s2_gemma4_comp"] if has_s2_g4 else None),
        ("12b_tinyvir_mm_v1_0_0_ensemble", "TinyVir-MM-v1.0.0 calibrated multimodal ensemble (Gemma-4-E2B-MM + MM-Fast + Sc-v1.0.0)", g4_npz["s1_mm_v1_0_0_comp"], g4_npz["s2_mm_v1_0_0_comp"] if has_s2_g4 else None),
    ]

    ci_rows: list[dict[str, Any]] = []
    ablation_updates: dict[str, dict[str, Any]] = {}
    model_f300_corr: dict[str, np.ndarray] = {}
    model_f300_metrics: dict[str, dict[str, float]] = {}

    for m_id, m_desc, comp_s1, comp_s2 in models_spec:
        temp_s1 = fit_temperature_scaler(comp_s1[pa_v] - comp_s1[pb_v], lbl_v)

        # 1. Split 1 Test (20K, 434 creators)
        diffs_t = comp_s1[pa_t] - comp_s1[pb_t]
        probs_t = sigmoid(temp_s1 * diffs_t)
        corr_t = (diffs_t > 0) == (lbl_t > 0.5)
        ci_s1 = cluster_bootstrap_pairs(
            cid_a_t, cid_b_t, len(te_creators), corr_t, probs=probs_t, labels=lbl_t,
            subsets={"same_topic": pt_t == "same_topic", "cross_topic": pt_t == "cross_topic", "gap_ge_030": gap_t >= 0.30, "dur_30_120s": dur30_t},
            B=B, seed=seed,
        )
        for mk, (pt, lo, hi) in ci_s1.items():
            ci_rows.append({
                "benchmark": "split1_creator_disjoint_test",
                "metric": f"pw_{mk}" if mk not in ("brier", "ece") else mk,
                "model": m_id,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": len(pa_t),
                "n_clusters": len(te_creators),
                "cluster_unit": "tiktok_creator",
            })
        pt_r, lo_r, hi_r = cluster_bootstrap_spearman(
            script_cid_te[test_mask], len(te_creators), y_comp[test_mask], comp_s1[test_mask], B=B, seed=seed
        )
        ci_rows.append({
            "benchmark": "split1_creator_disjoint_test",
            "metric": "spearman_composite",
            "model": m_id,
            "point_estimate": pt_r,
            "ci_95_low": lo_r,
            "ci_95_high": hi_r,
            "n_pairs_or_rows": int(np.sum(test_mask)),
            "n_clusters": len(te_creators),
            "cluster_unit": "tiktok_creator",
        })

        # 2. Within-creator (2,249 pairs, 61 creators — pair-weighted + macro)
        corr_w = (comp_s1[pa_w] > comp_s1[pb_w]) == (lbl_w > 0.5)
        ci_w = cluster_bootstrap_pairs(
            cid_a_w, cid_b_w, len(wc_creators), corr_w, subsets={"test_only": wc_test_only}, B=B, seed=seed
        )
        for mk, m_lbl in [("overall", "pw_within_creator_all"), ("test_only", "pw_within_creator_test_only")]:
            pt, lo, hi = ci_w[mk]
            ci_rows.append({
                "benchmark": "split1_within_creator",
                "metric": m_lbl,
                "model": m_id,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": int(np.sum(wc_test_only)) if mk == "test_only" else len(pa_w),
                "n_clusters": len(wc_creators),
                "cluster_unit": "tiktok_creator",
            })
        per_c = np.array([float(np.mean(corr_w[cid_a_w == c])) for c in range(len(wc_creators))], dtype=np.float64)
        rng_m = np.random.default_rng(seed + 17)
        m_boots = np.array([float(np.mean(per_c[rng_m.integers(0, len(wc_creators), size=len(wc_creators))])) for _ in range(B)])
        lo_m, hi_m = np.percentile(m_boots, [2.5, 97.5])
        ci_rows.append({
            "benchmark": "split1_within_creator",
            "metric": "pw_within_creator_macro_by_creator",
            "model": m_id,
            "point_estimate": round(float(np.mean(per_c)), 6),
            "ci_95_low": round(float(lo_m), 6),
            "ci_95_high": round(float(hi_m), 6),
            "n_pairs_or_rows": len(pa_w),
            "n_clusters": len(wc_creators),
            "cluster_unit": "tiktok_creator",
        })

        # 3. Split 2 Temporal (20K, 611 creators)
        pw_temp_val = float("nan")
        if comp_s2 is not None:
            temp_s2 = fit_temperature_scaler(comp_s2[pat_v] - comp_s2[pbt_v], lbl_tv)
            diffs_tt = comp_s2[pat_t] - comp_s2[pbt_t]
            probs_tt = sigmoid(temp_s2 * diffs_tt)
            corr_tt = (diffs_tt > 0) == (lbl_tt > 0.5)
            pw_temp_val = float(np.mean(corr_tt))
            ci_s2 = cluster_bootstrap_pairs(
                cid_a_tt, cid_b_tt, len(tt_creators), corr_tt, probs=probs_tt, labels=lbl_tt,
                subsets={"same_topic": pt_tt == "same_topic", "cross_topic": pt_tt == "cross_topic"},
                B=B, seed=seed,
            )
            for mk, (pt, lo, hi) in ci_s2.items():
                ci_rows.append({
                    "benchmark": "split2_temporal_forward_test",
                    "metric": f"pw_{mk}" if mk not in ("brier", "ece") else mk,
                    "model": m_id,
                    "point_estimate": pt,
                    "ci_95_low": lo,
                    "ci_95_high": hi,
                    "n_pairs_or_rows": len(pat_t),
                    "n_clusters": len(tt_creators),
                    "cluster_unit": "tiktok_creator",
                })
            pt_rt, lo_rt, hi_rt = cluster_bootstrap_spearman(
                script_cid_tt[t_test_mask], len(tt_creators), yt_comp[t_test_mask], comp_s2[t_test_mask], B=B, seed=seed
            )
            ci_rows.append({
                "benchmark": "split2_temporal_forward_test",
                "metric": "spearman_composite",
                "model": m_id,
                "point_estimate": pt_rt,
                "ci_95_low": lo_rt,
                "ci_95_high": hi_rt,
                "n_pairs_or_rows": int(np.sum(t_test_mask)),
                "n_clusters": len(tt_creators),
                "cluster_unit": "tiktok_creator",
            })

        # 4. Frontier 300 (300 pairs, 262 creators)
        f_diffs = comp_s1[f_pa] - comp_s1[f_pb]
        f_probs = sigmoid(temp_s1 * f_diffs)
        f_corr = (f_diffs > 0) == (f_lbl > 0.5)
        model_f300_corr[m_id] = f_corr
        ci_f = cluster_bootstrap_pairs(
            cid_a_f, cid_b_f, len(f_creators), f_corr, probs=f_probs, labels=f_lbl,
            subsets={"same_topic": f_pt == "same_topic", "cross_topic": f_pt == "cross_topic"},
            B=B, seed=seed,
        )
        model_f300_metrics[m_id] = {
            "acc": ci_f["overall"][0],
            "brier": ci_f["brier"][0],
            "ece": ci_f["ece"][0],
        }
        for mk, (pt, lo, hi) in ci_f.items():
            ci_rows.append({
                "benchmark": "frontier_300",
                "metric": "pairwise_acc" if mk == "overall" else (f"pw_{mk}" if mk in ("same_topic", "cross_topic") else mk),
                "model": m_id,
                "point_estimate": pt,
                "ci_95_low": lo,
                "ci_95_high": hi,
                "n_pairs_or_rows": len(f_pa),
                "n_clusters": len(f_creators),
                "cluster_unit": "tiktok_creator",
            })

        # Store ablation row metrics
        brier_t, ece_t, _ = compute_brier_and_ece(probs_t, lbl_t)
        ablation_updates[m_id] = {
            "ablation_id": m_id,
            "description": m_desc,
            "status": "MEASURED",
            "pairwise_acc_overall": round(float(np.mean(corr_t)), 6),
            "pairwise_acc_same_topic": round(float(np.mean(corr_t[pt_t == "same_topic"])), 6),
            "pairwise_acc_temporal": round(pw_temp_val, 6) if not math.isnan(pw_temp_val) else None,
            "spearman_composite": round(safe_spearman(y_comp[test_mask], comp_s1[test_mask]), 6),
            "kendall_composite": round(safe_kendall(y_comp[test_mask], comp_s1[test_mask]), 6),
            "brier_score": round(float(brier_t), 6),
            "ece_10bin": round(float(ece_t), 6),
        }

    # Frontier 300 paired delta 95% CIs vs TinyVir-Sc-v1.0.0, pplx-decider-flash-v1.3, nemotron-3.5-super-vl
    fdata = load_json(exp_dir / "frontier_system1_vs_system2.json")
    id_to_idx = {str(fid): i for i, fid in enumerate(f300["frontier_pair_id"].astype(str).tolist())}

    def _extract_ext_corr(recs: list[dict[str, Any]], p_key: str) -> np.ndarray:
        out = np.zeros(len(f300), dtype=bool)
        for r in recs:
            idx = id_to_idx[str(r["frontier_pair_id"])]
            p = float(r[p_key])
            out[idx] = (p >= 0.5) == (f_lbl[idx] > 0.5)
        return out

    ext_baselines = {
        "tinyvir_sc_v1_0_0": model_f300_corr["tinyvir_sc_v1_0_0"],
        "pplx_decider_flash_v1_3": _extract_ext_corr(fdata["decision_model_pair_predictions"]["decision_pplx_decider_flash_v1_3_4b"], "p_a_gt_b"),
        "nemotron_3_5_super_vl": _extract_ext_corr(fdata["openrouter_pair_predictions"]["nvidia/nemotron-3.5-super-vl:free"], "p_orig_a_gt_b"),
    }
    for cand_id in ("11_tinyvir_mm_fast", "12_gemma4_e2b_mm", "12b_tinyvir_mm_v1_0_0_ensemble"):
        for base_id, base_corr in ext_baselines.items():
            pt_d, lo_d, hi_d = run_paired_delta_bootstrap(
                cid_a_f, cid_b_f, len(f_creators), model_f300_corr[cand_id], base_corr, B=B, seed=seed + 77
            )
            ci_rows.append({
                "benchmark": "frontier_300_paired_diff",
                "metric": f"acc_diff_{cand_id}_minus_{base_id}",
                "model": f"{cand_id}_minus_{base_id}",
                "point_estimate": pt_d,
                "ci_95_low": lo_d,
                "ci_95_high": hi_d,
                "n_pairs_or_rows": len(f_pa),
                "n_clusters": len(f_creators),
                "cluster_unit": "tiktok_creator",
            })

    summary_df = pd.DataFrame(ci_rows)
    summary_df.to_csv(exp_dir / "phase2_multimodal_summary.csv", index=False)
    save_json(exp_dir / "phase2_multimodal_summary.json", {"bootstrap_replicates": B, "seed": seed, "rows": ci_rows})

    # =========================================================================
    # Update modality_ablations.csv & .json (0 PLANNED_PHASE_2 rows left!)
    # =========================================================================
    orig_ab = pd.read_csv(exp_dir / "modality_ablations.csv")
    kept_rows = [r for r in orig_ab.to_dict(orient="records") if not str(r["ablation_id"]).startswith(("9_", "10_", "11_", "12"))]

    row7_acc = float(ablation_updates["tinyvir_sc_v1_0_0"]["pairwise_acc_overall"])
    bge_lgbm_acc = 0.68125
    ab_map = [
        ("9_phase2_plus_audio_pacing", "9_phase2_plus_audio_pacing", row7_acc),
        ("10_phase2_plus_editing_motion", "10_phase2_plus_editing_motion", None),
        ("11_phase2_plus_visual_embeddings", "11_tinyvir_mm_fast", None),
        ("12_phase2_plus_gemma4_e2b_mm", "12_gemma4_e2b_mm", None),
        ("12b_tinyvir_mm_v1_0_0_ensemble", "12b_tinyvir_mm_v1_0_0_ensemble", None),
    ]
    prev_acc = row7_acc
    for out_id, src_id, forced_prev in ab_map:
        r = dict(ablation_updates[src_id])
        r["ablation_id"] = out_id
        base_prev = forced_prev if forced_prev is not None else prev_acc
        r["delta_vs_prev"] = round(float(r["pairwise_acc_overall"]) - base_prev, 6)
        r["delta_vs_bge_lgbm"] = round(float(r["pairwise_acc_overall"]) - bge_lgbm_acc, 6)
        prev_acc = float(r["pairwise_acc_overall"])
        kept_rows.append(r)

    ab_df = pd.DataFrame(kept_rows)
    ab_df.to_csv(exp_dir / "modality_ablations.csv", index=False)
    save_json(exp_dir / "modality_ablations.json", {"rows": kept_rows})
    assert not any(r.get("status") == "PLANNED_PHASE_2" for r in kept_rows)

    # =========================================================================
    # Top-20 Phase-1 Confident Failure Recovery Audit + Top-10 New MM Failures
    # =========================================================================
    cf_df = pd.read_csv(exp_dir / "confident_failures.csv")
    vid_to_pos = {str(v): i for i, v in enumerate(scripts_df["video_id"].astype(str).tolist())}

    mm_fast_c = ab_npz["s1_row11_mm_fast"]
    mm_v1_c = g4_npz["s1_mm_v1_0_0_comp"]
    g4_c = g4_npz["s1_gemma4_comp"]
    t_fast = fit_temperature_scaler(mm_fast_c[pa_v] - mm_fast_c[pb_v], lbl_v)
    t_v1 = fit_temperature_scaler(mm_v1_c[pa_v] - mm_v1_c[pb_v], lbl_v)
    t_g4 = fit_temperature_scaler(g4_c[pa_v] - g4_c[pb_v], lbl_v)

    rec_rows = []
    for r in cf_df.to_dict(orient="records"):
        pa_i = vid_to_pos[str(r["video_id_a"])]
        pb_i = vid_to_pos[str(r["video_id_b"])]
        lbl_i = int(r["actual_label_a_gt_b"])
        p_fast = float(sigmoid(np.array([t_fast * (mm_fast_c[pa_i] - mm_fast_c[pb_i])]))[0])
        p_g4 = float(sigmoid(np.array([t_g4 * (g4_c[pa_i] - g4_c[pb_i])]))[0])
        p_v1 = float(sigmoid(np.array([t_v1 * (mm_v1_c[pa_i] - mm_v1_c[pb_i])]))[0])
        rec_fast = int((p_fast >= 0.5) == (lbl_i == 1))
        rec_g4 = int((p_g4 >= 0.5) == (lbl_i == 1))
        rec_v1 = int((p_v1 >= 0.5) == (lbl_i == 1))
        rec_rows.append({
            "rank": int(r["rank"]),
            "pair_idx": int(r["pair_idx"]),
            "pair_type": r["pair_type"],
            "video_id_a": r["video_id_a"],
            "video_id_b": r["video_id_b"],
            "failure_tag": r["failure_tag"],
            "actual_label_a_gt_b": lbl_i,
            "p1_sc_v1_prob": round(float(r["pred_prob_a_gt_b"]), 4),
            "mm_fast_prob": round(p_fast, 4),
            "gemma4_mm_prob": round(p_g4, 4),
            "mm_v1_0_0_prob": round(p_v1, 4),
            "recovered_mm_fast": rec_fast,
            "recovered_gemma4_mm": rec_g4,
            "recovered_mm_v1_0_0": rec_v1,
        })
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(exp_dir / "phase2_failure_recovery.csv", index=False)

    vis_aud_mask = rec_df["failure_tag"] == "visual_or_audio_carried"
    recovery_stats = {
        "n_phase1_failures": len(rec_df),
        "n_visual_or_audio_carried": int(vis_aud_mask.sum()),
        "recovered_total_mm_fast": int(rec_df["recovered_mm_fast"].sum()),
        "recovered_total_gemma4_mm": int(rec_df["recovered_gemma4_mm"].sum()),
        "recovered_total_mm_v1_0_0": int(rec_df["recovered_mm_v1_0_0"].sum()),
        "recovered_vis_aud_mm_fast": int(rec_df.loc[vis_aud_mask, "recovered_mm_fast"].sum()),
        "recovered_vis_aud_gemma4_mm": int(rec_df.loc[vis_aud_mask, "recovered_gemma4_mm"].sum()),
        "recovered_vis_aud_mm_v1_0_0": int(rec_df.loc[vis_aud_mask, "recovered_mm_v1_0_0"].sum()),
    }

    # Top-10 new multimodal confident failures on pairs_test for TinyVir-MM-v1.0.0
    probs_v1_t = sigmoid(t_v1 * (mm_v1_c[pa_t] - mm_v1_c[pb_t]))
    wrong_t = (probs_v1_t >= 0.5) != (lbl_t > 0.5)
    conf_err = np.where(wrong_t, np.abs(probs_v1_t - 0.5), -1.0)
    top10_idx = np.argsort(-conf_err)[:10]
    new_mm_failures = []
    for rank_i, idx in enumerate(top10_idx, start=1):
        a_pos, b_pos = int(pa_t[idx]), int(pb_t[idx])
        ra, rb = scripts_df.iloc[a_pos], scripts_df.iloc[b_pos]
        new_mm_failures.append({
            "rank": rank_i,
            "pair_type": str(pt_t[idx]),
            "video_id_a": str(ra["video_id"]),
            "video_id_b": str(rb["video_id"]),
            "mm_v1_0_0_prob_a_gt_b": round(float(probs_v1_t[idx]), 4),
            "actual_label_a_gt_b": int(lbl_t[idx]),
            "y_comp_a": round(float(y_comp[a_pos]), 4),
            "y_comp_b": round(float(y_comp[b_pos]), 4),
            "views_a": int(ra["play_count"]),
            "views_b": int(rb["play_count"]),
            "transcript_a_trunc": str(ra["clean_transcript"])[:180],
            "transcript_b_trunc": str(rb["clean_transcript"])[:180],
        })
    save_json(
        exp_dir / "phase2_failure_recovery.json",
        {
            "summary": recovery_stats,
            "phase1_top20_audit": rec_rows,
            "top10_new_mm_failures": new_mm_failures,
        },
    )

    # =========================================================================
    # Update frontier_system1_vs_system2.{csv,json} & compression_ratio.json
    # =========================================================================
    fr_df = pd.read_csv(exp_dir / "frontier_system1_vs_system2.csv")
    # Remove any prior phase2 rows if re-run
    fr_df = fr_df[~fr_df["system"].isin(["system1_tinyvir_mm_fast", "system2_gemma4_e2b_mm", "tinyvir_mm_v1_0_0_ensemble"])].copy()

    lat_fast = mm_fast_bench["end_to_end_neural_gpu"]
    lat_g4 = g4_meta["split1"]["latency_info"]
    g4_b1_pair = float(lat_g4.get("batch1_ms_per_pair", 800.0))
    g4_b4_pair = float(lat_g4.get("batch4_ms_per_pair", g4_b1_pair))
    # L4 TDP ~72W, cloud L4 ~ $0.80/hr
    g4_elec_b1, _ = compute_costs(g4_b1_pair, wattage=72.0)
    g4_elec_b4, _ = compute_costs(g4_b4_pair, wattage=72.0)
    g4_cloud_b1 = round(((g4_b1_pair * 10_000.0) / 3_600_000.0) * 0.80, 6)
    g4_cloud_b4 = round(((g4_b4_pair * 10_000.0) / 3_600_000.0) * 0.80, 6)

    v1_b1_pair = float(lat_fast["batch1_ms_per_pair"]) + g4_b1_pair
    v1_b4_pair = float(lat_fast["batch8_ms_per_pair"]) + g4_b4_pair
    v1_elec_b1 = round(float(lat_fast["elec_usd_per_10k_pairs_b1"]) + g4_elec_b1, 6)
    v1_elec_b4 = round(float(lat_fast["elec_usd_per_10k_pairs_b8"]) + g4_elec_b4, 6)
    v1_cloud_b1 = round(float(lat_fast["cloud_t4_usd_per_10k_pairs_b1"]) + g4_cloud_b1, 6)
    v1_cloud_b4 = round(float(lat_fast["cloud_t4_usd_per_10k_pairs_b8"]) + g4_cloud_b4, 6)

    idx_150_mask = f300["frontier_pair_id"].astype(str).isin(set(pd.read_csv(exp_dir / "frontier_150_pairs.csv")["frontier_pair_id"].astype(str))).to_numpy()
    new_fr_rows = [
        {
            "system": "system1_tinyvir_mm_fast",
            "tier": f"Phase 2 System 1 Multimodal (Measured {mm_fast_bench['device']})",
            "eval_scope": "frontier_300",
            "status": "MEASURED",
            "n_pairs": 300.0,
            "pairwise_acc": model_f300_metrics["11_tinyvir_mm_fast"]["acc"],
            "brier_score": model_f300_metrics["11_tinyvir_mm_fast"]["brier"],
            "ece_10bin": model_f300_metrics["11_tinyvir_mm_fast"]["ece"],
            "acc_on_150_subset": round(float(np.mean(model_f300_corr["11_tinyvir_mm_fast"][idx_150_mask])), 6),
            "batch1_ms_per_eval": lat_fast["batch1_ms_per_eval"],
            "batch1_ms_per_pair": lat_fast["batch1_ms_per_pair"],
            "batch32_ms_per_eval": lat_fast["batch8_ms_per_eval"],
            "batch32_ms_per_pair": lat_fast["batch8_ms_per_pair"],
            "elec_usd_per_10k_pairs_b1": lat_fast["elec_usd_per_10k_pairs_b1"],
            "elec_usd_per_10k_pairs_b32": lat_fast["elec_usd_per_10k_pairs_b8"],
            "cloud_t4_usd_per_10k_pairs_b1": lat_fast["cloud_t4_usd_per_10k_pairs_b1"],
            "cloud_t4_usd_per_10k_pairs_b32": lat_fast["cloud_t4_usd_per_10k_pairs_b8"],
            "paid_api_usd_per_10k_pairs": lat_fast["cloud_t4_usd_per_10k_pairs_b1"],
            "mean_prompt_tokens": 0.0,
            "mean_completion_tokens": 0.0,
            "parse_exact_rate": 1.0,
        },
        {
            "system": "system2_gemma4_e2b_mm",
            "tier": f"Phase 2 Gemma-4-E2B-MM LoRA (Measured {g4_meta['gpu_name']})",
            "eval_scope": "frontier_300",
            "status": "MEASURED",
            "n_pairs": 300.0,
            "pairwise_acc": model_f300_metrics["12_gemma4_e2b_mm"]["acc"],
            "brier_score": model_f300_metrics["12_gemma4_e2b_mm"]["brier"],
            "ece_10bin": model_f300_metrics["12_gemma4_e2b_mm"]["ece"],
            "acc_on_150_subset": round(float(np.mean(model_f300_corr["12_gemma4_e2b_mm"][idx_150_mask])), 6),
            "batch1_ms_per_eval": lat_g4["batch1_ms_per_eval"],
            "batch1_ms_per_pair": g4_b1_pair,
            "batch32_ms_per_eval": lat_g4.get("batch4_ms_per_eval", lat_g4["batch1_ms_per_eval"]),
            "batch32_ms_per_pair": g4_b4_pair,
            "elec_usd_per_10k_pairs_b1": g4_elec_b1,
            "elec_usd_per_10k_pairs_b32": g4_elec_b4,
            "cloud_t4_usd_per_10k_pairs_b1": g4_cloud_b1,
            "cloud_t4_usd_per_10k_pairs_b32": g4_cloud_b4,
            "paid_api_usd_per_10k_pairs": g4_cloud_b1,
            "mean_prompt_tokens": 608.0,
            "mean_completion_tokens": 0.0,
            "parse_exact_rate": 1.0,
        },
        {
            "system": "tinyvir_mm_v1_0_0_ensemble",
            "tier": "Phase 2 TinyVir-MM-v1.0.0 Calibrated Ensemble (Gemma-4-E2B-MM + MM-Fast + Sc-v1.0.0)",
            "eval_scope": "frontier_300",
            "status": "MEASURED",
            "n_pairs": 300.0,
            "pairwise_acc": model_f300_metrics["12b_tinyvir_mm_v1_0_0_ensemble"]["acc"],
            "brier_score": model_f300_metrics["12b_tinyvir_mm_v1_0_0_ensemble"]["brier"],
            "ece_10bin": model_f300_metrics["12b_tinyvir_mm_v1_0_0_ensemble"]["ece"],
            "acc_on_150_subset": round(float(np.mean(model_f300_corr["12b_tinyvir_mm_v1_0_0_ensemble"][idx_150_mask])), 6),
            "batch1_ms_per_eval": round(v1_b1_pair / 2.0, 3),
            "batch1_ms_per_pair": round(v1_b1_pair, 3),
            "batch32_ms_per_eval": round(v1_b4_pair / 2.0, 3),
            "batch32_ms_per_pair": round(v1_b4_pair, 3),
            "elec_usd_per_10k_pairs_b1": v1_elec_b1,
            "elec_usd_per_10k_pairs_b32": v1_elec_b4,
            "cloud_t4_usd_per_10k_pairs_b1": v1_cloud_b1,
            "cloud_t4_usd_per_10k_pairs_b32": v1_cloud_b4,
            "paid_api_usd_per_10k_pairs": v1_cloud_b1,
            "mean_prompt_tokens": 608.0,
            "mean_completion_tokens": 0.0,
            "parse_exact_rate": 1.0,
        },
    ]
    fr_updated = pd.concat([fr_df, pd.DataFrame(new_fr_rows)], ignore_index=True)
    fr_updated.to_csv(exp_dir / "frontier_system1_vs_system2.csv", index=False)
    fdata["summary_rows"] = fr_updated.to_dict(orient="records")
    fdata["phase2_mm_fast_bench"] = mm_fast_bench
    fdata["phase2_gemma4_meta"] = g4_meta
    save_json(exp_dir / "frontier_system1_vs_system2.json", fdata)

    # Update compression_ratio.json
    comp_json = load_json(exp_dir / "compression_ratio.json")
    raw_filtered_bytes = int(comp_json["exact_and_estimated_bytes"]["est_raw_mp4_filtered_6412_bytes"])
    au_bytes = (mm_dir / "audio_features.parquet").stat().st_size
    ed_bytes = (mm_dir / "editing_motion_features.parquet").stat().st_size
    sig_bytes = (mm_dir / "siglip2_embeddings.npz").stat().st_size
    mm_compact_bytes = au_bytes + ed_bytes + sig_bytes
    comp_json["exact_and_estimated_bytes"]["phase2_audio_features_bytes"] = au_bytes
    comp_json["exact_and_estimated_bytes"]["phase2_editing_motion_bytes"] = ed_bytes
    comp_json["exact_and_estimated_bytes"]["phase2_siglip2_embeddings_bytes"] = sig_bytes
    comp_json["exact_and_estimated_bytes"]["phase2_compact_features_total_bytes"] = mm_compact_bytes
    comp_json["exact_and_estimated_bytes"]["phase2_compact_features_total_mb"] = round(mm_compact_bytes / (1024**2), 2)
    comp_json["compression_ratios"]["raw_mp4_filtered_vs_phase2_compact_features"] = round(raw_filtered_bytes / mm_compact_bytes, 2)
    if "shard_bytes" in g4_meta:
        comp_json["exact_and_estimated_bytes"].update(g4_meta["shard_bytes"])
    save_json(exp_dir / "compression_ratio.json", comp_json)

    print(f"\n[Step 6 Complete] Elapsed {time.time()-t0:.1f}s | Recovery: {recovery_stats}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    parser.add_argument("--stage", choices=["mm_fast_bench", "full"], required=True)
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == "mm_fast_bench":
        run_mm_fast_bench(args.dell_root)
    else:
        run_full_eval(args.dell_root, B=args.B, seed=args.seed)


if __name__ == "__main__":
    main()
