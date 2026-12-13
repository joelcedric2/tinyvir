#!/usr/bin/env python3
"""Suite 3: Cost / Latency / Quality Frontier (System 1 vs System 2) & Blind Human Test Kit.

Run in two sequential stages to respect the 4 GB GTX 1050 Ti GPU Mutex:
  Stage 1 (`--stage s1`): PyTorch/BGE/Transformer sampling, timing & S1 evaluation + Blind Kit generation.
  Stage 2 (`--stage s2`): Query running `llama-server` on port 18090 for all 150 frontier pairs and assemble final CSV/JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import HEAD_NAMES, compute_composite_np, load_json, map_pair_indices_to_positions, save_json
from eval_confounder_and_calibration import compute_brier_and_ece, load_saved_main_models, sigmoid
from features import apply_standardizer, extract_features_matrix
from train_neural_ranker import predict_scripts

_WINNER_RE = re.compile(r"WINNER\s*:\s*([AB])\b", re.IGNORECASE)
_CONF_RE = re.compile(r"CONFIDENCE\s*:\s*(\d{1,3})", re.IGNORECASE)


def sample_frontier_150(
    scripts_df: pd.DataFrame, pairs_test: pd.DataFrame, seed: int = 42
) -> pd.DataFrame:
    """Sample 75 same_topic + 75 cross_topic unseen pairs from pairs_test."""
    same = pairs_test[pairs_test["pair_type"] == "same_topic"].sample(n=75, random_state=seed)
    cross = pairs_test[pairs_test["pair_type"] == "cross_topic"].sample(n=75, random_state=seed)
    sub = pd.concat([same, cross], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    pa, pb = map_pair_indices_to_positions(scripts_df, sub)
    sub = sub.copy()
    sub["frontier_pair_id"] = [f"F{i:03d}" for i in range(len(sub))]
    sub["transcript_a"] = scripts_df.iloc[pa]["clean_transcript"].astype(str).to_numpy()
    sub["transcript_b"] = scripts_df.iloc[pb]["clean_transcript"].astype(str).to_numpy()
    return sub


def compute_costs(ms_per_eval: float, wattage: float = 75.0, kwh_price: float = 0.15, cloud_hr_usd: float = 0.35) -> tuple[float, float]:
    hours_10k = (ms_per_eval * 10_000.0) / 3_600_000.0
    elec_cost = (wattage / 1000.0) * hours_10k * kwh_price
    cloud_cost = hours_10k * cloud_hr_usd
    return round(elec_cost, 6), round(cloud_cost, 6)


def benchmark_s1_latency(
    texts_sample: list[str],
    loaded: dict[str, Any],
    bge: SentenceTransformer,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Measure real GTX 1050 Ti batch=1 latency and batch=32 throughput after warmup."""
    warmup_texts = texts_sample[:8]
    probe_texts_1 = texts_sample[:40]
    probe_texts_32 = (texts_sample * 2)[:128]

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _run_bge_mlp(batch_txts: list[str]) -> np.ndarray:
        raw_f = extract_features_matrix(batch_txts)
        emb = bge.encode(batch_txts, batch_size=len(batch_txts), normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        x = np.hstack([emb, apply_standardizer(raw_f, loaded["std_stats"])]).astype(np.float32)
        with torch.no_grad():
            return loaded["mlp"](torch.from_numpy(x).to(device)).cpu().numpy()

    def _run_transformer(batch_txts: list[str]) -> np.ndarray:
        raw_f = extract_features_matrix(batch_txts)
        tr_f = apply_standardizer(raw_f, loaded["tr_std_stats"])
        return predict_scripts(
            loaded["tr_model"], loaded["tr_tok"], batch_txts, tr_f, device, max_length=loaded["tr_max_len"], batch_size=len(batch_txts)
        )

    def _run_ensemble(batch_txts: list[str]) -> np.ndarray:
        raw_f = extract_features_matrix(batch_txts)
        emb = bge.encode(batch_txts, batch_size=len(batch_txts), normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        x = np.hstack([emb, apply_standardizer(raw_f, loaded["std_stats"])]).astype(np.float32)
        lgbm_h = np.zeros((len(batch_txts), len(HEAD_NAMES)), dtype=np.float32)
        for i, h in enumerate(HEAD_NAMES):
            lgbm_h[:, i] = loaded["lgbm_boosters"][h].predict(x)
        _ = loaded["rk_booster"].predict(x)
        with torch.no_grad():
            _ = loaded["mlp"](torch.from_numpy(x).to(device)).cpu().numpy()
        tr_f = apply_standardizer(raw_f, loaded["tr_std_stats"])
        return predict_scripts(
            loaded["tr_model"], loaded["tr_tok"], batch_txts, tr_f, device, max_length=loaded["tr_max_len"], batch_size=len(batch_txts)
        )

    timings: dict[str, dict[str, float]] = {}
    for name, fn in [
        ("model_a_bge_mlp", _run_bge_mlp),
        ("model_b_transformer", _run_transformer),
        ("calibrated_ensemble", _run_ensemble),
    ]:
        # Warmup
        for _ in range(3):
            fn(warmup_texts[:1])
            fn(warmup_texts)
        _sync()

        # Batch=1
        t0 = time.perf_counter()
        for t in probe_texts_1:
            fn([t])
        _sync()
        b1_ms = ((time.perf_counter() - t0) / len(probe_texts_1)) * 1000.0

        # Batch=32
        t0 = time.perf_counter()
        for s in range(0, len(probe_texts_32), 32):
            fn(probe_texts_32[s : s + 32])
        _sync()
        b32_ms = ((time.perf_counter() - t0) / len(probe_texts_32)) * 1000.0

        timings[name] = {
            "batch1_ms_per_eval": round(b1_ms, 3),
            "batch1_ms_per_pair": round(b1_ms * 2.0, 3),
            "batch32_ms_per_eval": round(b32_ms, 3),
            "batch32_ms_per_pair": round(b32_ms * 2.0, 3),
            "batch32_evals_per_sec": round(1000.0 / max(1e-6, b32_ms), 2),
        }
        print(f"[Timing] {name}: batch1={b1_ms:.2f}ms/eval ({b1_ms*2:.2f}ms/pair), batch32={b32_ms:.2f}ms/eval")
    return timings


def build_blind_human_kit(
    scripts_df: pd.DataFrame,
    pairs_test: pd.DataFrame,
    frontier_df: pd.DataFrame,
    yt_df: pd.DataFrame,
    cn_df: pd.DataFrame,
    cached_main: np.lib.npyio.NpzFile,
    cached_yt: np.lib.npyio.NpzFile,
    cal_params: dict[str, Any],
    out_dir: Path,
    seed: int = 42,
) -> None:
    """Create 100-pair blind human test CSV + hidden answer key JSON."""
    rng = np.random.default_rng(seed)
    temp_a = float(cal_params["temp_scale_a"])
    ens_comp_tt = cached_main["ens_comp"]
    y_comp_tt = scripts_df["y_composite"].to_numpy(dtype=np.float32)

    # 1. 50 TikTok same_topic pairs disjoint from frontier_150
    frontier_keys = set(zip(frontier_df["video_id_a"].tolist(), frontier_df["video_id_b"].tolist()))
    same_pool = pairs_test[pairs_test["pair_type"] == "same_topic"].copy()
    keep_mask = [
        (int(a), int(b)) not in frontier_keys and (int(b), int(a)) not in frontier_keys
        for a, b in zip(same_pool["video_id_a"], same_pool["video_id_b"])
    ]
    same_pool = same_pool[keep_mask].sample(n=50, random_state=seed).reset_index(drop=True)
    pa, pb = map_pair_indices_to_positions(scripts_df, same_pool)

    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []

    for i in range(len(same_pool)):
        ia, ib = int(pa[i]), int(pb[i])
        ra, rb = scripts_df.iloc[ia], scripts_df.iloc[ib]
        swap = bool(rng.random() < 0.5)
        sa, sb = (rb, ra) if swap else (ra, rb)
        ca, cb = (float(ens_comp_tt[ib]), float(ens_comp_tt[ia])) if swap else (float(ens_comp_tt[ia]), float(ens_comp_tt[ib]))
        ya, yb = (float(y_comp_tt[ib]), float(y_comp_tt[ia])) if swap else (float(y_comp_tt[ia]), float(y_comp_tt[ib]))

        p_a = float(sigmoid(np.array([temp_a * (ca - cb)]))[0])
        pid = f"H{len(blind_rows)+1:03d}"
        blind_rows.append({
            "pair_id": pid,
            "domain": "tiktok_same_topic",
            "topic_or_niche": f"cos_sim={float(same_pool.iloc[i]['cosine_sim']):.2f}",
            "script_a": str(sa["clean_transcript"]),
            "script_b": str(sb["clean_transcript"]),
        })
        key_rows.append({
            "pair_id": pid,
            "domain": "tiktok_same_topic",
            "actual_winner": "A" if ya > yb else "B",
            "s1_pred_winner": "A" if p_a >= 0.5 else "B",
            "s1_prob_a": round(p_a, 4),
            "metric_name": "y_composite",
            "metric_a": round(ya, 4),
            "metric_b": round(yb, 4),
            "views_a": int(sa["play_count"]),
            "views_b": int(sb["play_count"]),
            "video_id_a": str(sa["video_id"]),
            "video_id_b": str(sb["video_id"]),
        })

    # 2. 25 YouTube within-channel pairs (>=2x view gap) + 25 Cross-Niche within-niche pairs (>=3x outlier_x)
    yt_s = yt_df[yt_df["transcript"].fillna("").str.strip().ne("")].copy().reset_index(drop=True)
    yt_ens = cached_yt["yt_ens_comp"]
    yt_pairs = []
    for i in range(len(yt_s)):
        for j in range(i + 1, len(yt_s)):
            if yt_s.iloc[i]["channel_label"] != yt_s.iloc[j]["channel_label"]:
                continue
            vi, vj = float(yt_s.iloc[i]["views"]), float(yt_s.iloc[j]["views"])
            if max(vi, vj) / max(1.0, min(vi, vj)) >= 2.0 and yt_s.iloc[i]["channel_outlier_x"] != yt_s.iloc[j]["channel_outlier_x"]:
                yt_pairs.append((i, j))
    rng.shuffle(yt_pairs)
    for i, j in yt_pairs[:25]:
        swap = bool(rng.random() < 0.5)
        ia, ib = (j, i) if swap else (i, j)
        ra, rb = yt_s.iloc[ia], yt_s.iloc[ib]
        p_a = float(sigmoid(np.array([temp_a * (float(yt_ens[ia]) - float(yt_ens[ib]))]))[0])
        oa, ob = float(ra["channel_outlier_x"]), float(rb["channel_outlier_x"])
        pid = f"H{len(blind_rows)+1:03d}"
        blind_rows.append({
            "pair_id": pid,
            "domain": "youtube_my_channel",
            "topic_or_niche": str(ra["channel_label"]),
            "script_a": str(ra["transcript"]),
            "script_b": str(rb["transcript"]),
        })
        key_rows.append({
            "pair_id": pid,
            "domain": "youtube_my_channel",
            "actual_winner": "A" if oa > ob else "B",
            "s1_pred_winner": "A" if p_a >= 0.5 else "B",
            "s1_prob_a": round(p_a, 4),
            "metric_name": "channel_outlier_x",
            "metric_a": round(oa, 4),
            "metric_b": round(ob, 4),
            "views_a": int(ra["views"]),
            "views_b": int(rb["views"]),
            "video_id_a": str(ra["video_id"]),
            "video_id_b": str(rb["video_id"]),
        })

    cn_ens = cached_yt["cn_ens_comp"]
    cn_pairs = []
    for i in range(len(cn_df)):
        for j in range(i + 1, len(cn_df)):
            if cn_df.iloc[i]["niche_tag"] != cn_df.iloc[j]["niche_tag"]:
                continue
            oi, oj = float(cn_df.iloc[i]["outlier_x"]), float(cn_df.iloc[j]["outlier_x"])
            if max(oi, oj) / max(1e-9, min(oi, oj)) >= 3.0 and oi != oj:
                cn_pairs.append((i, j))
    rng.shuffle(cn_pairs)
    for i, j in cn_pairs[:25]:
        swap = bool(rng.random() < 0.5)
        ia, ib = (j, i) if swap else (i, j)
        ra, rb = cn_df.iloc[ia], cn_df.iloc[ib]
        p_a = float(sigmoid(np.array([temp_a * (float(cn_ens[ia]) - float(cn_ens[ib]))]))[0])
        oa, ob = float(ra["outlier_x"]), float(rb["outlier_x"])
        pid = f"H{len(blind_rows)+1:03d}"
        blind_rows.append({
            "pair_id": pid,
            "domain": "youtube_cross_niche",
            "topic_or_niche": str(ra["niche_tag"]),
            "script_a": str(ra["transcript"]),
            "script_b": str(rb["transcript"]),
        })
        key_rows.append({
            "pair_id": pid,
            "domain": "youtube_cross_niche",
            "actual_winner": "A" if oa > ob else "B",
            "s1_pred_winner": "A" if p_a >= 0.5 else "B",
            "s1_prob_a": round(p_a, 4),
            "metric_name": "outlier_x",
            "metric_a": round(oa, 4),
            "metric_b": round(ob, 4),
            "views_a": int(ra["views"]),
            "views_b": int(rb["views"]),
            "video_id_a": str(ra["video_id"]),
            "video_id_b": str(rb["video_id"]),
        })

    # Shuffle combined 100 pairs deterministically
    perm = rng.permutation(len(blind_rows))
    blind_shuffled = []
    key_shuffled = []
    for new_i, old_i in enumerate(perm, start=1):
        new_pid = f"H{new_i:03d}"
        b = dict(blind_rows[old_i])
        k = dict(key_rows[old_i])
        b["pair_id"] = new_pid
        k["pair_id"] = new_pid
        blind_shuffled.append(b)
        key_shuffled.append(k)

    pd.DataFrame(blind_shuffled).to_csv(out_dir / "human_blind_test_100pairs.csv", index=False)
    save_json(out_dir / "human_blind_test_key.json", {"n_pairs": len(key_shuffled), "pairs": key_shuffled})
    print(f"[Suite 3] Built blind human kit: {len(blind_shuffled)} pairs")


def run_stage_s1(args: argparse.Namespace) -> None:
    os.environ.setdefault("HF_HOME", str(args.dell_root / ".hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proc_dir = args.dell_root / "data" / "processed"
    eval_dir = args.dell_root / "data" / "eval"
    cache_dir = args.dell_root / "models" / "eval_cache"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scripts_df = pd.read_parquet(proc_dir / "tiktok_scripts.parquet")
    emb = np.load(proc_dir / "bge_small_embeddings.npy").astype(np.float32)
    pairs_val = pd.read_parquet(proc_dir / "pairs_val.parquet")
    pairs_test = pd.read_parquet(proc_dir / "pairs_test.parquet")
    yt_df = pd.read_parquet(eval_dir / "my_youtube_channels.parquet")
    cn_df = pd.read_parquet(eval_dir / "youtube_cross_niche.parquet")

    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")
    cached_yt = np.load(cache_dir / "youtube_preds.npz")
    cal_params = load_json(cache_dir / "ensemble_calibration.json")

    frontier_df = sample_frontier_150(scripts_df, pairs_test, seed=args.seed)
    frontier_df.to_parquet(eval_dir / "frontier_150_pairs.parquet", index=False)
    # Compact CSV copy for experiments/
    frontier_df[["frontier_pair_id", "pair_type", "video_id_a", "video_id_b", "cosine_sim", "gap", "y_composite_a", "y_composite_b", "label_composite"]].to_csv(
        args.out_dir / "frontier_150_pairs.csv", index=False
    )

    raw_feats = extract_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())
    loaded = load_saved_main_models(args.dell_root / "models", scripts_df, emb, raw_feats, device)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(args.dell_root / ".hf_cache"))

    sample_texts = frontier_df["transcript_a"].iloc[:64].tolist()
    timings = benchmark_s1_latency(sample_texts, loaded, bge, device)

    # Evaluate accuracy, Brier, ECE on the exact 150 pairs
    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]

    pa_f, pb_f = map_pair_indices_to_positions(scripts_df, frontier_df)
    lbls_f = (y_comp[pa_f] > y_comp[pb_f]).astype(np.float64)

    from eval_confounder_and_calibration import fit_temperature_scaler
    s1_results = []
    for name, comp_key in [
        ("model_a_bge_mlp", "mlp_comp"),
        ("model_b_transformer", "tr_comp"),
        ("calibrated_ensemble", "ens_comp"),
    ]:
        comp = cached_main[comp_key]
        temp_a = fit_temperature_scaler(comp[pa_v[vv]] - comp[pb_v[vv]], (y_comp[pa_v[vv]] > y_comp[pb_v[vv]]).astype(np.float64))
        diffs_f = comp[pa_f] - comp[pb_f]
        probs_f = sigmoid(temp_a * diffs_f)
        acc = float(np.mean((diffs_f > 0) == (lbls_f > 0.5)))
        brier, ece, _ = compute_brier_and_ece(probs_f, lbls_f)
        t_info = timings[name]
        # 1 pair = 2 script evals (or 10K evals = 10K single script scorings; cost_per_10k_pairs = 2 * cost_per_10k_evals)
        elec_10k_eval_b32, cloud_10k_eval_b32 = compute_costs(t_info["batch32_ms_per_eval"])
        elec_10k_eval_b1, cloud_10k_eval_b1 = compute_costs(t_info["batch1_ms_per_eval"])
        s1_results.append({
            "system": f"system1_{name}",
            "tier": "System 1 (Measured GTX 1050 Ti)",
            "status": "MEASURED",
            "n_pairs": len(frontier_df),
            "pairwise_acc": round(acc, 6),
            "brier_score": round(brier, 6),
            "ece_10bin": round(ece, 6),
            "batch1_ms_per_eval": t_info["batch1_ms_per_eval"],
            "batch1_ms_per_pair": t_info["batch1_ms_per_pair"],
            "batch32_ms_per_eval": t_info["batch32_ms_per_eval"],
            "batch32_ms_per_pair": t_info["batch32_ms_per_pair"],
            "elec_usd_per_10k_evals_b32": elec_10k_eval_b32,
            "cloud_t4_usd_per_10k_evals_b32": cloud_10k_eval_b32,
            "elec_usd_per_10k_pairs_b1": round(elec_10k_eval_b1 * 2.0, 6),
            "cloud_t4_usd_per_10k_pairs_b1": round(cloud_10k_eval_b1 * 2.0, 6),
        })

    save_json(cache_dir / "frontier_s1_intermediate.json", {"s1_rows": s1_results})
    build_blind_human_kit(scripts_df, pairs_test, frontier_df, yt_df, cn_df, cached_main, cached_yt, cal_params, args.out_dir, seed=args.seed)
    print("[Stage S1] Complete.")


def query_llama_pair(
    url: str,
    model_name: str,
    txt_a: str,
    txt_b: str,
    timeout: float = 120.0,
) -> tuple[str, int, str, float]:
    """Query llama-server OpenAI-compatible chat endpoint for one A/B pair."""
    sys_prompt = (
        "You are an expert short-form video editor judging which spoken script will drive higher "
        "organic engagement rate (comments, shares, saves, likes relative to impressions). "
        "Do NOT assume celebrity status. Compare hook strength, curiosity gap, emotional/value density, "
        "and payoff. Output a brief 2-sentence analysis followed strictly by:\n"
        "WINNER: A  (or WINNER: B)\n"
        "CONFIDENCE: <integer 50 to 99>"
    )
    user_prompt = (
        f"SCRIPT A:\n{txt_a[:1200]}\n\n"
        f"SCRIPT B:\n{txt_b[:1200]}\n\n"
        "Which script wins on organic engagement rate? End with WINNER: A|B and CONFIDENCE: 50-99."
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 220,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not _WINNER_RE.search(content) and msg.get("reasoning_content"):
        content = (content + "\n" + str(msg["reasoning_content"])).strip()

    m_w = _WINNER_RE.search(content)
    m_c = _CONF_RE.search(content)
    winner = m_w.group(1).upper() if m_w else ("A" if "script a" in content.lower() and "script b" not in content.lower() else "A")
    conf = int(m_c.group(1)) if m_c else 65
    conf = max(50, min(99, conf))
    return winner, conf, content, elapsed_ms


def run_stage_s2(args: argparse.Namespace) -> None:
    eval_dir = args.dell_root / "data" / "eval"
    cache_dir = args.dell_root / "models" / "eval_cache"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frontier_df = pd.read_parquet(eval_dir / "frontier_150_pairs.parquet")
    s1_data = load_json(cache_dir / "frontier_s1_intermediate.json")
    comp_ratio_path = args.dell_root / "data" / "processed" / "compression_ratio.json"
    comp_ratios = load_json(comp_ratio_path)["compression_ratios"] if comp_ratio_path.exists() else {}

    url = f"http://127.0.0.1:{args.llama_port}/v1/chat/completions"
    rng = np.random.default_rng(args.seed + 101)
    swaps = rng.random(len(frontier_df)) < 0.5

    # Warmup 2 calls
    for w_i in range(2):
        _ = query_llama_pair(
            url, "TinyJev-4B", frontier_df.iloc[w_i]["transcript_a"], frontier_df.iloc[w_i]["transcript_b"]
        )

    s2_records = []
    latencies_ms = []
    parsed_probs = []
    actual_labels = frontier_df["label_composite"].to_numpy(dtype=np.float64)
    parse_exact = 0

    for i, row in frontier_df.iterrows():
        sw = bool(swaps[i])
        shown_a = str(row["transcript_b"] if sw else row["transcript_a"])
        shown_b = str(row["transcript_a"] if sw else row["transcript_b"])
        winner, conf, raw_reply, ms = query_llama_pair(url, "TinyJev-4B", shown_a, shown_b)
        if _WINNER_RE.search(raw_reply):
            parse_exact += 1

        p_shown_a = (conf / 100.0) if winner == "A" else (1.0 - conf / 100.0)
        p_orig_a = (1.0 - p_shown_a) if sw else p_shown_a
        latencies_ms.append(ms)
        parsed_probs.append(p_orig_a)
        s2_records.append({
            "frontier_pair_id": row["frontier_pair_id"],
            "pair_type": row["pair_type"],
            "swapped": sw,
            "raw_winner": winner,
            "raw_conf": conf,
            "p_orig_a_gt_b": round(p_orig_a, 4),
            "actual_label": int(actual_labels[i]),
            "correct": bool((p_orig_a >= 0.5) == (actual_labels[i] > 0.5)),
            "latency_ms": round(ms, 2),
        })
        if (i + 1) % 25 == 0:
            acc_so_far = np.mean([r["correct"] for r in s2_records])
            print(f"[System 2 TinyJev-4B] {i+1}/150 | acc={acc_so_far:.4f} | mean_ms={np.mean(latencies_ms):.1f}")

    probs_arr = np.asarray(parsed_probs, dtype=np.float64)
    s2_acc = float(np.mean((probs_arr >= 0.5) == (actual_labels > 0.5)))
    s2_brier, s2_ece, _ = compute_brier_and_ece(probs_arr, actual_labels)
    mean_pair_ms = float(np.mean(latencies_ms))
    elec_10k_pairs, cloud_10k_pairs = compute_costs(mean_pair_ms)

    s2_row = {
        "system": "system2_local_tinyjev_4b_q4",
        "tier": "System 2 (Measured Local 4B LLM Judge)",
        "status": "MEASURED",
        "n_pairs": len(frontier_df),
        "pairwise_acc": round(s2_acc, 6),
        "brier_score": round(s2_brier, 6),
        "ece_10bin": round(s2_ece, 6),
        "batch1_ms_per_eval": round(mean_pair_ms / 2.0, 2),
        "batch1_ms_per_pair": round(mean_pair_ms, 2),
        "batch32_ms_per_eval": round(mean_pair_ms / 2.0, 2),
        "batch32_ms_per_pair": round(mean_pair_ms, 2),
        "elec_usd_per_10k_evals_b32": round(elec_10k_pairs / 2.0, 6),
        "cloud_t4_usd_per_10k_evals_b32": round(cloud_10k_pairs / 2.0, 6),
        "elec_usd_per_10k_pairs_b1": elec_10k_pairs,
        "cloud_t4_usd_per_10k_pairs_b1": cloud_10k_pairs,
    }

    # Reference API estimates (600 input tokens + 150 output tokens per pair; published Gemini 2.5 pricing)
    # Gemini 2.5 Flash: $0.15 / 1M input, $0.60 / 1M output -> 10K pairs = 6M in ($0.90) + 1.5M out ($0.90) = $1.80
    # Gemini 2.5 Pro:   $1.25 / 1M input, $10.00 / 1M output -> 10K pairs = 6M in ($7.50) + 1.5M out ($15.00) = $22.50
    ref_rows = [
        {
            "system": "reference_gemini_2_5_flash_est",
            "tier": "System 2 Reference API Estimate (Not Queried)",
            "status": "reference_api_estimate",
            "n_pairs": None,
            "pairwise_acc": None,
            "brier_score": None,
            "ece_10bin": None,
            "batch1_ms_per_eval": 750.0,
            "batch1_ms_per_pair": 1500.0,
            "batch32_ms_per_eval": 750.0,
            "batch32_ms_per_pair": 1500.0,
            "elec_usd_per_10k_evals_b32": 0.90,
            "cloud_t4_usd_per_10k_evals_b32": 0.90,
            "elec_usd_per_10k_pairs_b1": 1.80,
            "cloud_t4_usd_per_10k_pairs_b1": 1.80,
        },
        {
            "system": "reference_gemini_2_5_pro_est",
            "tier": "System 2 Reference API Estimate (Not Queried)",
            "status": "reference_api_estimate",
            "n_pairs": None,
            "pairwise_acc": None,
            "brier_score": None,
            "ece_10bin": None,
            "batch1_ms_per_eval": 2000.0,
            "batch1_ms_per_pair": 4000.0,
            "batch32_ms_per_eval": 2000.0,
            "batch32_ms_per_pair": 4000.0,
            "elec_usd_per_10k_evals_b32": 11.25,
            "cloud_t4_usd_per_10k_evals_b32": 11.25,
            "elec_usd_per_10k_pairs_b1": 22.50,
            "cloud_t4_usd_per_10k_pairs_b1": 22.50,
        },
    ]

    all_rows = s1_data["s1_rows"] + [s2_row] + ref_rows
    ens_row = [r for r in s1_data["s1_rows"] if r["system"] == "system1_calibrated_ensemble"][0]
    mlp_row = [r for r in s1_data["s1_rows"] if r["system"] == "system1_model_a_bge_mlp"][0]

    frontier_comparisons = {
        "ensemble_vs_tinyjev_4b": {
            "s1_acc": ens_row["pairwise_acc"],
            "s2_acc": s2_row["pairwise_acc"],
            "quality_retained_raw_ratio": round(ens_row["pairwise_acc"] / max(1e-6, s2_row["pairwise_acc"]), 4),
            "excess_over_random_ratio": round((ens_row["pairwise_acc"] - 0.5) / (s2_row["pairwise_acc"] - 0.5), 4) if s2_row["pairwise_acc"] > 0.5 else None,
            "speedup_factor_batch1": round(s2_row["batch1_ms_per_pair"] / ens_row["batch1_ms_per_pair"], 2),
            "speedup_factor_batch32": round(s2_row["batch32_ms_per_pair"] / ens_row["batch32_ms_per_pair"], 2),
            "cost_reduction_factor_elec": round(s2_row["elec_usd_per_10k_pairs_b1"] / max(1e-9, ens_row["elec_usd_per_10k_evals_b32"] * 2.0), 2),
            "cost_reduction_vs_gemini_flash_est": round(1.80 / max(1e-9, ens_row["cloud_t4_usd_per_10k_evals_b32"] * 2.0), 1),
        },
        "bge_mlp_vs_tinyjev_4b": {
            "s1_acc": mlp_row["pairwise_acc"],
            "s2_acc": s2_row["pairwise_acc"],
            "quality_retained_raw_ratio": round(mlp_row["pairwise_acc"] / max(1e-6, s2_row["pairwise_acc"]), 4),
            "speedup_factor_batch1": round(s2_row["batch1_ms_per_pair"] / mlp_row["batch1_ms_per_pair"], 2),
            "speedup_factor_batch32": round(s2_row["batch32_ms_per_pair"] / mlp_row["batch32_ms_per_pair"], 2),
        },
        "tinyjev_parse_exact_count": parse_exact,
        "compression_ratios": comp_ratios,
    }

    pd.DataFrame(all_rows).to_csv(args.out_dir / "frontier_system1_vs_system2.csv", index=False)
    save_json(
        args.out_dir / "frontier_system1_vs_system2.json",
        {
            "summary_rows": all_rows,
            "comparisons": frontier_comparisons,
            "s2_pair_predictions": s2_records,
        },
    )
    print("[Stage S2] COMPLETE!")
    print(pd.DataFrame(all_rows)[["system", "status", "pairwise_acc", "brier_score", "batch1_ms_per_pair", "batch32_ms_per_pair", "elec_usd_per_10k_pairs_b1"]].to_string(index=False))
    print("Comparisons:", json.dumps(frontier_comparisons, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["s1", "s2"], required=True)
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--llama_port", type=int, default=18090)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == "s1":
        run_stage_s1(args)
    else:
        run_stage_s2(args)


if __name__ == "__main__":
    main()
