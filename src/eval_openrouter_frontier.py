#!/usr/bin/env python3
"""Real Frontier System-2 Baseline via OpenRouter (:free) + Apples-to-Apples Cost/Latency Frontier.

Stages:
  --stage build_and_s1 : Build stratified 300-pair frontier set (F000-F299), score S1 models on Dell GPU,
                         measure batch=1 & batch=32 timing, save S1 per-pair probabilities.
  --stage smoke        : Run 2-pair smoke test against OpenRouter :free frontier models (requires OPENROUTER_API_KEY env).
  --stage openrouter   : Run OpenRouter frontier judge across 300 pairs with incremental JSONL checkpointing.
  --stage finalize     : Combine S1 (300 & 150 pairs), OpenRouter Frontier S2, and TinyJev-4B (150 pairs)
                         with strict apples-to-apples cost assertions into frontier_system1_vs_system2.{csv,json}.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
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

from common import load_json, map_pair_indices_to_positions, save_json
from eval_confounder_and_calibration import (
    compute_brier_and_ece,
    fit_temperature_scaler,
    load_saved_main_models,
    sigmoid,
)
from eval_frontier_s1_vs_s2 import benchmark_s1_latency, compute_costs
from features import extract_features_matrix

_WINNER_RE = re.compile(r"WINNER\s*:\s*([AB])\b", re.IGNORECASE)
_CONF_RE = re.compile(r"CONFIDENCE\s*:\s*(\d{1,3})", re.IGNORECASE)

# Published OpenRouter paid-SKU pricing (USD per 1M tokens) verified from /api/v1/models on 2026-12-13
OPENROUTER_PAID_PRICING = {
    "google/gemma-4-31b-it:free": {
        "paid_sku": "google/gemma-4-31b-it",
        "prompt_per_m": 0.20,
        "completion_per_m": 0.40,
        "label": "system2_frontier_gemma4_31b",
        "display": "System 2 Frontier: Google Gemma 4 31B Instruct (OpenRouter)",
    },
    "nvidia/nemotron-3-ultra-550b-a55b:free": {
        "paid_sku": "nvidia/nemotron-3-ultra-550b-a55b",
        "prompt_per_m": 0.30,
        "completion_per_m": 1.20,
        "label": "system2_frontier_nemotron_550b",
        "display": "System 2 Frontier: NVIDIA Nemotron 3 Ultra 550B (OpenRouter)",
    },
    "nvidia/nemotron-3.5-super-vl:free": {
        "paid_sku": "nvidia/nemotron-3.5-super-vl",
        "prompt_per_m": 0.15,
        "completion_per_m": 0.47,
        "label": "system2_frontier_nemotron_3_5_super",
        "display": "System 2 Frontier: NVIDIA Nemotron 3.5 Super VL (OpenRouter)",
    },
    "google/gemma-4-26b-a4b-it:free": {
        "paid_sku": "google/gemma-4-26b-a4b-it",
        "prompt_per_m": 0.0675,
        "completion_per_m": 0.2025,
        "label": "system2_frontier_gemma4_26b_a4b",
        "display": "System 2 Frontier: Google Gemma 4 26B A4B (OpenRouter)",
    },
}


def build_frontier_300(
    scripts_df: pd.DataFrame,
    pairs_test: pd.DataFrame,
    frontier_150_path: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Extend existing F000-F149 with 150 more stratified unseen pairs (total 150 same_topic + 150 cross_topic)."""
    f150 = pd.read_parquet(frontier_150_path).copy()
    existing_keys = set(zip(f150["video_id_a"].tolist(), f150["video_id_b"].tolist()))
    existing_keys |= set(zip(f150["video_id_b"].tolist(), f150["video_id_a"].tolist()))

    rem = pairs_test[
        ~pairs_test.apply(lambda r: (int(r["video_id_a"]), int(r["video_id_b"])) in existing_keys, axis=1)
    ].copy()
    add_same = rem[rem["pair_type"] == "same_topic"].sample(n=75, random_state=seed + 1)
    add_cross = rem[rem["pair_type"] == "cross_topic"].sample(n=75, random_state=seed + 1)
    f150_add = pd.concat([add_same, add_cross], ignore_index=True).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    pa_add, pb_add = map_pair_indices_to_positions(scripts_df, f150_add)
    f150_add["frontier_pair_id"] = [f"F{150 + i:03d}" for i in range(len(f150_add))]
    f150_add["transcript_a"] = scripts_df.iloc[pa_add]["clean_transcript"].astype(str).to_numpy()
    f150_add["transcript_b"] = scripts_df.iloc[pb_add]["clean_transcript"].astype(str).to_numpy()

    f300 = pd.concat([f150, f150_add], ignore_index=True)

    # Attach creator_a, creator_b, row_idx_a, row_idx_b for cluster-bootstrap CIs
    pa_all, pb_all = map_pair_indices_to_positions(scripts_df, f300)
    f300["pos_a"] = pa_all.astype(np.int64)
    f300["pos_b"] = pb_all.astype(np.int64)
    f300["creator_a"] = scripts_df.iloc[pa_all]["creator_group"].astype(str).to_numpy()
    f300["creator_b"] = scripts_df.iloc[pb_all]["creator_group"].astype(str).to_numpy()
    return f300


def run_build_and_s1(args: argparse.Namespace) -> None:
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
    cached_main = np.load(cache_dir / "tiktok_all_preds.npz")

    f300 = build_frontier_300(scripts_df, pairs_test, eval_dir / "frontier_150_pairs.parquet", seed=args.seed)
    f300.to_parquet(eval_dir / "frontier_300_pairs.parquet", index=False)
    f300[
        [
            "frontier_pair_id",
            "pair_type",
            "video_id_a",
            "video_id_b",
            "pos_a",
            "pos_b",
            "creator_a",
            "creator_b",
            "cosine_sim",
            "gap",
            "y_composite_a",
            "y_composite_b",
            "label_composite",
        ]
    ].to_csv(args.out_dir / "frontier_300_pairs.csv", index=False)

    # Load S1 models and run fresh timing on Dell GTX 1050 Ti
    raw_feats = extract_features_matrix(scripts_df["clean_transcript"].astype(str).tolist())
    loaded = load_saved_main_models(args.dell_root / "models", scripts_df, emb, raw_feats, device)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(device), cache_folder=str(args.dell_root / ".hf_cache"))
    sample_texts = f300["transcript_a"].iloc[:64].tolist()
    timings = benchmark_s1_latency(sample_texts, loaded, bge, device)

    y_comp = scripts_df["y_composite"].to_numpy(dtype=np.float32)
    pa_v, pb_v = map_pair_indices_to_positions(scripts_df, pairs_val)
    vv = y_comp[pa_v] != y_comp[pb_v]

    pa_300 = f300["pos_a"].to_numpy(dtype=np.int64)
    pb_300 = f300["pos_b"].to_numpy(dtype=np.int64)
    lbls_300 = (y_comp[pa_300] > y_comp[pb_300]).astype(np.float64)

    s1_models: dict[str, Any] = {}
    for name, comp_key in [
        ("model_a_bge_mlp", "mlp_comp"),
        ("model_b_transformer", "tr_comp"),
        ("calibrated_ensemble", "ens_comp"),
    ]:
        comp = cached_main[comp_key]
        temp_a = fit_temperature_scaler(comp[pa_v[vv]] - comp[pb_v[vv]], (y_comp[pa_v[vv]] > y_comp[pb_v[vv]]).astype(np.float64))
        diffs_300 = comp[pa_300] - comp[pb_300]
        probs_300 = sigmoid(temp_a * diffs_300)

        acc_300 = float(np.mean((diffs_300 > 0) == (lbls_300 > 0.5)))
        brier_300, ece_300, _ = compute_brier_and_ece(probs_300, lbls_300)

        acc_150 = float(np.mean((diffs_300[:150] > 0) == (lbls_300[:150] > 0.5)))
        brier_150, ece_150, _ = compute_brier_and_ece(probs_300[:150], lbls_300[:150])

        t_info = timings[name]
        # Compute per-10k-pairs explicitly for BOTH batch=1 and batch=32 (1 pair = 2 evals)
        elec_10k_pair_b1, cloud_10k_pair_b1 = compute_costs(t_info["batch1_ms_per_pair"])
        elec_10k_pair_b32, cloud_10k_pair_b32 = compute_costs(t_info["batch32_ms_per_pair"])

        s1_models[name] = {
            "system": f"system1_{name}",
            "tier": "System 1 (Measured GTX 1050 Ti)",
            "status": "MEASURED",
            "temp_scale_a": round(float(temp_a), 6),
            "n_pairs_300": 300,
            "acc_300": round(acc_300, 6),
            "brier_300": round(brier_300, 6),
            "ece_300": round(ece_300, 6),
            "n_pairs_150": 150,
            "acc_150": round(acc_150, 6),
            "brier_150": round(brier_150, 6),
            "ece_150": round(ece_150, 6),
            "batch1_ms_per_eval": t_info["batch1_ms_per_eval"],
            "batch1_ms_per_pair": t_info["batch1_ms_per_pair"],
            "batch32_ms_per_eval": t_info["batch32_ms_per_eval"],
            "batch32_ms_per_pair": t_info["batch32_ms_per_pair"],
            "elec_usd_per_10k_pairs_b1": elec_10k_pair_b1,
            "elec_usd_per_10k_pairs_b32": elec_10k_pair_b32,
            "cloud_t4_usd_per_10k_pairs_b1": cloud_10k_pair_b1,
            "cloud_t4_usd_per_10k_pairs_b32": cloud_10k_pair_b32,
            "probs_300": [round(float(p), 6) for p in probs_300],
        }
        print(f"[S1 {name}] n=300 acc={acc_300:.4f} (n=150 acc={acc_150:.4f}) | b1={t_info['batch1_ms_per_pair']:.2f}ms/pair (${elec_10k_pair_b1:.5f}/10k) | b32={t_info['batch32_ms_per_pair']:.2f}ms/pair (${elec_10k_pair_b32:.5f}/10k)")

    save_json(cache_dir / "frontier_300_s1.json", {"models": s1_models})
    print("[Stage build_and_s1] Complete.")


def query_openrouter_pair(
    api_key: str,
    model_id: str,
    txt_a: str,
    txt_b: str,
    timeout: float = 90.0,
) -> tuple[str, int, str, float, int, int, bool]:
    """Query OpenRouter chat completions for one A/B pair. Never logs API key."""
    sys_prompt = (
        "You are an expert short-form video strategist judging which spoken script will drive higher "
        "organic engagement rate (comments, shares, saves, likes relative to views). "
        "Do NOT assume creator fame. Compare hook strength, curiosity gap, emotional/value density, "
        "retention pacing, and payoff. Reply concisely in 1-2 sentences followed strictly by:\n"
        "WINNER: A  (or WINNER: B)\n"
        "CONFIDENCE: <integer 50 to 99>"
    )
    user_prompt = (
        f"SCRIPT A:\n{txt_a[:1300]}\n\n"
        f"SCRIPT B:\n{txt_b[:1300]}\n\n"
        "Which script wins on organic engagement rate? End strictly with WINNER: A|B and CONFIDENCE: 50-99."
    )
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 1600,
        "reasoning": {"effort": "low"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/virality-s1",
        "X-Title": "virality-s1-frontier-eval",
    }

    last_err: Exception | None = None
    for attempt in range(6):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if "error" in data:
                code = data["error"].get("code")
                if code in (429, 502, 503, 504):
                    raise RuntimeError(f"OpenRouter transient error {code}: {data['error'].get('message')}")
                raise RuntimeError(f"OpenRouter error: {data['error']}")
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
            search_text = content if _WINNER_RE.search(content) else f"{content}\n{reasoning}".strip()

            m_w = _WINNER_RE.search(search_text)
            m_c = _CONF_RE.search(search_text)
            exact = m_w is not None
            if m_w:
                winner = m_w.group(1).upper()
            else:
                low = search_text.lower()
                if "script b" in low and "script a" not in low:
                    winner = "B"
                else:
                    winner = "A"
            conf = int(m_c.group(1)) if m_c else 65
            conf = max(50, min(99, conf))

            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
            return winner, conf, content[:300], elapsed_ms, in_tok, out_tok, exact
        except urllib.error.HTTPError as e:
            last_err = e
            wait_s = min(45.0, (2.0 ** attempt) + 0.5)
            if e.code in (429, 500, 502, 503, 504):
                print(f"[OpenRouter retry {attempt+1}/6] HTTP {e.code}, sleeping {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            body = ""
            try:
                body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            raise RuntimeError(f"OpenRouter HTTP {e.code}: {body}") from e
        except Exception as e:
            last_err = e
            wait_s = min(30.0, (2.0 ** attempt) + 0.5)
            print(f"[OpenRouter retry {attempt+1}/6] {type(e).__name__}: {e}, sleeping {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"OpenRouter failed after retries: {last_err}")


def run_smoke(args: argparse.Namespace) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY env var is required")
    f300 = pd.read_parquet(args.dell_root / "data" / "eval" / "frontier_300_pairs.parquet")
    candidates = args.models or [
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
    ]
    for model_id in candidates:
        print(f"=== Smoke testing {model_id} ===")
        for idx in range(2):
            row = f300.iloc[idx]
            w, c, txt, ms, tin, tout, exact = query_openrouter_pair(
                api_key, model_id, str(row["transcript_a"]), str(row["transcript_b"])
            )
            print(
                f"  {row['frontier_pair_id']} winner={w} conf={c} exact={exact} "
                f"ms={ms:.0f} tok={tin}+{tout} reply={txt.replace(chr(10), ' ')[:120]}"
            )


def run_openrouter(args: argparse.Namespace) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY env var is required")

    f300 = pd.read_parquet(args.dell_root / "data" / "eval" / "frontier_300_pairs.parquet")
    runs_dir = args.dell_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed + 202)
    swaps = rng.random(len(f300)) < 0.5
    max_pairs = min(args.max_pairs, len(f300))

    models = args.models or ["google/gemma-4-31b-it:free"]
    for model_id in models:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
        ckpt_path = runs_dir / f"openrouter_frontier_{slug}.jsonl"
        done_map: dict[str, dict[str, Any]] = {}
        if ckpt_path.exists():
            with open(ckpt_path) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        done_map[rec["frontier_pair_id"]] = rec
        print(f"[{model_id}] Resuming from {len(done_map)}/{max_pairs} saved pairs -> {ckpt_path}", flush=True)

        pending = [i for i in range(max_pairs) if str(f300.iloc[i]["frontier_pair_id"]) not in done_map]
        lock = threading.Lock()
        stop_flag = threading.Event()

        def _process_one(i: int) -> None:
            if stop_flag.is_set():
                return
            row = f300.iloc[i]
            pid = str(row["frontier_pair_id"])
            sw = bool(swaps[i])
            shown_a = str(row["transcript_b"] if sw else row["transcript_a"])
            shown_b = str(row["transcript_a"] if sw else row["transcript_b"])
            try:
                winner, conf, _reply_snip, ms, tin, tout, exact = query_openrouter_pair(
                    api_key, model_id, shown_a, shown_b
                )
            except Exception as e:
                print(f"[{model_id}] Failed on {pid}: {e}", flush=True)
                if "401" in str(e) or "402" in str(e) or "403" in str(e):
                    stop_flag.set()
                return

            p_shown_a = (conf / 100.0) if winner == "A" else (1.0 - conf / 100.0)
            p_orig_a = (1.0 - p_shown_a) if sw else p_shown_a
            actual = int(row["label_composite"])
            rec = {
                "frontier_pair_id": pid,
                "model_id": model_id,
                "pair_type": str(row["pair_type"]),
                "swapped": sw,
                "raw_winner": winner,
                "raw_conf": conf,
                "parse_exact": exact,
                "p_orig_a_gt_b": round(p_orig_a, 4),
                "actual_label": actual,
                "correct": bool((p_orig_a >= 0.5) == (actual > 0.5)),
                "latency_ms": round(ms, 2),
                "prompt_tokens": tin,
                "completion_tokens": tout,
            }
            with lock:
                with open(ckpt_path, "a") as out_f:
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                done_map[pid] = rec
                n_done = len(done_map)
                if n_done % 25 == 0 or n_done == max_pairs:
                    acc_now = float(np.mean([r["correct"] for r in done_map.values()]))
                    exact_now = sum(1 for r in done_map.values() if r["parse_exact"])
                    mean_ms = float(np.mean([r["latency_ms"] for r in done_map.values()]))
                    print(
                        f"[{model_id}] {n_done}/{max_pairs} | acc={acc_now:.4f} | "
                        f"parse_exact={exact_now}/{n_done} | mean_ms={mean_ms:.0f}",
                        flush=True,
                    )
            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(_process_one, pending))


def run_finalize(args: argparse.Namespace) -> None:
    eval_dir = args.dell_root / "data" / "eval"
    cache_dir = args.dell_root / "models" / "eval_cache"
    runs_dir = args.dell_root / "runs"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f300 = pd.read_parquet(eval_dir / "frontier_300_pairs.parquet")
    s1_data = load_json(cache_dir / "frontier_300_s1.json")["models"]
    comp_ratio_path = args.dell_root / "data" / "processed" / "compression_ratio.json"
    comp_ratios = load_json(comp_ratio_path)["compression_ratios"] if comp_ratio_path.exists() else {}

    # Preserve TinyJev-4B measured records on F000-F149 from existing frontier_system1_vs_system2.json
    prev_frontier_path = args.out_dir / "frontier_system1_vs_system2.json"
    prev_frontier = load_json(prev_frontier_path) if prev_frontier_path.exists() else {}
    tinyjev_records = prev_frontier.get("s2_pair_predictions", [])

    # Load OpenRouter frontier results
    or_records_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_id in OPENROUTER_PAID_PRICING:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
        p = runs_dir / f"openrouter_frontier_{slug}.jsonl"
        if p.exists():
            recs = [json.loads(line) for line in open(p) if line.strip()]
            if recs:
                # Sort by frontier_pair_id order
                order_map = {pid: idx for idx, pid in enumerate(f300["frontier_pair_id"].tolist())}
                recs.sort(key=lambda r: order_map.get(r["frontier_pair_id"], 999999))
                or_records_by_model[model_id] = recs

    summary_rows: list[dict[str, Any]] = []

    # 1. System-1 rows (300 pairs + 150-pair matched slice)
    for key in ["model_a_bge_mlp", "model_b_transformer", "calibrated_ensemble"]:
        m = s1_data[key]
        summary_rows.append({
            "system": m["system"],
            "tier": m["tier"],
            "eval_scope": "frontier_300",
            "status": "MEASURED",
            "n_pairs": m["n_pairs_300"],
            "pairwise_acc": m["acc_300"],
            "brier_score": m["brier_300"],
            "ece_10bin": m["ece_300"],
            "acc_on_150_subset": m["acc_150"],
            "batch1_ms_per_eval": m["batch1_ms_per_eval"],
            "batch1_ms_per_pair": m["batch1_ms_per_pair"],
            "batch32_ms_per_eval": m["batch32_ms_per_eval"],
            "batch32_ms_per_pair": m["batch32_ms_per_pair"],
            "elec_usd_per_10k_pairs_b1": m["elec_usd_per_10k_pairs_b1"],
            "elec_usd_per_10k_pairs_b32": m["elec_usd_per_10k_pairs_b32"],
            "cloud_t4_usd_per_10k_pairs_b1": m["cloud_t4_usd_per_10k_pairs_b1"],
            "cloud_t4_usd_per_10k_pairs_b32": m["cloud_t4_usd_per_10k_pairs_b32"],
            "paid_api_usd_per_10k_pairs": m["cloud_t4_usd_per_10k_pairs_b1"],
            "mean_prompt_tokens": 0.0,
            "mean_completion_tokens": 0.0,
            "parse_exact_rate": 1.0,
        })

    # 2. OpenRouter Frontier System-2 rows (REAL measured API judges!)
    or_summaries: dict[str, dict[str, Any]] = {}
    for model_id, recs in or_records_by_model.items():
        meta = OPENROUTER_PAID_PRICING[model_id]
        probs = np.array([r["p_orig_a_gt_b"] for r in recs], dtype=np.float64)
        lbls = np.array([r["actual_label"] for r in recs], dtype=np.float64)
        acc = float(np.mean((probs >= 0.5) == (lbls > 0.5)))
        brier, ece, _ = compute_brier_and_ece(probs, lbls)
        mean_ms = float(np.mean([r["latency_ms"] for r in recs]))
        mean_in = float(np.mean([r["prompt_tokens"] for r in recs]))
        mean_out = float(np.mean([r["completion_tokens"] for r in recs]))
        parse_rate = float(np.mean([1.0 if r.get("parse_exact", True) else 0.0 for r in recs]))

        # Matched 150 subset (F000-F149)
        recs_150 = [r for r in recs if int(r["frontier_pair_id"][1:]) < 150]
        acc_150 = float(np.mean([r["correct"] for r in recs_150])) if recs_150 else None

        # Paid equivalent USD / 10k pairs = 10000 * (in_tok*p_in + out_tok*p_out) / 1e6
        paid_10k = 10_000.0 * (mean_in * meta["prompt_per_m"] + mean_out * meta["completion_per_m"]) / 1_000_000.0

        row = {
            "system": meta["label"],
            "tier": f"{meta['display']} [paid SKU: {meta['paid_sku']}]",
            "eval_scope": f"frontier_{len(recs)}",
            "status": "MEASURED",
            "n_pairs": len(recs),
            "pairwise_acc": round(acc, 6),
            "brier_score": round(brier, 6),
            "ece_10bin": round(ece, 6),
            "acc_on_150_subset": round(acc_150, 6) if acc_150 is not None else None,
            "batch1_ms_per_eval": round(mean_ms / 2.0, 2),
            "batch1_ms_per_pair": round(mean_ms, 2),
            "batch32_ms_per_eval": round(mean_ms / 2.0, 2),
            "batch32_ms_per_pair": round(mean_ms, 2),
            "elec_usd_per_10k_pairs_b1": None,
            "elec_usd_per_10k_pairs_b32": None,
            "cloud_t4_usd_per_10k_pairs_b1": round(paid_10k, 4),
            "cloud_t4_usd_per_10k_pairs_b32": round(paid_10k, 4),
            "paid_api_usd_per_10k_pairs": round(paid_10k, 4),
            "mean_prompt_tokens": round(mean_in, 1),
            "mean_completion_tokens": round(mean_out, 1),
            "parse_exact_rate": round(parse_rate, 4),
        }
        summary_rows.append(row)
        or_summaries[model_id] = row

    # 3. TinyJev-4B local 4B baseline (from existing measured 150-pair run)
    tinyjev_row = None
    if tinyjev_records:
        probs_tj = np.array([r["p_orig_a_gt_b"] for r in tinyjev_records], dtype=np.float64)
        lbls_tj = np.array([r["actual_label"] for r in tinyjev_records], dtype=np.float64)
        acc_tj = float(np.mean((probs_tj >= 0.5) == (lbls_tj > 0.5)))
        brier_tj, ece_tj, _ = compute_brier_and_ece(probs_tj, lbls_tj)
        mean_ms_tj = float(np.mean([r["latency_ms"] for r in tinyjev_records]))
        elec_tj, cloud_tj = compute_costs(mean_ms_tj)
        tinyjev_row = {
            "system": "system2_local_tinyjev_4b_q4",
            "tier": "System 2 (Measured Local 4B LLM Judge — Weak Baseline)",
            "eval_scope": "frontier_150",
            "status": "MEASURED",
            "n_pairs": len(tinyjev_records),
            "pairwise_acc": round(acc_tj, 6),
            "brier_score": round(brier_tj, 6),
            "ece_10bin": round(ece_tj, 6),
            "acc_on_150_subset": round(acc_tj, 6),
            "batch1_ms_per_eval": round(mean_ms_tj / 2.0, 2),
            "batch1_ms_per_pair": round(mean_ms_tj, 2),
            "batch32_ms_per_eval": round(mean_ms_tj / 2.0, 2),
            "batch32_ms_per_pair": round(mean_ms_tj, 2),
            "elec_usd_per_10k_pairs_b1": elec_tj,
            "elec_usd_per_10k_pairs_b32": elec_tj,
            "cloud_t4_usd_per_10k_pairs_b1": cloud_tj,
            "cloud_t4_usd_per_10k_pairs_b32": cloud_tj,
            "paid_api_usd_per_10k_pairs": cloud_tj,
            "mean_prompt_tokens": None,
            "mean_completion_tokens": None,
            "parse_exact_rate": 1.0,
        }
        summary_rows.append(tinyjev_row)

    # 4. Reference API estimates (Gemini 2.5 Flash & Pro — clearly labeled not queried)
    summary_rows.extend([
        {
            "system": "reference_gemini_2_5_flash_est",
            "tier": "System 2 Reference API Estimate (Not Queried)",
            "eval_scope": "reference_estimate",
            "status": "reference_api_estimate",
            "n_pairs": None,
            "pairwise_acc": None,
            "brier_score": None,
            "ece_10bin": None,
            "acc_on_150_subset": None,
            "batch1_ms_per_eval": 750.0,
            "batch1_ms_per_pair": 1500.0,
            "batch32_ms_per_eval": 750.0,
            "batch32_ms_per_pair": 1500.0,
            "elec_usd_per_10k_pairs_b1": None,
            "elec_usd_per_10k_pairs_b32": None,
            "cloud_t4_usd_per_10k_pairs_b1": 1.80,
            "cloud_t4_usd_per_10k_pairs_b32": 1.80,
            "paid_api_usd_per_10k_pairs": 1.80,
            "mean_prompt_tokens": 600.0,
            "mean_completion_tokens": 150.0,
            "parse_exact_rate": None,
        },
        {
            "system": "reference_gemini_2_5_pro_est",
            "tier": "System 2 Reference API Estimate (Not Queried)",
            "eval_scope": "reference_estimate",
            "status": "reference_api_estimate",
            "n_pairs": None,
            "pairwise_acc": None,
            "brier_score": None,
            "ece_10bin": None,
            "acc_on_150_subset": None,
            "batch1_ms_per_eval": 2000.0,
            "batch1_ms_per_pair": 4000.0,
            "batch32_ms_per_eval": 2000.0,
            "batch32_ms_per_pair": 4000.0,
            "elec_usd_per_10k_pairs_b1": None,
            "elec_usd_per_10k_pairs_b32": None,
            "cloud_t4_usd_per_10k_pairs_b1": 22.50,
            "cloud_t4_usd_per_10k_pairs_b32": 22.50,
            "paid_api_usd_per_10k_pairs": 22.50,
            "mean_prompt_tokens": 600.0,
            "mean_completion_tokens": 150.0,
            "parse_exact_rate": None,
        },
    ])

    ens = s1_data["calibrated_ensemble"]
    comparisons: dict[str, Any] = {
        "compression_ratios": comp_ratios,
    }

    # Strict apples-to-apples assertions for local TinyJev vs System 1
    if tinyjev_row is not None:
        ratio_cost_b1 = tinyjev_row["elec_usd_per_10k_pairs_b1"] / ens["elec_usd_per_10k_pairs_b1"]
        ratio_spd_b1 = tinyjev_row["batch1_ms_per_pair"] / ens["batch1_ms_per_pair"]
        ratio_cost_b32 = tinyjev_row["elec_usd_per_10k_pairs_b32"] / ens["elec_usd_per_10k_pairs_b32"]
        ratio_spd_b32 = tinyjev_row["batch32_ms_per_pair"] / ens["batch32_ms_per_pair"]
        assert abs(ratio_cost_b1 - ratio_spd_b1) < 0.1, f"B1 mismatch: {ratio_cost_b1} vs {ratio_spd_b1}"
        assert abs(ratio_cost_b32 - ratio_spd_b32) < 0.1, f"B32 mismatch: {ratio_cost_b32} vs {ratio_spd_b32}"

        comparisons["ensemble_vs_tinyjev_4b_n150"] = {
            "s1_acc_150": ens["acc_150"],
            "s2_acc_150": tinyjev_row["pairwise_acc"],
            "speedup_factor_batch1": round(ratio_spd_b1, 2),
            "cost_reduction_elec_batch1": round(ratio_cost_b1, 2),
            "speedup_factor_batch32": round(ratio_spd_b32, 2),
            "cost_reduction_elec_batch32": round(ratio_cost_b32, 2),
        }

    # Frontier comparisons against OpenRouter System-2 models on exact matched pair IDs!
    ens_probs_300 = np.array(ens["probs_300"], dtype=np.float64)
    lbls_300 = f300["label_composite"].to_numpy(dtype=np.float64)
    id_to_idx = {pid: idx for idx, pid in enumerate(f300["frontier_pair_id"].tolist())}

    for model_id, recs in or_records_by_model.items():
        or_row = or_summaries[model_id]
        idxs = [id_to_idx[r["frontier_pair_id"]] for r in recs]
        s1_matched_acc = float(np.mean((ens_probs_300[idxs] >= 0.5) == (lbls_300[idxs] > 0.5)))
        s2_acc = float(or_row["pairwise_acc"])
        s2_ms = float(or_row["batch1_ms_per_pair"])
        s2_paid = float(or_row["paid_api_usd_per_10k_pairs"])

        comparisons[f"ensemble_vs_{or_row['system']}"] = {
            "n_matched_pairs": len(recs),
            "s1_acc_matched": round(s1_matched_acc, 6),
            "s2_acc_matched": round(s2_acc, 6),
            "acc_diff_s1_minus_s2": round(s1_matched_acc - s2_acc, 6),
            "quality_retained_raw_ratio": round(s1_matched_acc / max(1e-6, s2_acc), 4),
            "excess_over_random_retained": round((s1_matched_acc - 0.5) / (s2_acc - 0.5), 4) if s2_acc > 0.5 else None,
            "speedup_factor_batch1": round(s2_ms / ens["batch1_ms_per_pair"], 2),
            "speedup_factor_batch32": round(s2_ms / ens["batch32_ms_per_pair"], 2),
            "cost_reduction_vs_paid_api_b1_elec": round(s2_paid / ens["elec_usd_per_10k_pairs_b1"], 1),
            "cost_reduction_vs_paid_api_b32_elec": round(s2_paid / ens["elec_usd_per_10k_pairs_b32"], 1),
            "cost_reduction_vs_paid_api_b1_cloud_t4": round(s2_paid / ens["cloud_t4_usd_per_10k_pairs_b1"], 2),
            "cost_reduction_vs_paid_api_b32_cloud_t4": round(s2_paid / ens["cloud_t4_usd_per_10k_pairs_b32"], 2),
        }

    pd.DataFrame(summary_rows).to_csv(args.out_dir / "frontier_system1_vs_system2.csv", index=False)
    save_json(
        args.out_dir / "frontier_system1_vs_system2.json",
        {
            "summary_rows": summary_rows,
            "comparisons": comparisons,
            "s1_probs_300": {k: s1_data[k]["probs_300"] for k in ["model_a_bge_mlp", "model_b_transformer", "calibrated_ensemble"]},
            "openrouter_pair_predictions": or_records_by_model,
            "s2_pair_predictions": tinyjev_records,
        },
    )
    print("[Stage finalize] COMPLETE!")
    print(pd.DataFrame(summary_rows)[["system", "n_pairs", "pairwise_acc", "brier_score", "ece_10bin", "batch1_ms_per_pair", "elec_usd_per_10k_pairs_b1", "paid_api_usd_per_10k_pairs"]].to_string(index=False))
    print("Comparisons:", json.dumps(comparisons, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["build_and_s1", "smoke", "openrouter", "finalize"], required=True)
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/Users/joelc/.gemini/antigravity/scratch/virality-s1/experiments"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--max_pairs", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sleep_sec", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == "build_and_s1":
        run_build_and_s1(args)
    elif args.stage == "smoke":
        run_smoke(args)
    elif args.stage == "openrouter":
        run_openrouter(args)
    else:
        run_finalize(args)


if __name__ == "__main__":
    main()
