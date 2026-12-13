#!/usr/bin/env python3
"""Part B + Part C: Batch=32 Sequence Padding Diagnostic & Free Open-Weight Frontier Decision/Reward Models.

1. Measures exact tokenized sequence lengths on `frontier_300_pairs.parquet` for Model B (`distilroberta-base`)
   under batch=1 vs dynamic batch=32 padding to document why batch=32 is slower per pair than batch=1 on the
   4 GB Pascal GTX 1050 Ti.
2. Evaluates 3 ungated open-weight frontier reward/decision models (Skywork-Reward-V2 family) on the exact same
   300 unseen pairs (`F000`-`F299`, 262 creators), recording accuracy (overall, same_topic, cross_topic),
   Bradley-Terry Brier/ECE, timed batch=1 latency (ms/eval, ms/pair), electricity & cloud T4 costs, and
   updating `frontier_system1_vs_system2.{csv,json}` cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import load_json, save_json
from eval_confounder_and_calibration import compute_brier_and_ece, fit_temperature_scaler, sigmoid
from eval_frontier_s1_vs_s2 import compute_costs

RM_USER_PROMPT = (
    "Write a short-form viral social media video script that maximizes viewer retention, "
    "comments, shares, and engagement."
)

# Model roster: ordered so 4B tries 4-bit NF4 first with automatic fallback to 1.7B if Pascal sm_61 / 4 GB VRAM rejects 4B
CANDIDATE_GROUPS = [
    [
        {
            "repo_id": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
            "sys_key": "decision_skywork_reward_v2_qwen3_0_6b",
            "display": "Open-Weight Decision/Reward Model: Skywork-Reward-V2-Qwen3-0.6B",
            "modes": ["fp16_cuda", "fp32_cuda"],
        }
    ],
    [
        {
            "repo_id": "Skywork/Skywork-Reward-V2-Llama-3.2-1B",
            "sys_key": "decision_skywork_reward_v2_llama32_1b",
            "display": "Open-Weight Decision/Reward Model: Skywork-Reward-V2-Llama-3.2-1B",
            "modes": ["fp16_cuda", "nf4_cuda"],
        }
    ],
    [
        {
            "repo_id": "Skywork/Skywork-Reward-V2-Qwen3-4B",
            "sys_key": "decision_skywork_reward_v2_qwen3_4b",
            "display": "Open-Weight Decision/Reward Model: Skywork-Reward-V2-Qwen3-4B",
            "modes": ["nf4_cuda"],
        },
        {
            "repo_id": "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
            "sys_key": "decision_skywork_reward_v2_qwen3_1_7b",
            "display": "Open-Weight Decision/Reward Model: Skywork-Reward-V2-Qwen3-1.7B",
            "modes": ["fp16_cuda", "nf4_cuda"],
        },
    ],
]


def measure_batch_padding(f300: pd.DataFrame, dell_root: Path) -> dict[str, Any]:
    """Measure exact padded sequence lengths at batch=1 vs batch=32 for distilroberta-base."""
    tok_dir = dell_root / "models" / "model_b_transformer" / "tokenizer"
    tok_src = str(tok_dir) if (tok_dir / "tokenizer_config.json").exists() else "distilroberta-base"
    tok = AutoTokenizer.from_pretrained(tok_src, cache_dir=str(dell_root / ".hf_cache"))

    scripts = f300["transcript_a"].astype(str).tolist() + f300["transcript_b"].astype(str).tolist()
    enc_raw = tok(scripts, truncation=True, max_length=320, padding=False)
    raw_lens = np.array([len(x) for x in enc_raw["input_ids"]], dtype=np.float64)

    batch_padded_lens = []
    for s in range(0, len(scripts), 32):
        sub = scripts[s : s + 32]
        enc_b = tok(sub, truncation=True, max_length=320, padding=True)
        pad_len = len(enc_b["input_ids"][0])
        batch_padded_lens.extend([pad_len] * len(sub))
    b32_lens = np.array(batch_padded_lens, dtype=np.float64)

    # Also match the exact 128-text sample from benchmark_s1_latency (transcript_a[:64] * 2)
    probe_128 = (f300["transcript_a"].astype(str).iloc[:64].tolist() * 2)[:128]
    p_raw = np.array([len(tok(t, truncation=True, max_length=320)["input_ids"]) for t in probe_128], dtype=np.float64)
    p_b32 = []
    for s in range(0, len(probe_128), 32):
        sub = probe_128[s : s + 32]
        p_b32.extend([len(tok(sub, truncation=True, max_length=320, padding=True)["input_ids"][0])] * len(sub))
    p_b32_arr = np.array(p_b32, dtype=np.float64)

    attn_ratio_all = float(np.mean(b32_lens**2) / max(1.0, np.mean(raw_lens**2)))
    attn_ratio_probe = float(np.mean(p_b32_arr**2) / max(1.0, np.mean(p_raw**2)))

    return {
        "tokenizer": "distilroberta-base",
        "max_length": 320,
        "all_600_scripts": {
            "mean_tokens_b1": round(float(np.mean(raw_lens)), 2),
            "median_tokens_b1": round(float(np.median(raw_lens)), 2),
            "p95_tokens_b1": round(float(np.percentile(raw_lens, 95)), 2),
            "mean_padded_tokens_b32": round(float(np.mean(b32_lens)), 2),
            "padding_token_overhead_factor": round(float(np.mean(b32_lens) / np.mean(raw_lens)), 2),
            "attention_quadratic_flop_factor": round(attn_ratio_all, 2),
        },
        "latency_probe_128": {
            "mean_tokens_b1": round(float(np.mean(p_raw)), 2),
            "mean_padded_tokens_b32": round(float(np.mean(p_b32_arr)), 2),
            "padding_token_overhead_factor": round(float(np.mean(p_b32_arr) / np.mean(p_raw)), 2),
            "attention_quadratic_flop_factor": round(attn_ratio_probe, 2),
        },
        "note": (
            f"Dynamic batch=32 padding stretches sequences from {float(np.mean(p_raw)):.1f} tokens (B=1) to "
            f"{float(np.mean(p_b32_arr)):.1f} padded tokens (B=32, max 320), multiplying quadratic O(L^2) attention work "
            f"by {attn_ratio_probe:.2f}x while FP32 compute (no Tensor Cores) on the 4 GB Pascal GTX 1050 Ti already saturates."
        ),
    }


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _format_reward_text(tok: Any, script: str) -> str:
    conv = [
        {"role": "user", "content": RM_USER_PROMPT},
        {"role": "assistant", "content": script[:1600]},
    ]
    return str(tok.apply_chat_template(conv, tokenize=False))


def _load_reward_model(repo_id: str, mode: str, cache_dir: str) -> tuple[Any, Any, torch.device, str]:
    tok = AutoTokenizer.from_pretrained(repo_id, cache_dir=cache_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if mode == "fp16_cuda":
        model = AutoModelForSequenceClassification.from_pretrained(
            repo_id,
            torch_dtype=torch.float16,
            num_labels=1,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
        ).to("cuda")
        desc = "FP16 (CUDA GTX 1050 Ti)"
        dev = torch.device("cuda")
    elif mode == "fp32_cuda":
        model = AutoModelForSequenceClassification.from_pretrained(
            repo_id,
            torch_dtype=torch.float32,
            num_labels=1,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
        ).to("cuda")
        desc = "FP32 (CUDA GTX 1050 Ti)"
        dev = torch.device("cuda")
    elif mode == "nf4_cuda":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            repo_id,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            num_labels=1,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
        )
        desc = "4-bit NF4 / FP16 compute (CUDA GTX 1050 Ti)"
        dev = torch.device("cuda")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    return tok, model, dev, desc


def evaluate_one_reward_model(
    spec: dict[str, Any],
    f300: pd.DataFrame,
    cache_dir: Path,
    probe_count: int = 40,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    free_gb = shutil.disk_usage("/").free / (1024**3)
    if free_gb < 35.0:
        raise RuntimeError(f"Dell free disk dropped below 35 GB ({free_gb:.2f} GB) before {spec['repo_id']}")

    last_err: Exception | None = None
    tok = model = dev = mode_desc = used_mode = None
    for mode in spec["modes"]:
        try:
            print(f"[RM] Loading {spec['repo_id']} in mode={mode} (free disk={free_gb:.1f} GB)...")
            tok, model, dev, mode_desc = _load_reward_model(spec["repo_id"], mode, str(cache_dir))
            used_mode = mode
            # Run a tiny test forward pass right away to catch sm_61 kernel/OOM incompatibilities
            test_txt = _format_reward_text(tok, str(f300.iloc[0]["transcript_a"]))
            test_inp = tok(test_txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to(dev)
            with torch.no_grad():
                _ = float(model(**test_inp).logits[0, 0].item())
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            break
        except Exception as e:
            last_err = e
            print(f"[RM] Mode {mode} failed for {spec['repo_id']}: {type(e).__name__}: {e}")
            model = None
            _cleanup_cuda()
    if model is None or tok is None or dev is None or mode_desc is None:
        raise RuntimeError(f"All modes failed for {spec['repo_id']}: {last_err}")

    def _score_single(script: str) -> tuple[float, int]:
        txt = _format_reward_text(tok, script)
        inp = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to(dev)
        n_tok = int(inp["input_ids"].shape[1])
        with torch.no_grad():
            val = float(model(**inp).logits[0, 0].item())
        return val, n_tok

    # Warmup (3 evals) + timed batch=1 latency on 40 scripts (same count as benchmark_s1_latency)
    scripts_probe = f300["transcript_a"].astype(str).iloc[:probe_count].tolist()
    for s in scripts_probe[:3]:
        _score_single(s)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for s in scripts_probe:
        _score_single(s)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    b1_ms_per_eval = ((time.perf_counter() - t0) / len(scripts_probe)) * 1000.0
    b1_ms_per_pair = b1_ms_per_eval * 2.0

    # Score all 300 pairs
    r_a = np.zeros(len(f300), dtype=np.float64)
    r_b = np.zeros(len(f300), dtype=np.float64)
    tok_counts = []
    t_all = time.perf_counter()
    for i, row in f300.iterrows():
        va, na = _score_single(str(row["transcript_a"]))
        vb, nb = _score_single(str(row["transcript_b"]))
        r_a[i] = va
        r_b[i] = vb
        tok_counts.extend([na, nb])
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    total_sec = time.perf_counter() - t_all
    mean_eval_toks = float(np.mean(tok_counts))
    vram_peak_mib = (torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Metrics
    lbl = f300["label_composite"].to_numpy(dtype=np.float64)
    margins = r_a - r_b
    p_raw = sigmoid(margins)
    ties = int(np.sum(r_a == r_b))
    acc = float(np.mean((r_a > r_b) == (lbl > 0.5)))
    acc_150 = float(np.mean(((r_a[:150] > r_b[:150]) == (lbl[:150] > 0.5))))
    pt_arr = f300["pair_type"].to_numpy().astype(str)
    acc_same = float(np.mean((r_a[pt_arr == "same_topic"] > r_b[pt_arr == "same_topic"]) == (lbl[pt_arr == "same_topic"] > 0.5)))
    acc_cross = float(np.mean((r_a[pt_arr == "cross_topic"] > r_b[pt_arr == "cross_topic"]) == (lbl[pt_arr == "cross_topic"] > 0.5)))
    brier_raw, ece_raw, _ = compute_brier_and_ece(p_raw, lbl)

    # Also log oracle post-hoc logit scale (diagnostic only; not used for primary Brier/ECE)
    temp_oracle = fit_temperature_scaler(margins, lbl)
    brier_temp, ece_temp, _ = compute_brier_and_ece(sigmoid(temp_oracle * margins), lbl)

    elec_10k_eval, cloud_10k_eval = compute_costs(b1_ms_per_eval)
    elec_10k_pairs = round(elec_10k_eval * 2.0, 6)
    cloud_10k_pairs = round(cloud_10k_eval * 2.0, 6)

    summary_row = {
        "system": spec["sys_key"],
        "tier": f"Open-Weight Decision/Reward Model ({mode_desc})",
        "eval_scope": "frontier_300",
        "status": "MEASURED",
        "n_pairs": len(f300),
        "pairwise_acc": round(acc, 6),
        "brier_score": round(brier_raw, 6),
        "ece_10bin": round(ece_raw, 6),
        "acc_on_150_subset": round(acc_150, 6),
        "batch1_ms_per_eval": round(b1_ms_per_eval, 3),
        "batch1_ms_per_pair": round(b1_ms_per_pair, 3),
        "batch32_ms_per_eval": None,
        "batch32_ms_per_pair": None,
        "elec_usd_per_10k_pairs_b1": elec_10k_pairs,
        "elec_usd_per_10k_pairs_b32": None,
        "cloud_t4_usd_per_10k_pairs_b1": cloud_10k_pairs,
        "cloud_t4_usd_per_10k_pairs_b32": None,
        "paid_api_usd_per_10k_pairs": cloud_10k_pairs,
        "mean_prompt_tokens": round(mean_eval_toks * 2.0, 1),
        "mean_completion_tokens": 0.0,
        "parse_exact_rate": 1.0,
    }

    extra_diag = {
        "repo_id": spec["repo_id"],
        "mode": used_mode,
        "mode_desc": mode_desc,
        "acc_same_topic": round(acc_same, 6),
        "acc_cross_topic": round(acc_cross, 6),
        "ties": ties,
        "total_300_pairs_sec": round(total_sec, 2),
        "vram_peak_mib": round(vram_peak_mib, 1),
        "mean_tokens_per_eval": round(mean_eval_toks, 1),
        "brier_post_oracle_temp": round(brier_temp, 6),
        "ece_post_oracle_temp": round(ece_temp, 6),
        "temp_scale_oracle": round(temp_oracle, 6),
    }

    recs = []
    for i, row in f300.iterrows():
        recs.append({
            "frontier_pair_id": str(row["frontier_pair_id"]),
            "r_a": round(float(r_a[i]), 6),
            "r_b": round(float(r_b[i]), 6),
            "margin": round(float(margins[i]), 6),
            "p_a_gt_b": round(float(p_raw[i]), 6),
            "pred_winner": "A" if r_a[i] > r_b[i] else "B",
            "actual_label": int(lbl[i]),
        })

    print(
        f"[RM Done] {spec['repo_id']} ({mode_desc}): acc={acc:.4f} (same={acc_same:.4f}, cross={acc_cross:.4f}), "
        f"brier={brier_raw:.4f}, ece={ece_raw:.4f}, b1={b1_ms_per_pair:.1f}ms/pair, "
        f"elec=${elec_10k_pairs:.5f}/10k, vram={vram_peak_mib:.0f}MiB, wall={total_sec:.1f}s"
    )

    del model, tok
    _cleanup_cuda()
    return {"summary_row": summary_row, "diag": extra_diag}, recs, r_a, r_b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--clean_hf_cache", action="store_true", help="Clean Skywork HF weights after saving scores if free disk < 45 GB")
    args = parser.parse_args()

    cache_dir = args.dell_root / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)

    eval_dir = args.dell_root / "data" / "eval"
    f300 = pd.read_parquet(eval_dir / "frontier_300_pairs.parquet").reset_index(drop=True)
    frontier_json_path = args.out_dir / "frontier_system1_vs_system2.json"
    fdata = load_json(frontier_json_path)

    # 1. Part B: Measure exact sequence padding overhead at batch=32 vs batch=1
    pad_diag = measure_batch_padding(f300, args.dell_root)
    print("[Part B Padding]", json.dumps(pad_diag["latency_probe_128"]), pad_diag["note"])

    # 2. Part C: Evaluate 3 open-weight decision/reward models
    rm_summaries: list[dict[str, Any]] = []
    rm_diags: dict[str, Any] = {}
    rm_pair_preds: dict[str, list[dict[str, Any]]] = {}
    scores_df = f300[["frontier_pair_id", "pair_type", "label_composite"]].copy()

    for grp in CANDIDATE_GROUPS:
        done_grp = False
        for spec in grp:
            try:
                res_meta, recs, ra, rb = evaluate_one_reward_model(spec, f300, cache_dir)
                row = res_meta["summary_row"]
                sys_key = row["system"]
                rm_summaries.append(row)
                rm_diags[sys_key] = res_meta["diag"]
                rm_pair_preds[sys_key] = recs
                scores_df[f"{sys_key}_ra"] = ra
                scores_df[f"{sys_key}_rb"] = rb
                done_grp = True
                break
            except Exception as e:
                print(f"[RM Candidate Skip] {spec['repo_id']}: {e}")
        if not done_grp:
            raise RuntimeError(f"Failed entire candidate group: {[g['repo_id'] for g in grp]}")

    # Save raw per-pair reward scores parquet
    scores_path = eval_dir / "decision_models_frontier_300.parquet"
    scores_df.to_parquet(scores_path, index=False)

    # Save standalone decision_models_frontier_300.json
    save_json(
        args.out_dir / "decision_models_frontier_300.json",
        {
            "batch32_padding_diagnostic": pad_diag,
            "summary_rows": rm_summaries,
            "diagnostics": rm_diags,
            "decision_model_pair_predictions": rm_pair_preds,
        },
    )

    # 3. Merge cleanly into frontier_system1_vs_system2.{csv,json} (idempotent replacement of decision_* rows)
    existing_rows = [r for r in fdata.get("summary_rows", []) if not str(r.get("system", "")).startswith("decision_")]
    # Insert open-weight decision/reward models right after System-2 Frontier rows (before TinyJev or before reference estimates)
    ref_rows = [r for r in existing_rows if str(r.get("status", "")) == "reference_api_estimate"]
    non_ref_rows = [r for r in existing_rows if str(r.get("status", "")) != "reference_api_estimate"]
    merged_rows = non_ref_rows + rm_summaries + ref_rows

    ens = next(r for r in non_ref_rows if r["system"] == "system1_calibrated_ensemble")
    comparisons = fdata.get("comparisons", {})
    # Remove stale decision_* comparisons if re-run
    comparisons = {k: v for k, v in comparisons.items() if not k.startswith("ensemble_vs_decision_")}

    lbls_300 = f300["label_composite"].to_numpy(dtype=np.float64)
    ens_probs_300 = np.asarray(fdata["s1_probs_300"]["calibrated_ensemble"], dtype=np.float64)
    s1_acc = float(np.mean((ens_probs_300 >= 0.5) == (lbls_300 > 0.5)))

    for rm_row in rm_summaries:
        rm_key = rm_row["system"]
        rm_acc = float(rm_row["pairwise_acc"])
        rm_ms = float(rm_row["batch1_ms_per_pair"])
        rm_elec = float(rm_row["elec_usd_per_10k_pairs_b1"])
        rm_cloud = float(rm_row["cloud_t4_usd_per_10k_pairs_b1"])
        ratio_spd_b1 = rm_ms / float(ens["batch1_ms_per_pair"])
        ratio_elec_b1 = rm_elec / float(ens["elec_usd_per_10k_pairs_b1"])
        assert abs(ratio_spd_b1 - ratio_elec_b1) < 0.15, f"B1 ratio mismatch: {ratio_spd_b1} vs {ratio_elec_b1}"
        comparisons[f"ensemble_vs_{rm_key}"] = {
            "n_matched_pairs": len(f300),
            "s1_acc_matched": round(s1_acc, 6),
            "rm_acc_matched": round(rm_acc, 6),
            "acc_diff_s1_minus_rm": round(s1_acc - rm_acc, 6),
            "speedup_factor_batch1": round(ratio_spd_b1, 2),
            "cost_reduction_elec_batch1": round(ratio_elec_b1, 2),
            "cost_reduction_cloud_t4_batch1": round(rm_cloud / float(ens["cloud_t4_usd_per_10k_pairs_b1"]), 2),
        }

    fdata["summary_rows"] = merged_rows
    fdata["comparisons"] = comparisons
    fdata["batch32_latency_note"] = pad_diag["note"]
    fdata["batch32_padding_diagnostic"] = pad_diag
    fdata["decision_model_diagnostics"] = rm_diags
    fdata["decision_model_pair_predictions"] = rm_pair_preds

    pd.DataFrame(merged_rows).to_csv(args.out_dir / "frontier_system1_vs_system2.csv", index=False)
    save_json(frontier_json_path, fdata)
    print(f"[Merged Frontier] Updated frontier_system1_vs_system2.csv ({len(merged_rows)} rows) & JSON.")

    free_after_gb = shutil.disk_usage("/").free / (1024**3)
    if args.clean_hf_cache or free_after_gb < 45.0:
        for base_dir in (cache_dir, cache_dir / "hub"):
            for d in base_dir.glob("models--Skywork*"):
                print(f"[Cleanup] Removing {d} (free_disk={free_after_gb:.1f} GB)")
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
