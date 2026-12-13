#!/usr/bin/env python3
"""Evaluate Perplexity Decider V1.3 (27B & Flash 4B) on Frontier 300 Pairs via OpenRouter Decisions API.

Endpoint: POST https://openrouter.ai/api/alpha/decisions
Auth key is read strictly from stdin (--key-from-stdin) or $OPENROUTER_API_KEY env var
and is never logged, written to disk, or committed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import load_json, save_json
from eval_confounder_and_calibration import compute_brier_and_ece

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

PPLX_MODELS = [
    {
        "model_id": "perplexity/pplx-decider-v1.3:free",
        "sys_key": "decision_pplx_decider_v1_3_27b",
        "tier": "Frontier Decision Model: Perplexity Decider V1.3 27B (OpenRouter :free)",
    },
    {
        "model_id": "perplexity/pplx-decider-flash-v1.3:free",
        "sys_key": "decision_pplx_decider_flash_v1_3_4b",
        "tier": "Frontier Decision Model: Perplexity Decider Flash V1.3 4B (OpenRouter :free)",
    },
]


def query_pplx_decider(
    api_key: str,
    model_id: str,
    txt_a: str,
    txt_b: str,
    timeout: float = 30.0,
) -> tuple[float, float, int, int, float]:
    """Query OpenRouter Decisions API with up to 6 exponential-backoff retries."""
    payload = {
        "model": model_id,
        "state": {
            "script_a": txt_a[:1600],
            "script_b": txt_b[:1600],
        },
        "questions": {
            "better_viral_script": {
                "type": "choice",
                "instructions": (
                    "Which spoken short-form video script will achieve a higher organic engagement rate "
                    "(comments, shares, saves, likes per view) independent of creator follower count? "
                    "Focus on hook strength, curiosity gap, emotional/value density, pacing, and payoff."
                ),
                "criteria": {
                    "A": "script_a will achieve a higher organic engagement rate per view",
                    "B": "script_b will achieve a higher organic engagement rate per view",
                },
            }
        },
    }
    body = json.dumps(payload).encode("utf-8")
    backoffs = [2, 4, 8, 16, 32, 60]
    last_err: Exception | None = None

    for attempt in range(len(backoffs) + 1):
        req = urllib.request.Request(
            DECISIONS_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/virality-s1",
                "X-Title": "virality-s1-frontier-eval",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(resp.read().decode("utf-8"))
            ans = data["answers"]["better_viral_script"]
            probs = ans["probabilities"]
            p_a = float(probs["A"])
            p_b = float(probs["B"])
            usage = data.get("usage", {})
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            return p_a, p_b, in_tok, out_tok, round(ms, 2)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < len(backoffs):
                wait_s = backoffs[attempt]
                print(f"[Retry] {model_id} HTTP {e.code}, sleeping {wait_s}s ({err_body[:100]})")
                time.sleep(wait_s)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < len(backoffs):
                wait_s = backoffs[attempt]
                print(f"[Retry] {model_id} {type(e).__name__}: {e}, sleeping {wait_s}s")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Exhausted retries for {model_id}: {last_err}")


def eval_single_model(
    spec: dict[str, Any],
    api_key: str,
    f300: pd.DataFrame,
    cache_dir: Path,
    swaps: list[bool],
    workers: int,
    sleep_sec: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    model_id = spec["model_id"]
    sys_key = spec["sys_key"]
    ckpt_path = cache_dir / f"pplx_{sys_key}.jsonl"

    done_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        with ckpt_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("ok"):
                    done_by_id[str(rec["frontier_pair_id"])] = rec

    pending = [idx for idx, pid in enumerate(f300["frontier_pair_id"].astype(str).tolist()) if pid not in done_by_id]
    print(f"[PPLX] {model_id}: cached={len(done_by_id)}/{len(f300)}, pending={len(pending)}")

    write_lock = threading.Lock()
    failures: list[str] = []

    def _run_one(idx: int) -> None:
        row = f300.iloc[idx]
        pid = str(row["frontier_pair_id"])
        swapped = bool(swaps[idx])
        txt_a = str(row["transcript_b"] if swapped else row["transcript_a"])
        txt_b = str(row["transcript_a"] if swapped else row["transcript_b"])
        try:
            p_a_pres, p_b_pres, in_tok, out_tok, lat_ms = query_pplx_decider(api_key, model_id, txt_a, txt_b)
            # Wait briefly to stay polite with OpenRouter free tier RPM
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            p_orig = p_b_pres if swapped else p_a_pres
            rec = {
                "frontier_pair_id": pid,
                "model_id": model_id,
                "swapped": swapped,
                "p_a_presented": round(p_a_pres, 6),
                "p_b_presented": round(p_b_pres, 6),
                "p_a_gt_b": round(p_orig, 6),
                "pred_winner_presented": "A" if p_a_pres >= 0.5 else "B",
                "pred_winner": "A" if p_orig >= 0.5 else "B",
                "actual_label": int(row["label_composite"]),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": lat_ms,
                "ok": True,
            }
            with write_lock:
                done_by_id[pid] = rec
                with ckpt_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
        except Exception as e:
            with write_lock:
                failures.append(f"{pid}: {e}")

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_one, pending))

    if failures:
        print(f"[Warning] {model_id} had {len(failures)} failures (first 3: {failures[:3]})")

    ordered = [done_by_id[str(pid)] for pid in f300["frontier_pair_id"].astype(str).tolist() if str(pid) in done_by_id]
    if len(ordered) != len(f300):
        raise RuntimeError(f"Incomplete evaluation for {model_id}: {len(ordered)}/{len(f300)} finished.")

    probs = np.array([r["p_a_gt_b"] for r in ordered], dtype=np.float64)
    lbls = f300["label_composite"].to_numpy(dtype=np.float64)
    pt_arr = f300["pair_type"].to_numpy().astype(str)
    corr = (probs >= 0.5) == (lbls > 0.5)
    acc = float(np.mean(corr))
    acc_150 = float(np.mean(corr[:150]))
    acc_same = float(np.mean(corr[pt_arr == "same_topic"]))
    acc_cross = float(np.mean(corr[pt_arr == "cross_topic"]))
    brier, ece, _ = compute_brier_and_ece(probs, lbls)
    mean_ms = float(np.mean([r["latency_ms"] for r in ordered]))
    mean_in = float(np.mean([r["input_tokens"] for r in ordered]))
    mean_out = float(np.mean([r["output_tokens"] for r in ordered]))
    pres_a_rate = float(np.mean([1.0 if r["pred_winner_presented"] == "A" else 0.0 for r in ordered]))
    orig_a_rate = float(np.mean([1.0 if r["pred_winner"] == "A" else 0.0 for r in ordered]))

    row_summary = {
        "system": sys_key,
        "tier": spec["tier"],
        "eval_scope": "frontier_300",
        "status": "MEASURED",
        "n_pairs": len(ordered),
        "pairwise_acc": round(acc, 6),
        "brier_score": round(brier, 6),
        "ece_10bin": round(ece, 6),
        "acc_on_150_subset": round(acc_150, 6),
        "batch1_ms_per_eval": round(mean_ms / 2.0, 2),
        "batch1_ms_per_pair": round(mean_ms, 2),
        "batch32_ms_per_eval": round(mean_ms / 2.0, 2),
        "batch32_ms_per_pair": round(mean_ms, 2),
        "elec_usd_per_10k_pairs_b1": None,
        "elec_usd_per_10k_pairs_b32": None,
        "cloud_t4_usd_per_10k_pairs_b1": 0.0,
        "cloud_t4_usd_per_10k_pairs_b32": 0.0,
        "paid_api_usd_per_10k_pairs": 0.0,
        "mean_prompt_tokens": round(mean_in, 1),
        "mean_completion_tokens": round(mean_out, 1),
        "parse_exact_rate": 1.0,
    }
    diag = {
        "model_id": model_id,
        "acc_same_topic": round(acc_same, 6),
        "acc_cross_topic": round(acc_cross, 6),
        "presented_a_pick_rate": round(pres_a_rate, 4),
        "original_a_pick_rate": round(orig_a_rate, 4),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(float(np.percentile([r["latency_ms"] for r in ordered], 95)), 2),
        "mean_input_tokens": round(mean_in, 1),
        "mean_output_tokens": round(mean_out, 1),
        "note": "OpenRouter :free tier (pricing=0, no paid SKU published on OpenRouter /endpoints).",
    }
    print(
        f"[PPLX Done] {model_id}: acc={acc:.4f} (same={acc_same:.4f}, cross={acc_cross:.4f}), "
        f"brier={brier:.4f}, ece={ece:.4f}, lat={mean_ms:.1f}ms/pair, presA={pres_a_rate:.3f}"
    )
    return row_summary, ordered, diag


def run_distillation_signal_diagnostic(
    f300: pd.DataFrame,
    s1_probs: np.ndarray,
    teacher_probs: np.ndarray,
    flash_probs: np.ndarray,
) -> dict[str, Any]:
    """Measure creator-grouped 5-fold CV signal lift & margin correlation between System 1 and Decider 27B."""
    lbl = f300["label_composite"].to_numpy(dtype=np.int64)
    groups = f300["creator_a"].astype(str).to_numpy()
    eps = 1e-4
    s1_l = logit(np.clip(s1_probs, eps, 1.0 - eps))
    t_l = logit(np.clip(teacher_probs, eps, 1.0 - eps))
    f_l = logit(np.clip(flash_probs, eps, 1.0 - eps))

    gkf = GroupKFold(n_splits=5)
    oof_s1_plus_27b = np.zeros(len(f300), dtype=np.float64)
    oof_s1_plus_both = np.zeros(len(f300), dtype=np.float64)

    X2 = np.column_stack([s1_l, t_l])
    X3 = np.column_stack([s1_l, t_l, f_l])
    coefs = []
    for tr, va in gkf.split(X2, lbl, groups=groups):
        m2 = LogisticRegression(C=1.0).fit(X2[tr], lbl[tr])
        oof_s1_plus_27b[va] = m2.predict_proba(X2[va])[:, 1]
        coefs.append(m2.coef_[0].tolist())
        m3 = LogisticRegression(C=1.0).fit(X3[tr], lbl[tr])
        oof_s1_plus_both[va] = m3.predict_proba(X3[va])[:, 1]

    s1_acc = float(np.mean((s1_probs >= 0.5) == (lbl > 0.5)))
    t_acc = float(np.mean((teacher_probs >= 0.5) == (lbl > 0.5)))
    blend2_acc = float(np.mean((oof_s1_plus_27b >= 0.5) == (lbl > 0.5)))
    blend3_acc = float(np.mean((oof_s1_plus_both >= 0.5) == (lbl > 0.5)))
    brier_s1, ece_s1, _ = compute_brier_and_ece(s1_probs, lbl.astype(np.float64))
    brier_b2, ece_b2, _ = compute_brier_and_ece(oof_s1_plus_27b, lbl.astype(np.float64))
    agree_s1_t = float(np.mean((s1_probs >= 0.5) == (teacher_probs >= 0.5)))
    agree_t_flash = float(np.mean((teacher_probs >= 0.5) == (flash_probs >= 0.5)))
    rho_s1_t = float(spearmanr(s1_l, t_l).statistic)

    return {
        "n_pairs": len(f300),
        "cv_scheme": "5-fold GroupKFold by creator_a",
        "s1_ensemble_acc": round(s1_acc, 6),
        "s1_ensemble_brier": round(brier_s1, 6),
        "s1_ensemble_ece": round(ece_s1, 6),
        "pplx_27b_acc": round(t_acc, 6),
        "oof_s1_plus_27b_acc": round(blend2_acc, 6),
        "oof_s1_plus_27b_delta_pp": round((blend2_acc - s1_acc) * 100.0, 2),
        "oof_s1_plus_27b_brier": round(brier_b2, 6),
        "oof_s1_plus_27b_ece": round(ece_b2, 6),
        "oof_s1_plus_27b_plus_flash_acc": round(blend3_acc, 6),
        "agreement_s1_vs_27b": round(agree_s1_t, 4),
        "agreement_27b_vs_flash": round(agree_t_flash, 4),
        "spearman_margin_s1_vs_27b": round(rho_s1_t, 4),
        "mean_logreg_coefs_s1_and_27b": [round(float(x), 4) for x in np.mean(coefs, axis=0)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dell_root", type=Path, default=Path("/home/cedricjoel2/virality-s1"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/experiments_out"))
    parser.add_argument("--key-from-stdin", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sleep_sec", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.key_from_stdin:
        api_key = sys.stdin.readline().strip()
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing OpenRouter API key via stdin or OPENROUTER_API_KEY")

    eval_dir = args.dell_root / "data" / "eval"
    cache_dir = args.dell_root / "models" / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    f300 = pd.read_parquet(eval_dir / "frontier_300_pairs.parquet").reset_index(drop=True)
    frontier_json_path = args.out_dir / "frontier_system1_vs_system2.json"
    fdata = load_json(frontier_json_path)

    rng = np.random.default_rng(args.seed)
    swaps = [bool(rng.random() < 0.5) for _ in range(len(f300))]

    summaries: list[dict[str, Any]] = []
    diags: dict[str, Any] = {}
    pair_preds: dict[str, list[dict[str, Any]]] = {}

    for spec in PPLX_MODELS:
        summary_row, recs, diag = eval_single_model(spec, api_key, f300, cache_dir, swaps, args.workers, args.sleep_sec)
        summaries.append(summary_row)
        diags[spec["sys_key"]] = diag
        pair_preds[spec["sys_key"]] = recs

    # Distillation diagnostic vs System 1 calibrated ensemble
    ens_probs = np.asarray(fdata["s1_probs_300"]["calibrated_ensemble"], dtype=np.float64)
    p_27b = np.asarray([r["p_a_gt_b"] for r in pair_preds["decision_pplx_decider_v1_3_27b"]], dtype=np.float64)
    p_4b = np.asarray([r["p_a_gt_b"] for r in pair_preds["decision_pplx_decider_flash_v1_3_4b"]], dtype=np.float64)
    distill_diag = run_distillation_signal_diagnostic(f300, ens_probs, p_27b, p_4b)
    print("[Distillation Signal]", json.dumps(distill_diag, indent=2))

    # Save standalone report JSON
    save_json(
        args.out_dir / "pplx_decider_frontier_300.json",
        {
            "summary_rows": summaries,
            "diagnostics": diags,
            "distillation_signal_diagnostic": distill_diag,
            "decision_model_pair_predictions": pair_preds,
        },
    )

    # Merge idempotently into frontier_system1_vs_system2.{csv,json}
    existing_rows = [r for r in fdata.get("summary_rows", []) if not str(r.get("system", "")).startswith("decision_pplx_")]
    # Place after system2_frontier_* / tinyjev / decision_skywork_* and right before reference_* estimates
    ref_rows = [r for r in existing_rows if str(r.get("status", "")) == "reference_api_estimate"]
    non_ref_rows = [r for r in existing_rows if str(r.get("status", "")) != "reference_api_estimate"]
    # Keep decision_pplx right after system2_frontier_nemotron_* (before tinyjev or right alongside skywork)
    before_rm = [r for r in non_ref_rows if not str(r.get("system", "")).startswith("decision_") and r.get("system") != "system2_local_tinyjev_4b_q4"]
    sky_rows = [r for r in non_ref_rows if str(r.get("system", "")).startswith("decision_skywork_")]
    tj_rows = [r for r in non_ref_rows if r.get("system") == "system2_local_tinyjev_4b_q4"]
    merged_rows = before_rm + summaries + sky_rows + tj_rows + ref_rows

    ens = next(r for r in before_rm if r["system"] == "system1_calibrated_ensemble")
    lbls_300 = f300["label_composite"].to_numpy(dtype=np.float64)
    s1_acc = float(np.mean((ens_probs >= 0.5) == (lbls_300 > 0.5)))

    comparisons = {k: v for k, v in fdata.get("comparisons", {}).items() if not k.startswith("ensemble_vs_decision_pplx_")}
    for rm_row in summaries:
        rm_key = rm_row["system"]
        rm_acc = float(rm_row["pairwise_acc"])
        rm_ms = float(rm_row["batch1_ms_per_pair"])
        comparisons[f"ensemble_vs_{rm_key}"] = {
            "n_matched_pairs": len(f300),
            "s1_acc_matched": round(s1_acc, 6),
            "rm_acc_matched": round(rm_acc, 6),
            "acc_diff_s1_minus_rm": round(s1_acc - rm_acc, 6),
            "speedup_factor_batch1": round(rm_ms / float(ens["batch1_ms_per_pair"]), 2),
            "speedup_factor_batch32": round(rm_ms / float(ens["batch32_ms_per_pair"]), 2),
            "note": "OpenRouter :free tier ($0 per query; no paid SKU pricing published).",
        }
    comparisons["pplx_distillation_signal_cv"] = distill_diag

    dm_preds = fdata.get("decision_model_pair_predictions", {})
    for k, v in pair_preds.items():
        dm_preds[k] = v

    dm_diags = fdata.get("decision_model_diagnostics", {})
    for k, v in diags.items():
        dm_diags[k] = v

    fdata["summary_rows"] = merged_rows
    fdata["comparisons"] = comparisons
    fdata["decision_model_diagnostics"] = dm_diags
    fdata["decision_model_pair_predictions"] = dm_preds
    fdata["pplx_distillation_signal_diagnostic"] = distill_diag

    pd.DataFrame(merged_rows).to_csv(args.out_dir / "frontier_system1_vs_system2.csv", index=False)
    save_json(frontier_json_path, fdata)
    print(f"[Merged Frontier] Updated frontier_system1_vs_system2.csv ({len(merged_rows)} rows) & JSON.")


if __name__ == "__main__":
    main()
