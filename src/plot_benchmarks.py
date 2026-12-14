#!/usr/bin/env python3
"""Generate publication-grade benchmark, latency, calibration, cost, and Phase-2 ablation plots for TinyVir.

Reads verified CSV outputs directly from `experiments/` (or `experiments_out/`):
  - frontier_system1_vs_system2.csv
  - cluster_bootstrap_ci.csv
  - tinyvir_sc_v1_1_0_comparison.csv
  - modality_ablations.csv
  - phase2_multimodal_summary.csv
  - phase2_failure_recovery.csv
Outputs 4 high-DPI PNG charts into `reports/figures/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#e2e8f0",
        "grid.color": "#334155",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "font.size": 10,
    })


# Exact verified parameter counts, modality scope, and domain framing in every label
META = [
    # (key_in_csv, display_label, color, group)
    ("tinyvir_mm_v1_0_0_ensemble", "TinyVir-MM-v1.0.0 (5.34B ens., in-domain)", "#059669", "tinyvir_mm"),
    ("system1_tinyvir_mm_fast", "TinyVir-MM-Fast (209.5M, in-domain)", "#10b981", "tinyvir_mm"),
    ("system2_gemma4_e2b_mm", "Gemma-4-E2B-MM (5.13B / 24.6M LoRA, in-dom.)", "#2dd4bf", "tinyvir_g4"),
    ("system1_calibrated_ensemble", "TinyVir-Sc-v1.0.0 (115.8M, in-domain)", "#34d399", "tinyvir"),
    ("tinyvir_sc_v1_1_0", "TinyVir-Sc-v1.1.0 (115.8M, zero-shot OOD)", "#6ee7b7", "tinyvir_ood"),
    ("decision_pplx_decider_flash_v1_3_4b", "pplx-decider-flash-v1.3:free (4B, zero-shot)", "#38bdf8", "pplx"),
    ("decision_pplx_decider_v1_3_27b", "pplx-decider-v1.3:free (27B, zero-shot)", "#0ea5e9", "pplx"),
    ("system2_frontier_nemotron_3_5_super", "nemotron-3.5-super-vl (text-only input)", "#a78bfa", "s2_llm"),
    ("system2_frontier_nemotron_550b", "nemotron-3-ultra (550B / A55B, zero-shot)", "#8b5cf6", "s2_llm"),
    ("system2_local_tinyjev_4b_q4", "TinyJev-4B-Q4 (4B, n=150, zero-shot)", "#f59e0b", "local_llm"),
    ("decision_skywork_reward_v2_qwen3_4b", "Skywork-Reward-V2-Qwen3 (4B NF4, raw)", "#fb7185", "rm"),
    ("decision_skywork_reward_v2_qwen3_0_6b", "Skywork-Reward-V2-Qwen3 (0.6B FP16, raw)", "#f43f5e", "rm"),
    ("decision_skywork_reward_v2_llama32_1b", "Skywork-Reward-V2-Llama3.2 (1.2B FP16, raw)", "#e11d48", "rm"),
]

CI_MAP = {
    "tinyvir_mm_v1_0_0_ensemble": ("phase2", "frontier_300", "12b_tinyvir_mm_v1_0_0_ensemble"),
    "system1_tinyvir_mm_fast": ("phase2", "frontier_300", "11_tinyvir_mm_fast"),
    "system2_gemma4_e2b_mm": ("phase2", "frontier_300", "12_gemma4_e2b_mm"),
    "system1_calibrated_ensemble": ("phase1", "frontier_300", "system1_calibrated_ensemble"),
    "decision_pplx_decider_flash_v1_3_4b": ("phase1", "frontier_300", "decision_pplx_decider_flash_v1_3_4b"),
    "decision_pplx_decider_v1_3_27b": ("phase1", "frontier_300", "decision_pplx_decider_v1_3_27b"),
    "system2_frontier_nemotron_3_5_super": ("phase1", "frontier_300", "openrouter_nemotron-3.5-super-vl"),
    "system2_frontier_nemotron_550b": ("phase1", "frontier_300", "openrouter_nemotron-3-ultra-550b-a55b"),
    "system2_local_tinyjev_4b_q4": ("phase1", "frontier_150", "system2_local_tinyjev_4b_q4"),
    "decision_skywork_reward_v2_qwen3_4b": ("phase1", "frontier_300", "decision_skywork_reward_v2_qwen3_4b"),
    "decision_skywork_reward_v2_qwen3_0_6b": ("phase1", "frontier_300", "decision_skywork_reward_v2_qwen3_0_6b"),
    "decision_skywork_reward_v2_llama32_1b": ("phase1", "frontier_300", "decision_skywork_reward_v2_llama32_1b"),
}


def _get_ci(ci_df: pd.DataFrame, bench: str, model: str, metric: str) -> tuple[float, float, float]:
    sub = ci_df[(ci_df["benchmark"] == bench) & (ci_df["model"] == model) & (ci_df["metric"] == metric)]
    r = sub.iloc[0]
    return float(r["point_estimate"]), float(r["ci_95_low"]), float(r["ci_95_high"])


def _default_paths() -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / "experiments" / "frontier_system1_vs_system2.csv").exists():
        return repo_root / "experiments", repo_root / "reports" / "figures"
    return Path("/home/cedricjoel2/tinyvir/experiments_out"), Path("/home/cedricjoel2/tinyvir/reports/figures")


def main() -> None:
    def_exp, def_out = _default_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=Path, default=def_exp)
    parser.add_argument("--out_dir", type=Path, default=def_out)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    fr = pd.read_csv(args.exp_dir / "frontier_system1_vs_system2.csv").set_index("system")
    ci = pd.read_csv(args.exp_dir / "cluster_bootstrap_ci.csv")
    p2_ci = pd.read_csv(args.exp_dir / "phase2_multimodal_summary.csv")
    v11 = pd.read_csv(args.exp_dir / "tinyvir_sc_v1_1_0_comparison.csv")
    abl = pd.read_csv(args.exp_dir / "modality_ablations.csv").set_index("ablation_id")
    rec = pd.read_csv(args.exp_dir / "phase2_failure_recovery.csv")

    records = []
    for key, label, color, grp in META:
        if key == "tinyvir_sc_v1_1_0":
            r_acc = v11[(v11["benchmark"] == "frontier_300_ood") & (v11["metric"] == "pairwise_acc")].iloc[0]
            r_br = v11[(v11["benchmark"] == "frontier_300_ood") & (v11["metric"] == "brier")].iloc[0]
            r_ec = v11[(v11["benchmark"] == "frontier_300_ood") & (v11["metric"] == "ece")].iloc[0]
            records.append({
                "key": key,
                "label": label,
                "color": color,
                "acc": float(r_acc["point_estimate"]),
                "lo": float(r_acc["ci_95_low"]),
                "hi": float(r_acc["ci_95_high"]),
                "brier": float(r_br["point_estimate"]),
                "ece": float(r_ec["point_estimate"]),
                "ms_pair": float(fr.loc["system1_calibrated_ensemble", "batch1_ms_per_pair"]),
                "elec_10k": float(fr.loc["system1_calibrated_ensemble", "elec_usd_per_10k_pairs_b1"]),
                "cloud_10k": float(fr.loc["system1_calibrated_ensemble", "cloud_t4_usd_per_10k_pairs_b1"]),
                "is_free_api": False,
            })
        else:
            src, bench, cm = CI_MAP[key]
            src_df = p2_ci if src == "phase2" else ci
            acc, lo, hi = _get_ci(src_df, bench, cm, "pairwise_acc")
            row = fr.loc[key]
            elec = float(row["elec_usd_per_10k_pairs_b1"]) if pd.notna(row["elec_usd_per_10k_pairs_b1"]) else np.nan
            cloud = float(row["paid_api_usd_per_10k_pairs"]) if pd.notna(row["paid_api_usd_per_10k_pairs"]) else np.nan
            records.append({
                "key": key,
                "label": label,
                "color": color,
                "acc": acc,
                "lo": lo,
                "hi": hi,
                "brier": float(row["brier_score"]),
                "ece": float(row["ece_10bin"]),
                "ms_pair": float(row["batch1_ms_per_pair"]),
                "elec_10k": elec,
                "cloud_10k": cloud,
                "is_free_api": key.startswith("decision_pplx_"),
            })

    rdf = pd.DataFrame(records)

    # =========================================================================
    # Plot 1: Pairwise Accuracy with 95% Creator-Cluster CIs + Parameter Counts
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12.4, 7.9), dpi=200)
    n_tot = len(rdf)
    # Give a 0.7-row vertical lane between top 3 multimodal bars and bottom 10 script-only bars
    y_pos = np.array([float(n_tot - 1 - i) + (0.7 if i < 3 else 0.0) for i in range(n_tot)])
    err_lo = (rdf["acc"] - rdf["lo"]) * 100.0
    err_hi = (rdf["hi"] - rdf["acc"]) * 100.0
    vals = rdf["acc"] * 100.0

    ax.barh(
        y_pos, vals, color=rdf["color"], height=0.64, edgecolor="#0f172a", linewidth=0.8, zorder=3
    )
    ax.errorbar(
        vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#f8fafc", elinewidth=1.4, capsize=4, zorder=4
    )
    ax.axvline(50.0, color="#fbbf24", linestyle="--", linewidth=1.3, zorder=2, label="Random Coin Flip (50%)")

    for yp, v, hi_v in zip(y_pos, vals, rdf["hi"] * 100.0):
        ax.text(
            hi_v + 1.1, yp, f"{v:.1f}%", va="center", ha="left", fontsize=9.2, fontweight="bold", color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1e293b", edgecolor="none", alpha=0.88), zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["label"], fontsize=9.1, fontweight="bold")
    ax.set_xlim(22, 99)
    ax.set_ylim(-0.7, float(y_pos[0]) + 0.7)
    # Clean horizontal divider lane separating Multimodal (top 3 bars) vs. Script-Only (bottom 10 bars)
    sep_y = float(y_pos[2] + y_pos[3]) / 2.0
    ax.axhspan(sep_y, float(y_pos[0]) + 0.7, facecolor="#10b981", alpha=0.06, zorder=0)
    ax.axhline(sep_y, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(98.0, sep_y + 0.11, "▲ Multimodal (Video + Audio + Script)", ha="right", va="bottom", fontsize=8.4, fontweight="bold", color="#6ee7b7", zorder=5)
    ax.text(98.0, sep_y - 0.12, "▼ Script-Only (Text Input Only)", ha="right", va="top", fontsize=8.4, fontweight="bold", color="#93c5fd", zorder=5)

    ax.set_xlabel("Pairwise Accuracy on Frontier 300 Pairs (%)  —  Error Bars = 95% Creator-Cluster CI", fontsize=10.5, labelpad=8)
    ax.set_title("Frontier 300 Benchmark: Multimodal Models (Top) vs. Script-Only Models (Bottom)", fontsize=12.8, fontweight="bold", pad=14)
    ax.grid(axis="x", zorder=1)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569", fontsize=9.5)
    ax.text(
        0.0, -0.13,
        "Multimodal models see keyframes, audio & script; all lower bars see script text only (even nemotron-3.5-super-vl received text only). External baselines are zero-shot.",
        transform=ax.transAxes, fontsize=7.9, color="#94a3b8",
    )
    plt.tight_layout()
    fig.savefig(args.out_dir / "01_accuracy_vs_models.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Plot 2: Accuracy vs Latency (Log Scale) & Calibration (ECE + Brier)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.5), dpi=200, gridspec_kw={"width_ratios": [1.18, 1.0]})

    for _, r in rdf.iterrows():
        ax1.scatter(r["ms_pair"], r["acc"] * 100.0, s=150, color=r["color"], edgecolor="#f8fafc", linewidth=1.0, zorder=4)
    ax1.axhline(50.0, color="#fbbf24", linestyle="--", linewidth=1.1, zorder=2, label="Random (50%)")
    ax1.set_xscale("log")
    ax1.set_xlim(32, 34000)
    ax1.set_ylim(32, 92)
    ax1.grid(True, which="both", alpha=0.45, zorder=1)
    ax1.set_xlabel("Neural / API Latency per A/B Pair (ms, log scale — lower is faster)", fontsize=9.8, labelpad=7)
    ax1.set_ylabel("Pairwise Accuracy (%)", fontsize=10)
    ax1.set_title("Speed vs. Accuracy Frontier (Top-Left = Best)", fontsize=12, fontweight="bold", pad=10)

    offsets = {
        "tinyvir_mm_v1_0_0_ensemble": (9, 3, "left"),
        "system1_tinyvir_mm_fast": (-9, 6, "right"),
        "system2_gemma4_e2b_mm": (9, -8, "left"),
        "system1_calibrated_ensemble": (8, 5, "left"),
        "tinyvir_sc_v1_1_0": (8, -12, "left"),
        "decision_pplx_decider_flash_v1_3_4b": (8, 6, "left"),
        "decision_pplx_decider_v1_3_27b": (8, -11, "left"),
        "system2_frontier_nemotron_3_5_super": (-8, 6, "right"),
        "system2_frontier_nemotron_550b": (-8, -12, "right"),
        "system2_local_tinyjev_4b_q4": (-8, -13, "right"),
        "decision_skywork_reward_v2_qwen3_4b": (-8, -12, "right"),
        "decision_skywork_reward_v2_qwen3_0_6b": (8, -2, "left"),
        "decision_skywork_reward_v2_llama32_1b": (8, -3, "left"),
    }
    short_names = {
        "tinyvir_mm_v1_0_0_ensemble": "TinyVir-MM-v1.0.0\n(5.34B ens., 1.32s neural*)",
        "system1_tinyvir_mm_fast": "TinyVir-MM-Fast\n(209.5M, 644ms neural*)",
        "system2_gemma4_e2b_mm": "Gemma-4-E2B-MM\n(5.13B, 675ms L4)",
        "system1_calibrated_ensemble": "TinyVir-Sc-v1.0.0\n(115.8M, 67ms)",
        "tinyvir_sc_v1_1_0": "TinyVir-Sc-v1.1.0 OOD\n(115.8M, 67ms)",
        "decision_pplx_decider_flash_v1_3_4b": "pplx-flash (4B, 405ms)",
        "decision_pplx_decider_v1_3_27b": "pplx-v1.3 (27B, 449ms)",
        "system2_frontier_nemotron_3_5_super": "nemotron-3.5 (text, 11.1s)",
        "system2_frontier_nemotron_550b": "nemotron-550B (15.4s)",
        "system2_local_tinyjev_4b_q4": "TinyJev (4B, 6.5s)",
        "decision_skywork_reward_v2_qwen3_4b": "Skywork (4B, 2.5s)",
        "decision_skywork_reward_v2_qwen3_0_6b": "Skywork (0.6B, 334ms)",
        "decision_skywork_reward_v2_llama32_1b": "Skywork (1.2B, 521ms)",
    }
    for _, r in rdf.iterrows():
        dx, dy, ha = offsets[r["key"]]
        ax1.annotate(
            short_names[r["key"]], (r["ms_pair"], r["acc"] * 100.0),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color="#f1f5f9", ha=ha,
        )
    ax1.text(
        0.0, -0.14,
        "*MM latencies time neural/LGBM forward passes (excludes .mp4 decode). MM-v1.0.0 sums GTX 1050 Ti + L4.",
        transform=ax1.transAxes, fontsize=7.6, color="#94a3b8",
    )

    yp2 = np.arange(len(rdf))[::-1]
    h = 0.36
    ax2.barh(yp2 + h / 2, rdf["ece"], height=h, color="#38bdf8", label="ECE (lower = better)", zorder=3)
    ax2.barh(yp2 - h / 2, rdf["brier"], height=h, color="#a78bfa", label="Brier Score (lower = better)", zorder=3)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([s.split(" (")[0] + " (" + s.split(" (")[1].split(",")[0].rstrip(")") + ")" for s in rdf["label"]], fontsize=8.1)
    ax2.set_xlim(0, 0.62)
    ax2.grid(axis="x", alpha=0.45, zorder=1)
    ax2.set_xlabel("Error (lower is better calibrated)", fontsize=10, labelpad=7)
    ax2.set_title("Calibration Quality (ECE & Brier)", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    ax2.text(
        0.0, -0.14,
        "TinyVir uses val-fit Platt scaling; Skywork shows raw unscaled logits (0.05–0.12 post-temp ECE).",
        transform=ax2.transAxes, fontsize=7.6, color="#94a3b8",
    )

    plt.tight_layout()
    fig.savefig(args.out_dir / "02_accuracy_vs_latency_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Plot 3: Cost & Electricity per 10,000 Pairs (Log Scale)
    # =========================================================================
    fig, (ax_el, ax_cl) = plt.subplots(1, 2, figsize=(14.8, 6.8), dpi=200)

    el_df = rdf.dropna(subset=["elec_10k"]).sort_values("elec_10k")
    ye = np.arange(len(el_df))
    ax_el.barh(ye, el_df["elec_10k"], color=el_df["color"], height=0.60, edgecolor="#0f172a", zorder=3)
    ax_el.set_xscale("log")
    ax_el.set_xlim(0.001, 1.4)
    for y_i, val in zip(ye, el_df["elec_10k"]):
        ax_el.text(val * 1.15, y_i, f"${val:.5f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#f8fafc")
    ax_el.set_yticks(ye)
    ax_el.set_yticklabels(el_df["label"], fontsize=8.4)
    ax_el.set_xlabel("Local Electricity USD per 10,000 Pairs (log scale, $0.15/kWh)", fontsize=9.5, labelpad=7)
    ax_el.set_title("Local Electricity Cost per 10K A/B Pairs", fontsize=12, fontweight="bold", pad=10)
    ax_el.grid(axis="x", which="both", alpha=0.45, zorder=1)

    cl_rows = []
    for _, r in rdf.iterrows():
        if r["is_free_api"]:
            continue
        k = r["key"]
        if k == "system2_gemma4_e2b_mm":
            tag = "L4"
        elif k == "tinyvir_mm_v1_0_0_ensemble":
            tag = "T4+L4"
        elif k.startswith(("tinyvir", "system1", "decision_skywork", "system2_local")):
            tag = "T4"
        else:
            tag = "API"
        cl_rows.append({"label": r["label"], "color": r["color"], "cost": r["cloud_10k"], "tag": tag})
    for g_key, g_lbl in [
        ("reference_gemini_2_5_flash_est", "Gemini 2.5 Flash (est. API)"),
        ("reference_gemini_2_5_pro_est", "Gemini 2.5 Pro (est. API)"),
    ]:
        if g_key in fr.index:
            cl_rows.append({"label": g_lbl, "color": "#64748b", "cost": float(fr.loc[g_key, "paid_api_usd_per_10k_pairs"]), "tag": "Est"})
    cl_df = pd.DataFrame(cl_rows).sort_values("cost")
    yc = np.arange(len(cl_df))
    ax_cl.barh(yc, cl_df["cost"], color=cl_df["color"], height=0.62, edgecolor="#0f172a", zorder=3)
    ax_cl.set_xscale("log")
    ax_cl.set_xlim(0.03, 140)
    for y_i, val, tg in zip(yc, cl_df["cost"], cl_df["tag"]):
        ax_cl.text(val * 1.15, y_i, f"${val:.2f} ({tg})", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#f8fafc")
    ax_cl.set_yticks(yc)
    ax_cl.set_yticklabels(cl_df["label"], fontsize=8.2)
    ax_cl.set_xlabel("Cloud GPU / Paid API USD per 10,000 Pairs (log scale)", fontsize=9.5, labelpad=7)
    ax_cl.set_title("Cloud / Paid API Cost per 10K A/B Pairs", fontsize=12, fontweight="bold", pad=10)
    ax_cl.grid(axis="x", which="both", alpha=0.45, zorder=1)
    ax_cl.text(
        0.0, -0.14,
        "Note: pplx-decider-v1.3:free (27B) & flash-v1.3:free (4B) are $0 on OpenRouter :free (no paid SKU); omitted from log axis.",
        transform=ax_cl.transAxes, fontsize=7.6, color="#94a3b8",
    )

    plt.tight_layout()
    fig.savefig(args.out_dir / "03_cost_and_electricity.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Plot 4: Phase 2 Cumulative Modality Ladder & Standalone / Failure Audit
    # =========================================================================
    fig = plt.figure(figsize=(15.4, 7.6), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.15, 0.95], hspace=0.45, wspace=0.38)
    ax_lad = fig.add_subplot(gs[:, 0])
    ax_st = fig.add_subplot(gs[0, 1])
    ax_rec = fig.add_subplot(gs[1, 1])

    ladder_spec = [
        ("0_random_baseline", "0. Random Baseline", None),
        ("3_script_structural_only", "3. Script Structural (37 feat.)", None),
        ("7_script_calibrated_ensemble", "7. TinyVir-Sc-v1.0.0 (Script)", "tinyvir_sc_v1_0_0"),
        ("9_phase2_plus_audio_pacing", "9. + Audio Pacing (27 feat.)", "9_phase2_plus_audio_pacing"),
        ("10_phase2_plus_editing_motion", "10. + Editing & Motion (28 feat.)", "10_phase2_plus_editing_motion"),
        ("11_phase2_plus_visual_embeddings", "11. + SigLIP2 (TinyVir-MM-Fast)", "11_tinyvir_mm_fast"),
        ("12_phase2_plus_gemma4_e2b_mm", "12. Gemma-4-E2B-MM (LoRA)", "12_gemma4_e2b_mm"),
        ("12b_tinyvir_mm_v1_0_0_ensemble", "12b. TinyVir-MM-v1.0.0 (Ens.)", "12b_tinyvir_mm_v1_0_0_ensemble"),
    ]

    s1_vals, s1_lo, s1_hi = [], [], []
    s2_vals, s2_lo, s2_hi = [], [], []
    lad_labels = []
    for abl_id, lbl, ci_key in ladder_spec:
        lad_labels.append(lbl)
        if ci_key is None:
            v1 = float(abl.loc[abl_id, "pairwise_acc_overall"]) * 100.0
            v2 = float(abl.loc[abl_id, "pairwise_acc_temporal"]) * 100.0
            s1_vals.append(v1)
            s1_lo.append(0.0)
            s1_hi.append(0.0)
            s2_vals.append(v2)
            s2_lo.append(0.0)
            s2_hi.append(0.0)
        else:
            p1, l1, h1 = _get_ci(p2_ci, "split1_creator_disjoint_test", ci_key, "pw_overall")
            p2, l2, h2 = _get_ci(p2_ci, "split2_temporal_forward_test", ci_key, "pw_overall")
            s1_vals.append(p1 * 100.0)
            s1_lo.append((p1 - l1) * 100.0)
            s1_hi.append((h1 - p1) * 100.0)
            s2_vals.append(p2 * 100.0)
            s2_lo.append((p2 - l2) * 100.0)
            s2_hi.append((h2 - p2) * 100.0)

    yl = np.arange(len(ladder_spec))[::-1]
    bh = 0.36
    ax_lad.barh(yl + bh / 2, s1_vals, height=bh, color="#10b981", edgecolor="#0f172a", label="Split 1: Creator-Disjoint (20K, 434 creators)", zorder=3)
    ax_lad.barh(yl - bh / 2, s2_vals, height=bh, color="#38bdf8", edgecolor="#0f172a", label="Split 2: Temporal Forward (20K, 611 creators)", zorder=3)

    for idx in range(len(ladder_spec)):
        if ladder_spec[idx][2] is not None:
            ax_lad.errorbar(s1_vals[idx], yl[idx] + bh / 2, xerr=[[s1_lo[idx]], [s1_hi[idx]]], fmt="none", ecolor="#f8fafc", elinewidth=1.2, capsize=3, zorder=4)
            ax_lad.errorbar(s2_vals[idx], yl[idx] - bh / 2, xerr=[[s2_lo[idx]], [s2_hi[idx]]], fmt="none", ecolor="#f8fafc", elinewidth=1.2, capsize=3, zorder=4)
        off1 = s1_hi[idx] if ladder_spec[idx][2] is not None else 0.0
        off2 = s2_hi[idx] if ladder_spec[idx][2] is not None else 0.0
        ax_lad.text(s1_vals[idx] + off1 + 0.8, yl[idx] + bh / 2, f"{s1_vals[idx]:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#a7f3d0")
        ax_lad.text(s2_vals[idx] + off2 + 0.8, yl[idx] - bh / 2, f"{s2_vals[idx]:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#bae6fd")

    ax_lad.axvline(50.0, color="#fbbf24", linestyle="--", linewidth=1.1, zorder=2)
    ax_lad.set_yticks(yl)
    ax_lad.set_yticklabels(lad_labels, fontsize=9.2, fontweight="bold")
    ax_lad.set_xlim(42, 88)
    ax_lad.set_xlabel("Pairwise Accuracy (%)  —  Error Bars = 95% Creator-Cluster CI", fontsize=10, labelpad=7)
    ax_lad.set_title("Cumulative Modality Ablation Ladder (Split 1 & Split 2 Temporal)", fontsize=12, fontweight="bold", pad=10)
    ax_lad.grid(axis="x", alpha=0.45, zorder=1)
    ax_lad.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.3)
    ax_lad.text(
        0.0, -0.11,
        "Rows 0 & 3: point accuracy (no bootstrap CI in Phase 1 cache). Rows 7–12b: 1,000-rep creator-cluster 95% CIs.",
        transform=ax_lad.transAxes, fontsize=7.5, color="#94a3b8",
    )

    # Top-Right: Standalone Modality Signal
    standalone_spec = [
        ("diag_audio_only", "Audio Only (27 feat.)"),
        ("diag_editing_motion_only", "Editing/Motion Only (28 feat.)"),
        ("tinyvir_sc_v1_0_0", "Script Only (TinyVir-Sc-v1.0.0)"),
        ("diag_visual_siglip2_only", "SigLIP2 Visual Only (768d)"),
    ]
    st_s1, st_s1_lo, st_s1_hi = [], [], []
    st_s2, st_s2_lo, st_s2_hi = [], [], []
    for mk, _ in standalone_spec:
        p1, l1, h1 = _get_ci(p2_ci, "split1_creator_disjoint_test", mk, "pw_overall")
        p2, l2, h2 = _get_ci(p2_ci, "split2_temporal_forward_test", mk, "pw_overall")
        st_s1.append(p1 * 100.0)
        st_s1_lo.append((p1 - l1) * 100.0)
        st_s1_hi.append((h1 - p1) * 100.0)
        st_s2.append(p2 * 100.0)
        st_s2_lo.append((p2 - l2) * 100.0)
        st_s2_hi.append((h2 - p2) * 100.0)

    ys = np.arange(len(standalone_spec))[::-1]
    ax_st.barh(ys + bh / 2, st_s1, height=bh, color="#34d399", edgecolor="#0f172a", label="Split 1", zorder=3)
    ax_st.barh(ys - bh / 2, st_s2, height=bh, color="#60a5fa", edgecolor="#0f172a", label="Split 2 Temporal", zorder=3)
    ax_st.errorbar(st_s1, ys + bh / 2, xerr=[st_s1_lo, st_s1_hi], fmt="none", ecolor="#f8fafc", elinewidth=1.1, capsize=3, zorder=4)
    ax_st.errorbar(st_s2, ys - bh / 2, xerr=[st_s2_lo, st_s2_hi], fmt="none", ecolor="#f8fafc", elinewidth=1.1, capsize=3, zorder=4)
    for idx in range(len(standalone_spec)):
        ax_st.text(st_s1[idx] + st_s1_hi[idx] + 0.8, ys[idx] + bh / 2, f"{st_s1[idx]:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#a7f3d0")
        ax_st.text(st_s2[idx] + st_s2_hi[idx] + 0.8, ys[idx] - bh / 2, f"{st_s2[idx]:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#bae6fd")
    ax_st.axvline(50.0, color="#fbbf24", linestyle="--", linewidth=1.0, zorder=2)
    ax_st.set_yticks(ys)
    ax_st.set_yticklabels([lbl for _, lbl in standalone_spec], fontsize=8.7, fontweight="bold")
    ax_st.set_xlim(45, 90)
    ax_st.set_xlabel("Standalone Pairwise Accuracy (%)", fontsize=9.2)
    ax_st.set_title("Standalone Modality Signal (Single-Tower)", fontsize=11.3, fontweight="bold", pad=8)
    ax_st.grid(axis="x", alpha=0.45, zorder=1)
    ax_st.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.0)

    # Bottom-Right: Phase-1 Confident Failure Audit (visual_or_audio_carried, n=15)
    vis_aud = rec[rec["failure_tag"] == "visual_or_audio_carried"].copy()
    n_va = len(vis_aud)
    p1_err = np.abs(vis_aud["p1_sc_v1_prob"].to_numpy() - vis_aud["actual_label_a_gt_b"].to_numpy())
    rec_models = [
        ("mm_fast_prob", "recovered_mm_fast", "TinyVir-MM-Fast", "#10b981"),
        ("gemma4_mm_prob", "recovered_gemma4_mm", "Gemma-4-E2B-MM", "#2dd4bf"),
        ("mm_v1_0_0_prob", "recovered_mm_v1_0_0", "TinyVir-MM-v1.0.0", "#059669"),
    ]
    shifted_pcts, flipped_pcts, lbls_rec, cols_rec = [], [], [], []
    for pcol, rcol, mlabel, mcol in rec_models:
        m_err = np.abs(vis_aud[pcol].to_numpy() - vis_aud["actual_label_a_gt_b"].to_numpy())
        shifted_pcts.append(float(np.mean(m_err < p1_err)) * 100.0)
        flipped_pcts.append(float(vis_aud[rcol].mean()) * 100.0)
        lbls_rec.append(mlabel)
        cols_rec.append(mcol)

    yr = np.arange(len(rec_models))[::-1]
    ax_rec.barh(yr + 0.16, shifted_pcts, height=0.34, color=cols_rec, edgecolor="#0f172a", label="Error Reduced vs Phase-1 (%)", zorder=3)
    ax_rec.barh(yr - 0.18, flipped_pcts, height=0.28, color="#f59e0b", edgecolor="#0f172a", label="Flipped >0.50 Boundary (%)", zorder=3)
    for idx in range(len(rec_models)):
        n_sh = int(round(shifted_pcts[idx] / 100.0 * n_va))
        n_fl = int(round(flipped_pcts[idx] / 100.0 * n_va))
        ax_rec.text(shifted_pcts[idx] + 1.8, yr[idx] + 0.16, f"{shifted_pcts[idx]:.1f}% ({n_sh}/{n_va})", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#e2e8f0")
        ax_rec.text(flipped_pcts[idx] + 1.8, yr[idx] - 0.18, f"{flipped_pcts[idx]:.0f}% ({n_fl}/{n_va} flipped)", va="center", ha="left", fontsize=7.9, color="#fcd34d")

    ax_rec.set_yticks(yr)
    ax_rec.set_yticklabels(lbls_rec, fontsize=8.7, fontweight="bold")
    ax_rec.set_xlim(0, 118)
    ax_rec.set_xlabel("Share of Top-15 visual_or_audio_carried Outliers (%)", fontsize=9.0)
    ax_rec.set_title("Phase-1 Extreme Outlier Audit (n=15 visual_or_audio_carried)", fontsize=10.8, fontweight="bold", pad=8)
    ax_rec.grid(axis="x", alpha=0.45, zorder=1)
    ax_rec.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569", fontsize=7.8)
    ax_rec.text(
        0.0, -0.29,
        "0/15 extreme Phase-1 outliers flipped (>0.50); Gemma-4 shrinks error on 13/15. Full Split-1 error drops 29.7% -> 21.6% (-27.3% rel.).",
        transform=ax_rec.transAxes, fontsize=7.4, color="#94a3b8",
    )

    fig.savefig(args.out_dir / "04_phase2_modality_ablations.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved 4 figures to:", args.out_dir)
    for p in sorted(args.out_dir.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
