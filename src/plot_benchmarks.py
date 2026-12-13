#!/usr/bin/env python3
"""Generate publication-grade benchmark, latency, calibration, and cost/electricity plots for TinyVir.

Reads verified CSV outputs directly from `experiments_out/` (or `experiments/`):
  - frontier_system1_vs_system2.csv
  - cluster_bootstrap_ci.csv
  - tinyvir_sc_v1_1_0_comparison.csv
Outputs 3 high-DPI PNG charts into `reports/figures/`.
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


# Exact verified parameter counts in every label
META = [
    # (key_in_csv, display_label, color, group)
    ("system1_calibrated_ensemble", "TinyVir-Sc-v1.0.0 (115.8M, Shofo)", "#10b981", "tinyvir"),
    ("tinyvir_sc_v1_1_0", "TinyVir-Sc-v1.1.0 (115.8M, OOD Lingbow)", "#34d399", "tinyvir_ood"),
    ("decision_pplx_decider_flash_v1_3_4b", "pplx-decider-flash-v1.3:free (4B)", "#38bdf8", "pplx"),
    ("decision_pplx_decider_v1_3_27b", "pplx-decider-v1.3:free (27B)", "#0ea5e9", "pplx"),
    ("system2_frontier_nemotron_3_5_super", "nemotron-3.5-super-vl (VL MoE)", "#a78bfa", "s2_llm"),
    ("system2_frontier_nemotron_550b", "nemotron-3-ultra (550B / A55B)", "#8b5cf6", "s2_llm"),
    ("system2_local_tinyjev_4b_q4", "TinyJev-4B-Q4 (4B, n=150)", "#f59e0b", "local_llm"),
    ("decision_skywork_reward_v2_qwen3_4b", "Skywork-Reward-V2-Qwen3 (4B NF4)", "#fb7185", "rm"),
    ("decision_skywork_reward_v2_qwen3_0_6b", "Skywork-Reward-V2-Qwen3 (0.6B FP16)", "#f43f5e", "rm"),
    ("decision_skywork_reward_v2_llama32_1b", "Skywork-Reward-V2-Llama3.2 (1.2B FP16)", "#e11d48", "rm"),
]

CI_MAP = {
    "system1_calibrated_ensemble": ("frontier_300", "system1_calibrated_ensemble"),
    "decision_pplx_decider_flash_v1_3_4b": ("frontier_300", "decision_pplx_decider_flash_v1_3_4b"),
    "decision_pplx_decider_v1_3_27b": ("frontier_300", "decision_pplx_decider_v1_3_27b"),
    "system2_frontier_nemotron_3_5_super": ("frontier_300", "openrouter_nemotron-3.5-super-vl"),
    "system2_frontier_nemotron_550b": ("frontier_300", "openrouter_nemotron-3-ultra-550b-a55b"),
    "system2_local_tinyjev_4b_q4": ("frontier_150", "system2_local_tinyjev_4b_q4"),
    "decision_skywork_reward_v2_qwen3_4b": ("frontier_300", "decision_skywork_reward_v2_qwen3_4b"),
    "decision_skywork_reward_v2_qwen3_0_6b": ("frontier_300", "decision_skywork_reward_v2_qwen3_0_6b"),
    "decision_skywork_reward_v2_llama32_1b": ("frontier_300", "decision_skywork_reward_v2_llama32_1b"),
}


def _get_ci(ci_df: pd.DataFrame, bench: str, model: str, metric: str) -> tuple[float, float, float]:
    sub = ci_df[(ci_df["benchmark"] == bench) & (ci_df["model"] == model) & (ci_df["metric"] == metric)]
    r = sub.iloc[0]
    return float(r["point_estimate"]), float(r["ci_95_low"]), float(r["ci_95_high"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=Path, default=Path("/home/cedricjoel2/tinyvir/experiments_out"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/cedricjoel2/tinyvir/reports/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    fr = pd.read_csv(args.exp_dir / "frontier_system1_vs_system2.csv").set_index("system")
    ci = pd.read_csv(args.exp_dir / "cluster_bootstrap_ci.csv")
    v11 = pd.read_csv(args.exp_dir / "tinyvir_sc_v1_1_0_comparison.csv")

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
                # Same 115.8M architecture & Dell GTX 1050 Ti latency/cost as v1.0.0
                "ms_pair": float(fr.loc["system1_calibrated_ensemble", "batch1_ms_per_pair"]),
                "elec_10k": float(fr.loc["system1_calibrated_ensemble", "elec_usd_per_10k_pairs_b1"]),
                "cloud_10k": float(fr.loc["system1_calibrated_ensemble", "cloud_t4_usd_per_10k_pairs_b1"]),
                "is_free_api": False,
            })
        else:
            bench, cm = CI_MAP[key]
            acc, lo, hi = _get_ci(ci, bench, cm, "pairwise_acc")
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
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=200)
    y_pos = np.arange(len(rdf))[::-1]
    err_lo = (rdf["acc"] - rdf["lo"]) * 100.0
    err_hi = (rdf["hi"] - rdf["acc"]) * 100.0
    vals = rdf["acc"] * 100.0

    bars = ax.barh(
        y_pos, vals, color=rdf["color"], height=0.66, edgecolor="#0f172a", linewidth=0.8, zorder=3
    )
    ax.errorbar(
        vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#f8fafc", elinewidth=1.4, capsize=4, zorder=4
    )
    ax.axvline(50.0, color="#fbbf24", linestyle="--", linewidth=1.3, zorder=2, label="Random Coin Flip (50%)")

    for yp, v, hi_v in zip(y_pos, vals, rdf["hi"] * 100.0):
        ax.text(
            hi_v + 1.1, yp, f"{v:.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1e293b", edgecolor="none", alpha=0.88), zorder=5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["label"], fontsize=9.5, fontweight="bold")
    ax.set_xlim(22, 92)
    ax.set_xlabel("Pairwise Accuracy on Frontier 300 Pairs (%)  —  Error Bars = 95% Creator-Cluster CI", fontsize=10.5, labelpad=8)
    ax.set_title("TinyVir-Sc (115.8M) vs. All Tested Frontier Models & Reward Models", fontsize=13.5, fontweight="bold", pad=14)
    ax.grid(axis="x", zorder=1)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569", fontsize=9.5)
    ax.text(
        0.0, -0.14,
        "Note: v1.0.0 trained on Shofo (6.4K); v1.1.0 trained on Lingbow (48.9K, zero-shot OOD on Frontier 300). Parameter counts are total active/loaded weights.",
        transform=ax.transAxes, fontsize=8.2, color="#94a3b8",
    )
    plt.tight_layout()
    fig.savefig(args.out_dir / "01_accuracy_vs_models.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Plot 2: Accuracy vs Latency (Log Scale) & Calibration (ECE + Brier)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Accuracy vs Latency (log ms/pair)
    for _, r in rdf.iterrows():
        ax1.scatter(r["ms_pair"], r["acc"] * 100.0, s=155, color=r["color"], edgecolor="#f8fafc", linewidth=1.0, zorder=4)
    ax1.axhline(50.0, color="#fbbf24", linestyle="--", linewidth=1.1, zorder=2, label="Random (50%)")
    ax1.set_xscale("log")
    ax1.set_xlim(35, 32000)
    ax1.set_ylim(33, 81)
    ax1.grid(True, which="both", alpha=0.45, zorder=1)
    ax1.set_xlabel("Latency per A/B Pair (ms, log scale — lower is faster)", fontsize=10, labelpad=7)
    ax1.set_ylabel("Pairwise Accuracy (%)", fontsize=10)
    ax1.set_title("Speed vs. Accuracy Frontier (Top-Left = Best)", fontsize=12, fontweight="bold", pad=10)

    offsets = {
        "system1_calibrated_ensemble": (8, 5, "left"),
        "tinyvir_sc_v1_1_0": (8, -11, "left"),
        "decision_pplx_decider_flash_v1_3_4b": (8, 5, "left"),
        "decision_pplx_decider_v1_3_27b": (8, -11, "left"),
        "system2_frontier_nemotron_3_5_super": (-8, 6, "right"),
        "system2_frontier_nemotron_550b": (-8, -12, "right"),
        "system2_local_tinyjev_4b_q4": (-8, 6, "right"),
        "decision_skywork_reward_v2_qwen3_4b": (-8, -12, "right"),
        "decision_skywork_reward_v2_qwen3_0_6b": (8, -2, "left"),
        "decision_skywork_reward_v2_llama32_1b": (8, -3, "left"),
    }
    short_names = {
        "system1_calibrated_ensemble": "TinyVir-Sc-v1.0.0\n(115.8M, 67ms)",
        "tinyvir_sc_v1_1_0": "TinyVir-Sc-v1.1.0 OOD\n(115.8M, 67ms)",
        "decision_pplx_decider_flash_v1_3_4b": "pplx-flash (4B, 405ms)",
        "decision_pplx_decider_v1_3_27b": "pplx-v1.3 (27B, 449ms)",
        "system2_frontier_nemotron_3_5_super": "nemotron-3.5-vl\n(11.1s)",
        "system2_frontier_nemotron_550b": "nemotron-550B\n(15.4s)",
        "system2_local_tinyjev_4b_q4": "TinyJev (4B, 6.5s)",
        "decision_skywork_reward_v2_qwen3_4b": "Skywork (4B, 2.5s)",
        "decision_skywork_reward_v2_qwen3_0_6b": "Skywork (0.6B, 334ms)",
        "decision_skywork_reward_v2_llama32_1b": "Skywork (1.2B, 521ms)",
    }
    for _, r in rdf.iterrows():
        dx, dy, ha = offsets[r["key"]]
        ax1.annotate(
            short_names[r["key"]], (r["ms_pair"], r["acc"] * 100.0),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#f1f5f9", ha=ha,
        )

    # Right: Calibration Error (ECE) & Brier Score (lower is better)
    yp2 = np.arange(len(rdf))[::-1]
    h = 0.36
    ax2.barh(yp2 + h / 2, rdf["ece"], height=h, color="#38bdf8", label="ECE (lower = better)", zorder=3)
    ax2.barh(yp2 - h / 2, rdf["brier"], height=h, color="#a78bfa", label="Brier Score (lower = better)", zorder=3)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([s.split(" (")[0] + " (" + s.split(" (")[1].split(",")[0].rstrip(")") + ")" for s in rdf["label"]], fontsize=8.3)
    ax2.set_xlim(0, 0.60)
    ax2.grid(axis="x", alpha=0.45, zorder=1)
    ax2.set_xlabel("Error (lower is better calibrated)", fontsize=10, labelpad=7)
    ax2.set_title("Calibration Quality (ECE & Brier)", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(args.out_dir / "02_accuracy_vs_latency_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Plot 3: Cost & Electricity per 10,000 Pairs (Log Scale)
    # =========================================================================
    fig, (ax_el, ax_cl) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=200)

    # Left: Local Electricity Cost ($ / 10K pairs, 75W @ $0.15/kWh on GTX 1050 Ti)
    el_df = rdf.dropna(subset=["elec_10k"]).sort_values("elec_10k")
    ye = np.arange(len(el_df))
    ax_el.barh(ye, el_df["elec_10k"], color=el_df["color"], height=0.60, edgecolor="#0f172a", zorder=3)
    ax_el.set_xscale("log")
    ax_el.set_xlim(0.001, 0.9)
    for y_i, val in zip(ye, el_df["elec_10k"]):
        ax_el.text(val * 1.15, y_i, f"${val:.5f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#f8fafc")
    ax_el.set_yticks(ye)
    ax_el.set_yticklabels(el_df["label"], fontsize=8.8)
    ax_el.set_xlabel("Local Electricity USD per 10,000 Pairs (log scale, 75W @ $0.15/kWh)", fontsize=9.5, labelpad=7)
    ax_el.set_title("Local Electricity Cost per 10K A/B Pairs", fontsize=12, fontweight="bold", pad=10)
    ax_el.grid(axis="x", which="both", alpha=0.45, zorder=1)

    # Right: Cloud T4 Equivalent or Paid API Cost ($ / 10K pairs)
    cl_rows = []
    for _, r in rdf.iterrows():
        if r["is_free_api"]:
            continue  # annotated separately below since $0 can't be on log scale
        cl_rows.append({"label": r["label"], "color": r["color"], "cost": r["cloud_10k"], "tag": "T4" if r["key"].startswith(("tinyvir", "system1", "decision_skywork", "system2_local")) else "API"})
    # Add reference Gemini estimates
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
    ax_cl.set_xlim(0.03, 95)
    for y_i, val, tg in zip(yc, cl_df["cost"], cl_df["tag"]):
        ax_cl.text(val * 1.15, y_i, f"${val:.2f} ({tg})", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#f8fafc")
    ax_cl.set_yticks(yc)
    ax_cl.set_yticklabels(cl_df["label"], fontsize=8.5)
    ax_cl.set_xlabel("Cloud T4 Equiv. / Paid API USD per 10,000 Pairs (log scale)", fontsize=9.5, labelpad=7)
    ax_cl.set_title("Cloud / Paid API Cost per 10K A/B Pairs", fontsize=12, fontweight="bold", pad=10)
    ax_cl.grid(axis="x", which="both", alpha=0.45, zorder=1)
    ax_cl.text(
        0.0, -0.15,
        "Note: pplx-decider-v1.3:free (27B) & flash-v1.3:free (4B) are $0 on OpenRouter :free (no paid SKU published); omitted from log axis.",
        transform=ax_cl.transAxes, fontsize=7.6, color="#94a3b8",
    )

    plt.tight_layout()
    fig.savefig(args.out_dir / "03_cost_and_electricity.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved 3 figures to:", args.out_dir)
    for p in sorted(args.out_dir.glob("*.png")):
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
