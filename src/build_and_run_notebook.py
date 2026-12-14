#!/usr/bin/env python3
"""Build, execute, and nbformat-validate experiments/01_virality_benchmarks.ipynb."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output


def build_notebook() -> nbformat.NotebookNode:
    cells = []

    cells.append(
        new_markdown_cell(
            "# TinyVir — Phase 1 & Phase 2 Multimodal Virality Ranking Benchmarks\n\n"
            "Reproducible verification notebook loading all precomputed Phase-1 and Phase-2 evaluation artifacts "
            "across Creator-Disjoint TikTok Holdout, Strict Zero-Leakage Temporal Forward Test, "
            "Cedric's 89 Scripted YouTube Videos, and 211 Cross-Niche YouTube Shorts, plus Calibration, "
            "Full Modality Ablations (Rows 0-12b), Phase-2 Failure Recovery, Controlled Hook Stress Tests, "
            "and the System 1 vs System 2 Frontier."
        )
    )

    cells.append(
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "pd.set_option('display.max_columns', 20)\n"
            "pd.set_option('display.width', 140)\n\n"
            "for cand in [Path('.'), Path('experiments'), Path('/home/cedricjoel2/tinyvir/experiments_out')]:\n"
            "    if (cand / 'confounder_control.csv').exists():\n"
            "        EXP_DIR = cand\n"
            "        break\n"
            "else:\n"
            "    raise FileNotFoundError('Could not locate experiments directory')\n"
            "print(f'Loaded experiments from: {EXP_DIR.resolve()}')"
        )
    )

    cells.append(new_markdown_cell("## 1. Confounder-Controlled Validation (Splits 1 & 2)"))
    cells.append(
        new_code_cell(
            "cc = pd.read_csv(EXP_DIR / 'confounder_control.csv')\n"
            "cols = ['split', 'model', 'pairwise_overall', 'pairwise_same_topic', 'pairwise_within_creator', "
            "'pairwise_cross_topic', 'pairwise_gap_ge_030', 'pairwise_30s_120s', 'brier_post_temp', 'ece_post_temp', 'spearman_composite', 'kendall_composite']\n"
            "print(cc[cols].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 2. Calibration Reliability (10-Bin ECE & Brier Pre vs Post Temperature)"))
    cells.append(
        new_code_cell(
            "cal = json.loads((EXP_DIR / 'calibration_reliability.json').read_text())\n"
            "for split_name in ['split1_test', 'split2_temporal_test']:\n"
            "    print(f'=== {split_name} ===')\n"
            "    df_cal = pd.DataFrame(cal['summary'][split_name]).T\n"
            "    print(df_cal[['brier_pre_cal', 'ece_pre_cal', 'brier_post_temp', 'ece_post_temp', 'temp_scale_a']].to_string())\n"
            "bins_df = pd.DataFrame([b for b in cal['reliability_bins'] if b['calibration_stage'] == 'post_temperature'])\n"
            "print('\\n=== Calibrated Ensemble 10-Bin Reliability (Post-Temperature) ===')\n"
            "print(bins_df[['split', 'bin_low', 'bin_high', 'count', 'mean_pred_prob', 'empirical_win_rate', 'abs_gap']].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 3. External Transfer: Cedric's YouTube Channels (Split 3) & Cross-Niche Shorts (Split 4)"))
    cells.append(
        new_code_cell(
            "yt = json.loads((EXP_DIR / 'youtube_channel_eval.json').read_text())\n"
            "print('=== Split 3: Zero-Shot on Cedric YouTube Channels (N=89) ===')\n"
            "yt_zs = pd.DataFrame(yt['my_youtube_channels']['zero_shot_models'])\n"
            "print(yt_zs[['model', 'pw_within_channel_pooled', 'pw_within_channel_ge_2x_views', 'spearman_channel_outlier_x', 'spearman_averageViewPercentage', 'spearman_views']].to_string(index=False))\n"
            "print('\\n=== Split 3: 5-Fold In-Domain CV on Frozen BGE + Text Features ===')\n"
            "print(pd.DataFrame(yt['my_youtube_channels']['in_domain_5fold_cv']).T.to_string())\n"
            "print('\\n=== Top-8 Predicted vs Actual (Cedric YouTube) ===')\n"
            "print(pd.DataFrame(yt['my_youtube_channels']['top_8_predicted'])[['channel_label', 'title', 'views', 'channel_outlier_x', 'averageViewPercentage', 'pred_composite']].to_string(index=False))\n"
            "print('\\n=== Bottom-8 Predicted vs Actual (Cedric YouTube) ===')\n"
            "print(pd.DataFrame(yt['my_youtube_channels']['bottom_8_predicted'])[['channel_label', 'title', 'views', 'channel_outlier_x', 'averageViewPercentage', 'pred_composite']].to_string(index=False))\n"
            "print('\\n=== Split 4: Cross-Niche YouTube Shorts (N=211, 16 niches) ===')\n"
            "cn = pd.DataFrame(yt['youtube_cross_niche'])\n"
            "print(cn[['model', 'pw_all_pairs', 'pw_ge_3x_outlier', 'pw_within_niche', 'spearman_comment_rate', 'spearman_like_rate', 'spearman_outlier_x']].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 4. Modality Ablations (Rows 0-12b All Measured)"))
    cells.append(
        new_code_cell(
            "abl = pd.read_csv(EXP_DIR / 'modality_ablations.csv')\n"
            "print(abl[['ablation_id', 'status', 'pairwise_acc_overall', 'pairwise_acc_same_topic', 'pairwise_acc_temporal', 'spearman_composite', 'brier_score', 'delta_vs_prev']].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 5. Confident-Failure Analysis (Top-20 Highest-Confidence Errors) & Hook Stress Test"))
    cells.append(
        new_code_cell(
            "cf = pd.read_csv(EXP_DIR / 'confident_failures.csv')\n"
            "print('Failure tag counts:')\n"
            "print(cf['failure_tag'].value_counts().to_string())\n"
            "print('\\nTop-5 Confident Errors:')\n"
            "print(cf.head(5)[['rank', 'pair_type', 'pred_prob_a_gt_b', 'actual_label_a_gt_b', 'views_a', 'views_b', 'failure_tag']].to_string(index=False))\n"
            "st = json.loads((EXP_DIR / 'ab_hook_stress_test.json').read_text())\n"
            "print('\\n=== Controlled A/B Hook & Goodhart Stress Test (20 scripts x 4 perturbations = 80 pairs) ===')\n"
            "print(pd.DataFrame(st['summary']).to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 6. Cost / Latency / Quality Frontier: System 1 vs OpenRouter Frontier System 2 & Compression Ratios"))
    cells.append(
        new_code_cell(
            "fr = json.loads((EXP_DIR / 'frontier_system1_vs_system2.json').read_text())\n"
            "print(pd.DataFrame(fr['summary_rows'])[['system', 'n_pairs', 'status', 'pairwise_acc', 'brier_score', 'ece_10bin', 'batch1_ms_per_pair', 'batch32_ms_per_pair', 'elec_usd_per_10k_pairs_b1', 'elec_usd_per_10k_pairs_b32', 'paid_api_usd_per_10k_pairs']].to_string(index=False))\n"
            "if fr.get('batch32_latency_note'):\n"
            "    print('\\n[Batch=32 Note]', fr['batch32_latency_note'])\n"
            "print('\\n=== Frontier Comparisons (Apples-to-Apples Batch=1 & Batch=32) ===')\n"
            "print(json.dumps(fr['comparisons'], indent=2))"
        )
    )

    cells.append(new_markdown_cell("## 7. Goodhart Clickbait Fix: Before/After Ablation (Clean + Original & Held-Out Spam)"))
    cells.append(
        new_code_cell(
            "gh = pd.read_csv(EXP_DIR / 'goodhart_fix_ablation.csv')\n"
            "print(gh[['variant', 'clean_test_overall', 'clean_acc_delta_pp', 'clean_within_creator', 'clean_temporal_test', 'orig_spam_fooled_rate', 'heldout_spam_fooled_rate', 'hook_removed_win_rate', 'flattened_intro_win_rate', 'truncated_payoff_win_rate']].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 8. Cluster-Bootstrapped 95% Confidence Intervals (Resampled by Creator / Video / Channel)"))
    cells.append(
        new_code_cell(
            "ci = pd.read_csv(EXP_DIR / 'cluster_bootstrap_ci.csv')\n"
            "key_models = ['baseline_naive_raw_views_lgbm', 'model_pairwise_transformer', 'model_calibrated_ensemble', 'fix_a_strip_and_canonicalize', 'fix_b_heavy_adversarial', 'fix_c_pareto_hardened', 'in_domain_5fold_ridge_cv', 'system1_calibrated_ensemble', 'openrouter_nemotron-3-ultra-550b-a55b', 'openrouter_nemotron-3.5-super-vl', 'system2_local_tinyjev_4b_q4', 'ensemble_minus_openrouter_nemotron-3-ultra-550b-a55b', 'ensemble_minus_openrouter_nemotron-3.5-super-vl']\n"
            "sub_ci = ci[ci['model'].isin(key_models) | ci['model'].str.startswith('decision_') | ci['model'].str.startswith('ensemble_minus_decision_')]\n"
            "print(sub_ci[['benchmark', 'metric', 'model', 'point_estimate', 'ci_95_low', 'ci_95_high', 'n_pairs_or_rows', 'n_clusters', 'cluster_unit']].to_string(index=False))\n"
            "print('\\n=== Within-Creator Sensitivity: Pair-Weighted vs Creator-Macro (61 Unseen Creators) ===')\n"
            "wc_ci = ci[(ci['benchmark'] == 'split1_within_creator') & ci['metric'].isin(['pw_within_creator_all', 'pw_within_creator_macro_by_creator'])]\n"
            "print(wc_ci[['metric', 'model', 'point_estimate', 'ci_95_low', 'ci_95_high', 'cluster_unit']].to_string(index=False))"
        )
    )

    cells.append(new_markdown_cell("## 9. Phase 2 Multimodal Evaluation (1,000-Rep Cluster CIs, Failure Audit & Compression)"))
    cells.append(
        new_code_cell(
            "p2 = pd.read_csv(EXP_DIR / 'phase2_multimodal_summary.csv')\n"
            "p2_key = p2[p2['metric'].isin(['pw_overall', 'pw_same_topic', 'pw_within_creator_all', 'pw_within_creator_macro_by_creator', 'pairwise_acc', 'brier', 'ece'])]\n"
            "print(p2_key[['benchmark', 'metric', 'model', 'point_estimate', 'ci_95_low', 'ci_95_high', 'n_clusters']].to_string(index=False))\n"
            "print('\\n=== Frontier 300 Paired Deltas (Phase 2 vs Baselines) ===')\n"
            "print(p2[p2['benchmark'] == 'frontier_300_paired_diff'][['metric', 'point_estimate', 'ci_95_low', 'ci_95_high']].to_string(index=False))\n"
            "rec = json.loads((EXP_DIR / 'phase2_failure_recovery.json').read_text())\n"
            "print('\\n=== Phase-1 Confident Failure Recovery Summary ===')\n"
            "print(json.dumps(rec['summary'], indent=2))\n"
            "comp_r = json.loads((EXP_DIR / 'compression_ratio.json').read_text())\n"
            "print('\\n=== Storage Compression Ratios ===')\n"
            "print(json.dumps(comp_r['compression_ratios'], indent=2))"
        )
    )

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    return nb


def execute_notebook(nb: nbformat.NotebookNode) -> nbformat.NotebookNode:
    ns: dict = {}
    exec_count = 1
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(cell.source, f"<cell-{exec_count}>", "exec"), ns)
        out_text = buf.getvalue()
        cell.execution_count = exec_count
        cell.outputs = [new_output(output_type="stream", name="stdout", text=out_text)] if out_text else []
        exec_count += 1
    nbformat.validate(nb)
    return nb


def main() -> None:
    nb = build_notebook()
    nb = execute_notebook(nb)
    out_path = Path("/home/cedricjoel2/tinyvir/experiments_out/01_virality_benchmarks.ipynb")
    nbformat.write(nb, str(out_path))
    print(f"Validated and executed notebook saved to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
