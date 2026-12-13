# Phase-1 System-1 Viral Script A/B Scorer

Fast, confounder-controlled **System 1** short-form script ranking and calibration engine trained on spoken-script engagement rates (comments, shares, saves, likes, and reach) without creator, metadata, or video-file inputs.

## Key Results (Measured)

| Benchmark | Model | Pairwise Overall | Same Topic | Within Creator | Brier (Post-Temp) | ECE (10-Bin) | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Split 1: Creator-Disjoint Holdout** (`pairs_test`, 20K) | `baseline_random` | 0.5000 | 0.5000 | 0.5000 | 0.2500 | 0.0000 | 0.0000 |
| **Split 1: Creator-Disjoint Holdout** | `baseline_naive_raw_views_lgbm` | 0.5612 | 0.5438 | 0.4815 | 0.2498 | 0.0603 | 0.1525 |
| **Split 1: Creator-Disjoint Holdout** | `model_calibrated_ensemble` | **0.7032** | **0.6916** | **0.6332** *(0.6518 Transformer)* | **0.1939** | **0.0191** | **0.4683** |
| **Split 2: Zero-Leakage Temporal Forward** (`pairs_temporal_test`, 20K) | `baseline_naive_raw_views_lgbm` | 0.4817 | 0.4822 | — | 0.2500 | 0.0185 | 0.0055 |
| **Split 2: Zero-Leakage Temporal Forward** | `model_calibrated_ensemble` | **0.6791** | **0.6790** | — | **0.2051** | **0.0073** | **0.4090** |
| **Frontier (150 Unseen Pairs)** | `system1_calibrated_ensemble` | **0.7200** | — | — | **0.1837** | 0.0649 | — |
| **Frontier (150 Unseen Pairs)** | `system2_local_tinyjev_4b_q4` | 0.4933 | — | — | 0.4364 | 0.4344 | — |

- **Speed & Cost Frontier (Dell GTX 1050 Ti):** System 1 ensemble runs at **62.01 ms/pair** (batch=1) — **104.4x faster** than local 4B LLM-as-a-judge (`6,472.4 ms/pair`), **$0.00194 / 10K pairs** electricity (**58.4x** cheaper), and **29.9x** cheaper than estimated Gemini 2.5 Flash API pricing on cloud T4 equivalent.
- **External YouTube Transfer:** Zero-shot TikTok-to-YouTube engagement-rate signal transfers positively on 211 Cross-Niche Shorts (`comment_rate` $\rho = +0.2589$, `like_rate` $\rho = +0.2396$), while view-count `outlier_x` requires in-domain calibration (5-fold CV on Cedric's 89 scripted YouTube videos lifts within-channel pairwise accuracy from 48.0% zero-shot to **61.51%** / $\rho = +0.3386$).

## Repository Layout

```text
virality-s1/
├── src/
│   ├── common.py                           # Head names, composite weights, Bradley-Terry + SmoothL1 loss, metrics
│   ├── features.py                         # 37 deterministic text-only structural/hook features
│   ├── build_tiktok_dataset.py             # Filtered 6,412 EN scripts + 200K/20K/20K creator-disjoint pairs
│   ├── build_temporal_and_ablation_splits.py # Strict forward-in-time + within-creator + sticker_text splits
│   ├── export_my_youtube.py                # Cedric YouTube Data/Analytics + local script merge (89 scripted)
│   ├── build_yt_cross_niche.py             # 211 Cross-Niche spoken EN YouTube Shorts across 16 niches
│   ├── train_baseline_lgbm.py              # Model A: 5-head LightGBM + LambdaRank + BGE-MLP
│   ├── train_neural_ranker.py              # Model B: FP32 distilroberta-base pairwise ranker + val ensemble fit
│   ├── eval_confounder_and_calibration.py  # Suite 1: 7 models x 4 benchmarks + temporal zero-leak + calibration
│   ├── eval_ablations_and_failures.py      # Suite 2: 13-row ablation + Top-20 failures + Goodhart stress test
│   ├── eval_frontier_s1_vs_s2.py           # Suite 3: GTX 1050 Ti timing + TinyJev-4B frontier + blind kit
│   └── build_and_run_notebook.py           # Builds, executes, and nbformat-validates benchmark notebook
├── scripts/
│   ├── ab_score.py                         # Score & rank 2-100 draft scripts locally or via `--remote dell`
│   ├── prospective_log.py                  # Freeze SHA-256 script predictions pre-publish & log live outcomes
│   └── human_blind_eval.py                 # Blind 100-pair Human vs System 1 evaluation CLI
└── experiments/
    ├── 01_virality_benchmarks.ipynb        # Executed & validated summary notebook
    ├── confounder_control.{csv,json}       # Split 1 & Split 2 metrics across all 7 models
    ├── calibration_reliability.{csv,json}  # Pre/post calibration Brier, ECE, and 10-bin reliability tables
    ├── youtube_channel_eval.{csv,json}     # Split 3 (89 videos + 5-fold CV) & Split 4 (211 Cross-Niche Shorts)
    ├── modality_ablations.{csv,json}       # Rows 0-8 measured + Rows 9-12 Phase-2 planned
    ├── confident_failures.{csv,json}       # Top-20 highest-confidence errors with structured tags & diagnoses
    ├── ab_hook_stress_test.{csv,json}      # 20 scripts x 4 perturbations (80 pairs) Goodhart stress test
    ├── frontier_system1_vs_system2.{csv,json} # Measured System 1 vs TinyJev-4B + Gemini reference estimates
    ├── compression_ratio.json              # Raw MP4 -> Parquet -> Scripts -> BGE -> Shards storage ratios
    ├── human_blind_test_100pairs.csv       # Strictly blind 100-pair human test (no labels/metrics)
    ├── human_blind_test_key.json           # Answer key + System 1 predictions for blind test
    └── prospective_log.csv                 # Clean header-only log ready for live pre-publish freezes
```

## Quickstart CLI Usage

### 1. Score Draft Scripts (A/B Grader)
```bash
python3 scripts/ab_score.py --remote dell --texts \
  "Stop paying \$20/mo for AI tools when your laptop runs this locally in 30 seconds." \
  "Hey guys today I wanted to share a quick update about software tools."
```

### 2. Freeze Pre-Publish Prediction & Log Live Outcome
```bash
# Before posting: hash script & freeze calibrated prediction
python3 scripts/prospective_log.py freeze \
  --title "Why Lightning Kills Whole Herds" \
  --file path/to/script.txt \
  --channel cedric-joel --batch-id batch-01

# After posting: record real metrics & print live Brier/ECE/Spearman
python3 scripts/prospective_log.py log-outcome \
  --prediction-id P20261213... --video-id YOUTUBE_VIDEO_ID \
  --views 2450 --avg-view-pct 74.2 --comments 8 --likes 92 --outlier-x 1.89
```

### 3. Run the 100-Pair Blind Human Benchmark
```bash
python3 scripts/human_blind_eval.py --limit 25
```

## Storage & Hardware Architecture

- **Mac (`/Users/joelc/.gemini/antigravity/scratch/virality-s1/`):** Tiny code, CLIs, and evaluation JSON/CSVs only (`1.8 MB` total).
- **Dell (`/home/cedricjoel2/virality-s1/`):** Heavy parquet datasets, embeddings, checkpoints, and GPU execution (`GTX 1050 Ti 4 GB`, sequential GPU mutex).
- **Phase-2 Colab TPU (Gemma 4 E2B):** Run multimodal audio/visual scoring against the pre-extracted Colab shards (`191.12 MB`, `260.16x` compressed vs filtered MP4s) to populate rows `9`–`12` of `modality_ablations.csv`.
