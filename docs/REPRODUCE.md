# Reproducing TinyVir Datasets, Model Weights, and Benchmarks

This guide is for developers and researchers who want to **rebuild the datasets from scratch, train model weights, or re-run the evaluation suites** reported in [`docs/BENCHMARKS.md`](BENCHMARKS.md):

- **`TinyVir-Sc` (`Sc` = Script-Only):** `TinyVir-Sc-v1.0.0` & `TinyVir-Sc-v1.1.0` — spoken script text only.
- **`TinyVir-MM` (`MM` = Multimodal):** `TinyVir-MM-Fast` & `TinyVir-MM-v1.0.0` — spoken script + audio pacing + cuts/motion + visual keyframes.

If you only want to **use** TinyVir on your own scripts or videos, start with the Quickstart in [`README.md`](../README.md).

---

## 1. Prerequisites & Dataset Licensing

- **Why weights are not in git:** Pre-trained checkpoints are excluded so the repository stays under `10 MB` and respects upstream dataset licenses:
  - **Shofo (`Shofo/shofo-tiktok-general-small`):** Custom dataset terms (`other` on Hugging Face). Used for `TinyVir-Sc-v1.0.0`, `TinyVir-MM-Fast`, and `TinyVir-MM-v1.0.0`.
  - **Lingbow (`lingbow/tiktok-video-engagement-200k`):** `cc-by-nc-4.0`. Used for `TinyVir-Sc-v1.1.0`.
- **Hardware expectations:**
  - **Phase 1 scripts (`TinyVir-Sc-v1.0.0`):** Runs cleanly on a single consumer GPU with 4 GB VRAM (tested on an NVIDIA GTX 1050 Ti in FP32) and ~14 GB RAM.
  - **Phase 1.1 (`TinyVir-Sc-v1.1.0`):** Model A runs on CPU/4 GB GPU; `distilroberta-base` fine-tuning over 80K pairs was run on a Colab T4 (`~20 min`).
  - **Phase 2 multimodal (`TinyVir-MM`):** Audio, editing/motion, and `SigLIP2` extraction across 6,412 videos was streamed on a Colab T4 High-RAM VM (`~3.4 hrs`); native `google/gemma-4-E2B` BF16 LoRA (`24.6M` trainable / `5.13B` total) requires a 24 GB+ GPU (tested on Colab L4).

### Install Environment

```bash
git clone https://github.com/joelcedric2/tinyvir.git
cd tinyvir
pip install torch transformers lightgbm sentence-transformers "numpy<2.3" pandas scipy joblib scikit-learn "opencv-python-headless<5" imageio-ffmpeg peft accelerate safetensors soundfile pyarrow tqdm matplotlib nbformat
```

---

## 2. Phase 1: Script-Only Models (`TinyVir-Sc-v1.0.0`)

```bash
# 1. Build clean English script dataset (6,412 videos, 4,588 creators) + 200K/20K/20K creator-disjoint pairs
python3 src/build_tiktok_dataset.py

# 2. Build strict forward-in-time temporal split, within-creator test pairs, and sticker-text ablation
python3 src/build_temporal_and_ablation_splits.py

# 3. Train Model A (5-head LightGBM + LambdaRank + BGE-small Pairwise MLP)
python3 src/train_baseline_lgbm.py

# 4. Train Model B (distilroberta-base pairwise ranker) + fit calibrated ensemble on val
python3 src/train_neural_ranker.py

# 5. Train & evaluate clickbait-hardened Pareto v2 models (canonicalized text + 33 features)
python3 src/eval_goodhart_fix.py
```

---

## 3. Cross-Dataset Scaling (`TinyVir-Sc-v1.1.0`)

Trains the same script architecture on `lingbow/tiktok-video-engagement-200k` (`48,927` clean English non-ad scripts across `1,504` creators, exact `days_since_post == 14`, follower-normalized reach, deduplicated against Shofo):

```bash
python3 src/build_lingbow_dataset.py
python3 src/train_tinyvir_sc_v1_1.py
python3 src/colab_train_v1_1_transformer.py    # Run on T4/L4 GPU (~20 min on T4 for 80K pairs)
python3 src/finalize_v1_1_ensemble.py
python3 src/eval_tinyvir_v1_1_vs_v1_0.py
```

---

## 4. Phase 2: Multimodal Models (`TinyVir-MM-Fast` & `TinyVir-MM-v1.0.0`)

```bash
# 1. Stream-extract 27 audio prosody + 28 editing/motion + 768d SigLIP2 embeddings + 4-keyframe/10s-audio shards
python3 src/extract_multimodal_features.py

# 2. Train standalone modality towers & cumulative Rows 9, 10, 11 (TinyVir-MM-Fast) for Split 1 + Split 2 Temporal
python3 src/train_phase2_ablations.py

# 3. Train Row 12 native multimodal LoRA ranker (google/gemma-4-E2B on L4/A100) + TinyVir-MM-v1.0.0 ensemble
python3 src/colab_train_gemma4_mm.py --epochs_s1 1 --epochs_s2 1 --max_pairs_s2 1200 --run_temporal
```

---

## 5. Run Evaluations, Audits, Plots & Notebook

```bash
# Phase 1 evaluations (requires OPENROUTER_API_KEY in env for OpenRouter Frontier baselines)
python3 src/eval_confounder_and_calibration.py
python3 src/eval_ablations_and_failures.py
python3 src/eval_frontier_s1_vs_s2.py
python3 src/eval_openrouter_frontier.py
python3 src/eval_pplx_decider_frontier.py
python3 src/eval_decision_models.py
python3 src/eval_cluster_bootstrap.py

# Phase 2 multimodal 1,000-rep cluster CIs, failure recovery audit & latency/cost benchmarks
python3 src/eval_phase2_multimodal.py --stage mm_fast_bench
python3 src/eval_phase2_multimodal.py --stage full --B 1000

# Optional YouTube cross-niche / channel transfer evaluation (requires YouTube API / data export)
python3 src/export_my_youtube.py
python3 src/build_yt_cross_niche.py

# Regenerate all 4 benchmark PNGs in reports/figures/ and rebuild/execute summary notebook
python3 src/plot_benchmarks.py
python3 src/build_and_run_notebook.py
```

---

## 6. Repository Directory Map

```text
tinyvir/
├── docs/
│   ├── BENCHMARKS.md                         # Full metrics, 95% CIs, fairness audits & failure analyses
│   └── REPRODUCE.md                          # Dataset prep, training, evaluation & repo guide (this file)
├── scripts/
│   ├── ab_score.py                           # End-user CLI: rank draft scripts (`--hardened`)
│   ├── mm_score.py                           # End-user CLI: rank finished .mp4 videos (`TinyVir-MM-Fast`)
│   ├── prospective_log.py                    # Freeze SHA-256 predictions pre-publish & log real outcomes
│   └── human_blind_eval.py                   # Interactive 100-pair blind human benchmark CLI
├── src/
│   ├── common.py                             # Head names, composite weights, Bradley-Terry + SmoothL1 loss
│   ├── features.py                           # 37 text features + canonicalization + 33 clickbait-hardened features
│   ├── build_tiktok_dataset.py               # Filtered 6,412 EN scripts + 200K/20K/20K creator-disjoint pairs
│   ├── build_temporal_and_ablation_splits.py # Forward-in-time + within-creator + sticker-text splits
│   ├── build_lingbow_dataset.py              # Lingbow 49K adapter (exact day-14, follower-normalized)
│   ├── train_baseline_lgbm.py                # Phase 1 Model A: LightGBM 5-head + LambdaRank + BGE-MLP
│   ├── train_neural_ranker.py                # Phase 1 Model B: distilroberta-base pairwise ranker + val blend
│   ├── train_tinyvir_sc_v1_1.py              # Phase 1.1 Model A trainer
│   ├── colab_train_v1_1_transformer.py       # Phase 1.1 Colab T4/L4 AMP trainer for distilroberta-base
│   ├── finalize_v1_1_ensemble.py             # Phase 1.1 convex ensemble & Platt temperature fit
│   ├── extract_multimodal_features.py        # Phase 2 streaming audio, editing/motion, SigLIP2 & media shards
│   ├── train_phase2_ablations.py             # Phase 2 Rows 9-11 (TinyVir-MM-Fast) & standalone towers
│   ├── colab_train_gemma4_mm.py              # Phase 2 Row 12 google/gemma-4-E2B native multimodal LoRA trainer
│   ├── eval_confounder_and_calibration.py    # Phase 1 Suite 1: confounder control + calibration
│   ├── eval_ablations_and_failures.py        # Phase 1 Suite 2: ablations + Top-20 failures + clickbait stress test
│   ├── eval_frontier_s1_vs_s2.py             # Phase 1 Suite 3: Local TinyJev-4B + blind human kit
│   ├── eval_openrouter_frontier.py           # Phase 1 Suite 3b: OpenRouter Frontier judges
│   ├── eval_decision_models.py               # Phase 1 Suite 3c: B=32 padding diagnostic + Skywork-Reward-V2
│   ├── eval_pplx_decider_frontier.py         # Phase 1 Suite 3d: Perplexity Decider V1.3 (27B & 4B) + distillation CV
│   ├── eval_tinyvir_v1_1_vs_v1_0.py          # Phase 1.1 vs v1.0 head-to-head cluster-CI benchmark
│   ├── eval_goodhart_fix.py                  # Goodhart before/after Pareto defense (fix_a, fix_b, fix_c)
│   ├── eval_cluster_bootstrap.py             # 1,000-replicate cluster-bootstrapped 95% CIs (Phase 1)
│   ├── eval_phase2_multimodal.py             # Phase 2 1,000-rep CIs, failure recovery & latency/cost suite
│   ├── export_my_youtube.py                  # Optional YouTube Data/Analytics channel benchmark
│   ├── build_yt_cross_niche.py               # Optional 211 Cross-Niche YouTube Shorts benchmark
│   ├── plot_benchmarks.py                    # Generate all 4 benchmark figures in reports/figures/
│   └── build_and_run_notebook.py             # Build, execute & validate experiments/01_virality_benchmarks.ipynb
└── experiments/
    ├── 01_virality_benchmarks.ipynb          # Executed summary notebook
    ├── modality_ablations.{csv,json}         # Full Rows 0-12b ablation ladder (all MEASURED)
    ├── phase2_multimodal_summary.{csv,json}  # Phase 2 1,000-rep creator-cluster 95% CIs
    ├── phase2_ablations_summary.json         # Phase 2 standalone & Rows 9-11 ensemble weights
    ├── phase2_failure_recovery.{csv,json}    # Top-20 Phase-1 outlier audit + Top-10 MM failures
    ├── ab_hook_stress_test.{csv,json}        # Clickbait / formatting stress test (20 scripts x 4 perturbations)
    ├── calibration_reliability.{csv,json}    # Brier, ECE & 10-bin reliability tables
    ├── cluster_bootstrap_ci.{csv,json}       # Phase 1 cluster-bootstrapped 95% CIs
    ├── confident_failures.{csv,json}         # Phase 1 Top-20 highest-confidence errors
    ├── confounder_control.{csv,json}         # Split 1 & Split 2 metrics across Phase 1 models
    ├── decision_models_frontier_300.json     # Skywork-Reward-V2 raw scores & B=32 padding diagnostic
    ├── pplx_decider_frontier_300.json        # Perplexity Decider V1.3 (27B & 4B) & distillation CV
    ├── tinyvir_sc_v1_1_0_comparison.{csv,json}# TinyVir-Sc-v1.1.0 vs v1.0.0 comparison CIs
    ├── frontier_system1_vs_system2.{csv,json}# Frontier 300 accuracy, latency & cost summary
    ├── frontier_300_pairs.csv                # Stratified 300-pair Frontier sample metadata
    ├── compression_ratio.json                # Raw MP4 -> Parquet -> Phase 2 compact features ratios
    ├── human_blind_test_100pairs.csv         # Blind 100-pair human test inputs
    ├── human_blind_test_key.json             # Answer key & System-1 predictions for blind test
    └── prospective_log.csv                   # Log for tracking pre-publish vs real upload outcomes
```
