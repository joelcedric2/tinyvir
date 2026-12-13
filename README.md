# TinyVir (`TinyVir-Sc-v1.0.0` / `TinyVir-MM-v1.0.0`)

Fast, confounder-controlled **System 1** short-form virality ranking, calibration, and safety-hardened A/B evaluation engine trained on spoken-script engagement rates (comments, shares, saves, likes, and reach) without creator, metadata, or video-file inputs.

- **`TinyVir-Sc-v1.0.0`** — Script-only System-1 multi-head ensemble (Phase 1, shipped below).
- **`TinyVir-MM-v1.0.0`** — Multimodal video + audio + editing + script ranker (Phase 2, Colab TPU notebook ready in `notebooks/01_colab_tpu_gemma4_e2b_phase1.ipynb`).

## Benchmark Visualizations (`TinyVir-Sc-v1.0.0` & `v1.1.0` vs. All Tested Models)

Parameter counts reflect total active/loaded neural weights (`TinyVir-Sc-v1.0.0` / `v1.1.0`: `82.12M` `distilroberta-base` + `0.21M` head + `33.36M` `bge-small-en-v1.5` + `0.14M` MLP = **`115.83M`**, plus LightGBM GBDTs). Regenerate via `python src/plot_benchmarks.py`.

![TinyVir-Sc vs All Tested Frontier Models & Reward Models](reports/figures/01_accuracy_vs_models.png)

![Speed vs Accuracy Frontier & Calibration Quality](reports/figures/02_accuracy_vs_latency_and_calibration.png)

![Local Electricity & Cloud/API Cost per 10K A/B Pairs](reports/figures/03_cost_and_electricity.png)

## Key Results (With 95% Cluster-Bootstrapped CIs)

Confidence intervals use **1,000-replicate cluster resampling** (creator clusters for TikTok/Frontier; video/channel clusters for YouTube).

| Benchmark | Model | Pairwise Overall [95% CI] | Same Topic [95% CI] | Within Creator [95% CI] | Brier | ECE [95% CI] | Spearman $\rho$ [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Split 1: Creator-Disjoint** (`20K`, `434` creators) | `baseline_naive_raw_views_lgbm` | 0.5612 [0.5115, 0.6026] | 0.5438 [0.4965, 0.5893] | 0.4815 [0.4000, 0.5473] | 0.2498 | 0.0603 | 0.1525 [0.0232, 0.2407] |
| **Split 1: Creator-Disjoint** | `model_calibrated_ensemble` | **0.7032** [0.6645, 0.7390] | **0.6916** [0.6514, 0.7306] | 0.6332 *(0.6518 Trans.)* | **0.1939** | **0.0191** [0.0100, 0.0519] | **0.4683** [0.3966, 0.5284] |
| **Split 1: Creator-Disjoint** | `fix_c_pareto_hardened` | 0.6906 [0.6492, 0.7277] | 0.6721 [0.6322, 0.7132] | **0.6452** [0.4868, 0.6833] | 0.2006 | 0.0381 [0.0128, 0.0746] | 0.4496 [0.3766, 0.5127] |
| **Split 2: Temporal Forward** (`20K`, `611` creators) | `baseline_naive_raw_views_lgbm` | 0.4817 [0.4455, 0.5176] | 0.4822 [0.4422, 0.5246] | — | 0.2500 | 0.0185 | 0.0055 [-0.0704, 0.0831] |
| **Split 2: Temporal Forward** | `model_calibrated_ensemble` | **0.6791** [0.6439, 0.7132] | **0.6790** [0.6404, 0.7131] | — | **0.2051** | **0.0073** [0.0097, 0.0385] | **0.4090** [0.3401, 0.4725] |
| **Frontier (`300` pairs, `262` creators)** | `system1_calibrated_ensemble` | **0.7333** [0.6415, 0.8238] | — | — | **0.1753** | **0.0599** | — |
| **Frontier (`300` pairs)** | `nemotron-3-ultra-550b` (OpenRouter S2) | 0.5300 [0.4162, 0.6471] | — | — | 0.3915 | 0.3840 | — |
| **Frontier (`300` pairs)** | `nemotron-3.5-super-vl` (OpenRouter S2) | 0.5633 [0.4485, 0.6667] | — | — | 0.3411 | 0.3004 | — |
| **Frontier (`300` pairs)** | `pplx-decider-v1.3:free` *(27B S1 Decision)* | 0.5733 [0.4522, 0.6779] | 0.5867 [0.4246, 0.7190] | — | 0.3044 | 0.2155 | — |
| **Frontier (`300` pairs)** | `pplx-decider-flash-v1.3:free` *(4B S1 Decision)* | 0.6000 [0.4941, 0.6969] | **0.6333** [0.4966, 0.7592] | — | 0.3003 | 0.2245 | — |
| **Frontier (`300` pairs)** | `Skywork-Reward-V2-Qwen3-4B` *(NF4 RM)* | 0.4500 [0.3492, 0.5567] | 0.4733 [0.3347, 0.6334] | — | 0.4830 | 0.4630 | — |
| **Frontier (`300` pairs)** | `Skywork-Reward-V2-Qwen3-0.6B` *(FP16 RM)* | 0.4067 [0.3043, 0.5235] | 0.4267 [0.2807, 0.5726] | — | 0.4603 | 0.4290 | — |
| **Frontier (`300` pairs)** | `Skywork-Reward-V2-Llama-3.2-1B` *(FP16 RM)* | 0.3800 [0.2851, 0.4814] | 0.4000 [0.2678, 0.5518] | — | 0.5179 | 0.5125 | — |
| **Frontier (`150` pairs)** | `TinyJev-4B-Q4_K_M` (Local Vulkan S2) | 0.4933 [0.3624, 0.6389] | — | — | 0.4364 | 0.4344 | — |

- **Within-Creator Creator-Macro vs. Pair-Weighted Note (`61` unseen creators):** Creator `espn` contributes `1,934 / 2,249` (**86.0%**) within-creator pairs (top-3 `espn`, `shadyhoopcuts`, `aliviadonai` = **94.9%**), which pulls pair-weighted creator-bootstrap lower bounds downward whenever `espn` is omitted or down-weighted. Equal-weight **creator-macro-averaged** accuracy (`1/61` per creator) removes this skew and produces symmetric CIs: `baseline_naive_raw_views_lgbm` = **0.5570** [0.4500, 0.6650], `model_pairwise_transformer` = **0.6147** [0.5029, 0.7260], `model_calibrated_ensemble` = **0.6467** [0.5355, 0.7572], `fix_c_pareto_hardened` = **0.6792** [0.5723, 0.7856], and `model_rate_normalized_lgbm` = **0.6998** [0.5969, 0.8029].
- **Frontier Gains (`n=300`):**
  - vs. **OpenRouter Generative Judges:** System 1 outperforms `nemotron-3-ultra-550b` by **+20.33 pp** [**+5.40, +36.13**] and `nemotron-3.5-super-vl` by **+17.00 pp** [**+1.74, +34.26**] while running at **67.13 ms/pair** (batch=1) / **111.26 ms/pair** (batch=32): **229.9x / 165.0x faster** (batch=1) and **102.9x / 75.1x cheaper** than paid API cloud pricing (**3,200x / 2,335x** cheaper on local electricity). *(Batch=32 is slower per pair than Batch=1 because dynamic padding stretches sequences from **163.4** mean tokens at `B=1` to **320.0** padded tokens at `B=32`, multiplying quadratic $O(L^2)$ attention FLOPs by **2.94x** while FP32 compute without Tensor Cores on the 4 GB GTX 1050 Ti already saturates.)*
  - vs. **Open-Weight Frontier Decision/Reward Models:**
    - `perplexity/pplx-decider-v1.3:free` (27B Qwen3.8, Apache 2.0): **57.33%** [45.22%, 67.79%] at **448.8 ms/pair** — System 1 leads by **+16.00 pp** [**+1.48, +32.14**] and runs **6.69x** faster (B1) / **4.03x** (B32).
    - `perplexity/pplx-decider-flash-v1.3:free` (4B Qwen3.5 distilled, Apache 2.0): **60.00%** [49.41%, 69.69%] (**63.33%** same-topic) at **405.2 ms/pair** — System 1 leads by **+13.33 pp** [**-1.27, +28.67**] and runs **6.04x** faster (B1) / **3.64x** (B32). *(Creator-grouped 5-fold CV distillation check: zero-shot `pplx-decider-v1.3` only agrees **52.0%** with System 1 ($\rho = +0.0246$) and blending shifts OOF accuracy `73.33% -> 72.33%` (`-1.00 pp`, though ECE improves `0.0599 -> 0.0378`). Directly fine-tuning Apache-2.0 `pplx-decider-flash-v1.3` (4B) on ground-truth labels dominates zero-shot distillation.)*
    - `Skywork-Reward-V2`: System 1 beats `Skywork-Reward-V2-Qwen3-4B` (NF4) by **+28.33 pp** [**+13.56, +41.41**] (**37.41x** faster & cheaper at B1: `67.13 ms` vs `2,511.0 ms/pair`), `Skywork-Reward-V2-Qwen3-0.6B` (FP16) by **+32.67 pp** [**+17.68, +45.65**] (**4.97x** faster & cheaper), and `Skywork-Reward-V2-Llama-3.2-1B` (FP16) by **+35.33 pp** [**+21.14, +47.83**] (**7.76x** faster & cheaper). General RLHF preference models score below 50% here because helpfulness/assistant rewards do not transfer to organic audience retention/engagement rates.
- **Apples-to-Apples Local Speed/Cost (`n=150` vs `TinyJev-4B`):** Batch=1 speedup **96.42x** matches Batch=1 electricity ratio **96.41x** (`$0.20226 / $0.00210`); Batch=32 speedup **58.17x** matches Batch=32 electricity ratio **58.17x** (`$0.20226 / $0.00348`).
- **Goodhart Clickbait Fix (`experiments/goodhart_fix_ablation.csv`):** `fix_c_pareto_hardened` (canonicalized text + 33 features + 75/25 safety blend) cuts ALL-CAPS spam fooled rate from **85%** (original) and **65%** (held-out unseen spam) down to **0% / 0%**, raises filler-intro rejection from **65% to 95%**, and keeps clean test accuracy at **69.06%** (**-1.26 pp**).
- **YouTube Transfer (`Splits 3 & 4`):** Zero-shot engagement rate transfers on 211 Cross-Niche Shorts (`comment_rate` $\rho = +0.2911$ [+0.1574, +0.4238], `like_rate` $\rho = +0.2396$ [+0.0879, +0.3734]); 5-fold CV Ridge on Cedric's 89 scripted YouTube videos hits **0.5794** [0.5106, 0.6471] within-channel pairwise accuracy ($\rho = +0.2769$ on `outlier_x`, $+0.3273$ on `views`; tuned CV **0.6151**).

## `TinyVir-Sc-v1.1.0` (Lingbow 49K, Exact Day-14, Follower-Normalized) vs. `TinyVir-Sc-v1.0.0`

Trained strictly on **`lingbow/tiktok-video-engagement-200k`** (`48,927` clean English non-ad spoken scripts across `1,504` creators — **7.6x larger** than v1.0.0, zero Shofo overlap, exact `days_since_post == 14` snapshots, true follower-normalized `reach = play_count / follower_count`, Goodhart-hardened 33 features; `distilroberta-base` fine-tuned on **80,000** balanced pairs on Colab **T4** using `0.94` compute units):

| Benchmark | `TinyVir-Sc-v1.1.0` [95% Cluster CI] | Baseline / Comparison | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Lingbow Test** (`20K`, `151` creators) | **0.5992** [0.5736, 0.6250] (**0.6910** `gap>=0.30`, **0.0141** ECE, $\rho=+0.3458$) | Naive raw views: **0.4615** [0.4313, 0.4910] ($\rho=-0.1373$) | **+13.77 pp** over raw-view regression |
| **Lingbow Within-Creator** (`4,047`, `138` creators) | **0.5733** [0.5483, 0.5955] | Naive raw views: **0.5162** [0.4960, 0.5394] | **+5.71 pp**, balanced across 138 creators (zero `espn`-style skew) |
| **Shofo Test (Zero-Shot OOD)** (`20K`, `434` creators) | **0.6274** [0.5858, 0.6613] (**0.6689** cross-topic, $\rho=+0.3305$) | `v1.0.0` in-domain: **0.7032** [0.6645, 0.7390] | Strong zero-shot cross-dataset transfer |
| **Frontier 300 (Zero-Shot OOD)** (`262` creators) | **0.6800** [0.5824, 0.7695] (`Brier=0.2168`, `ECE=0.1044`) | `v1.0.0`: **0.7333** (`-5.33 pp` [-17.55, +6.72]); `pplx-27B`: **0.5733** | Beats **every** external frontier model zero-shot (**+10.67 pp** over `pplx-decider-v1.3:free`) |
| **YouTube Cross-Niche** (`211` Shorts) | `like_rate` $\rho=+0.2261$, `comment_rate` $\rho=+0.1138$ | `v1.0.0`: `like` $+0.2396$, `comment` $+0.2911$ | `v1.0.0` remains stronger on YouTube comment density |
| **Goodhart Spam Stress Test** | Orig **60%** / Held-out **10%** fooled | `v1.0.0` `fix_c_pareto_hardened`: **0% / 0%** | Data scale alone does not replace `v1.0.0`'s adversarial blend |

**Scientific takeaway:** `TinyVir-Sc-v1.0.0` (`fix_c_pareto_hardened`) stays our recommended production script ranker for hook-driven spoken storytelling & clickbait immunity, while **`TinyVir-Sc-v1.1.0`** proves strong zero-shot cross-dataset generalization (**68.00%** on unseen `frontier_300_pairs`) and confirms that **scaling raw text rows 7.6x alone will not approach 90%** — unlocking **Phase 2 Multimodal (`TinyVir-MM-v1.0.0` on Colab TPU)** is the real ceiling breaker.

## Repository Layout

```text
tinyvir/
├── src/
│   ├── common.py                           # Head names, composite weights, Bradley-Terry + SmoothL1 loss, metrics
│   ├── features.py                         # 37 text features + canonicalize_script_text + 33 hardened features
│   ├── build_tiktok_dataset.py             # Filtered 6,412 EN scripts + 200K/20K/20K creator-disjoint pairs
│   ├── build_temporal_and_ablation_splits.py # Strict forward-in-time + within-creator + sticker_text splits
│   ├── export_my_youtube.py                # Cedric YouTube Data/Analytics + local script merge (89 scripted)
│   ├── build_yt_cross_niche.py             # 211 Cross-Niche spoken EN YouTube Shorts across 16 niches
│   ├── train_baseline_lgbm.py              # Model A: 5-head LightGBM + LambdaRank + BGE-MLP
│   ├── train_neural_ranker.py              # Model B: FP32 distilroberta-base pairwise ranker + val ensemble fit
│   ├── eval_confounder_and_calibration.py  # Suite 1: 7 models x 4 benchmarks + temporal zero-leak + calibration
│   ├── eval_ablations_and_failures.py      # Suite 2: 13-row ablation + Top-20 failures + Goodhart stress test
│   ├── eval_frontier_s1_vs_s2.py           # Suite 3: Local TinyJev-4B frontier + 100-pair blind human kit
│   ├── eval_openrouter_frontier.py         # Suite 3b: 300-pair OpenRouter Frontier System-2 + apples-to-apples cost
│   ├── eval_pplx_decider_frontier.py       # Suite 3d: Perplexity Decider V1.3 (27B & Flash 4B) + distillation CV check
│   ├── eval_decision_models.py             # Suite 3c: Batch=32 padding diagnostic + Skywork-Reward-V2 frontier benchmark
│   ├── build_lingbow_dataset.py            # Lingbow 49K adapter (exact day-14, follower-normalized, Shofo-deduped)
│   ├── train_tinyvir_sc_v1_1.py            # Model A trainer for TinyVir-Sc-v1.1.0 (LGBM + LambdaRank + BGE-MLP)
│   ├── colab_train_v1_1_transformer.py     # Colab T4/L4 AMP trainer for distilroberta-base (80K-200K pairs)
│   ├── finalize_v1_1_ensemble.py           # Fit convex ensemble weights & Platt temperature on Lingbow val
│   ├── eval_tinyvir_v1_1_vs_v1_0.py        # Head-to-head cluster-CI benchmark (v1.1.0 vs v1.0.0 across all splits)
│   ├── eval_goodhart_fix.py                # Goodhart before/after Pareto defense (fix_a, fix_b, fix_c)
│   ├── eval_cluster_bootstrap.py           # 1,000-replicate creator/channel/video cluster-bootstrapped 95% CIs
│   └── build_and_run_notebook.py           # Builds, executes, and nbformat-validates benchmark notebook
├── scripts/
│   ├── ab_score.py                         # Score & A/B-rank 2-100 scripts (`--hardened` for Pareto v2)
│   ├── prospective_log.py                  # Freeze SHA-256 script predictions pre-publish & log live outcomes
│   └── human_blind_eval.py                 # Blind 100-pair Human vs System 1 evaluation CLI
└── experiments/
    ├── 01_virality_benchmarks.ipynb        # Executed & validated summary notebook
    ├── ab_hook_stress_test.{csv,json}      # 20 scripts x 4 perturbations (80 pairs) Goodhart stress test
    ├── calibration_reliability.{csv,json}  # Pre/post calibration Brier, ECE, and 10-bin reliability tables
    ├── cluster_bootstrap_ci.{csv,json}     # 222 cluster-bootstrapped 95% CIs across all benchmarks
    ├── confident_failures.{csv,json}       # Top-20 highest-confidence errors with structured tags & diagnoses
    ├── confounder_control.{csv,json}       # Split 1 & Split 2 metrics across all 7 models
    ├── decision_models_frontier_300.json   # Skywork-Reward-V2 (0.6B/1B/4B) raw scores & B=32 padding diagnostic
    ├── pplx_decider_frontier_300.json      # Perplexity Decider V1.3 (27B & Flash 4B) scores & distillation signal CV
    ├── tinyvir_sc_v1_1_0_comparison.{csv,json} # TinyVir-Sc-v1.1.0 (Lingbow 49K) vs v1.0.0 head-to-head CIs
    ├── frontier_system1_vs_system2.{csv,json} # System 1 vs OpenRouter S2 + Perplexity Decider + Skywork RMs + TinyJev-4B
    ├── frontier_300_pairs.csv              # Stratified 300-pair frontier sample metadata
    ├── compression_ratio.json              # Raw MP4 -> Parquet -> Scripts -> BGE -> Shards storage ratios
    ├── human_blind_test_100pairs.csv       # Strictly blind 100-pair human test (no labels/metrics)
    ├── human_blind_test_key.json           # Answer key + System 1 predictions for blind test
    └── prospective_log.csv                 # Clean header-only log ready for live pre-publish freezes
```

## Quickstart CLI Usage

```bash
# 1. Score & A/B-rank draft scripts using the Goodhart-hardened Pareto v2 ensemble
python3 scripts/ab_score.py --remote dell --hardened --texts \
  "Stop paying twenty dollars a month for AI when your laptop runs this locally." \
  "Hey guys today I wanted to share a quick update about software tools."

# 2. Freeze a pre-publish prediction & log live outcomes later
python3 scripts/prospective_log.py freeze --title "My Short" --file script.txt --channel cedric-joel
python3 scripts/prospective_log.py log-outcome --prediction-id P... --video-id YT_ID --views 2450 --avg-view-pct 74.2

# 3. Run the 100-pair blind human test
python3 scripts/human_blind_eval.py --limit 25
```
