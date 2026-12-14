# TinyVir Technical Benchmarks & Research Notes

Detailed metrics, 1,000-replicate cluster-bootstrapped confidence intervals, calibration tables, Phase 2 multimodal ablations, confounder audits, Goodhart hardening experiments, and reproduction scripts for **TinyVir (`TinyVir-Sc-v1.0.0`, `TinyVir-Sc-v1.1.0`, `TinyVir-MM-Fast`, `TinyVir-MM-v1.0.0`)**.

- **Architecture & exact parameter counts:**
  - `TinyVir-Sc-v1.0.0` / `v1.1.0`: **`115.83M`** neural params (`82.12M` `distilroberta-base` + `0.21M` multi-head ranker + `33.36M` `bge-small-en-v1.5` + `0.14M` BGE-MLP) + 5-head LightGBM GBDTs.
  - `TinyVir-MM-Fast` (Row 11): **`209,527,636` (`209.53M`)** neural params = `33,360,000` (`bge-small`) + `82,326,533` (`distilroberta-base` ranker) + `142,341` (Phase-1 BGE-MLP) + `92,884,224` (`google/siglip2-base-patch16-224` vision tower) + `814,538` Phase-2 fusion & pure-MM MLPs (`461,669` + `352,869`), paired with 5-head LightGBM + LambdaRank over `[script + 27 audio + 28 editing/motion + 64+32 SVD SigLIP2 + 6 visual dynamics]`.
  - `Gemma-4-E2B-MM` (Row 12): **`5,128,921,573` (`5.13B`)** total params (`5,104,297,504` base `google/gemma-4-E2B` + `24,158,208` LoRA `r=16` adapters across 205 target modules + `465,861` 5-head projection MLP = **`24,624,069` (`24.62M`)** trainable params), natively ingesting 4 keyframes (`224x224`) + 10s 16kHz audio clip + transcript prompt fused with standardized audio/editing/script features.
  - `TinyVir-MM-v1.0.0` (Row 12b): Calibrated `val`-fit convex ensemble combining `TinyVir-MM-Fast` (`0.862322` S1 / `0.962572` Temporal) + `Gemma-4-E2B-MM` (`0.137667` S1 / `0.037427` Temporal) + `TinyVir-Sc-v1.0.0` (`1.1e-5` S1 / `1e-6` Temporal), total combined loaded weights = `5.34B`.
- Regenerate all 4 figures via `python3 src/plot_benchmarks.py`.
- Executed benchmark notebook: [`experiments/01_virality_benchmarks.ipynb`](../experiments/01_virality_benchmarks.ipynb).

---

## Phase 2 Multimodal Results (With 95% Creator-Cluster CIs)

All Phase 2 evaluations enforce strict zero-leakage protocols:
- **Split 1 (`20K`, `434` creators):** Imputers, `StandardScaler`s, `TruncatedSVD` projections (`64d` mean + `32d` hook), LightGBM models, neural rankers/MLPs, convex ensemble weights, and Platt temperatures are fit strictly on `split == 'train'` / `'val'`.
- **Split 2 Temporal (`20K`, `611` creators from `2025-08-04` onward):** Completely separate models trained strictly on `temporal_scripts[temporal_split == 'train']` and tuned on `temporal_val`.

| Model | Split 1 Overall [95% CI] | Split 1 Same-Topic | Within-Creator (Pair / Macro) | Split 2 Temporal [95% CI] | Frontier 300 [95% CI] | Brier / ECE (S1) | Spearman $\rho$ (S1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TinyVir-MM-v1.0.0`** *(Row 12b Ens.)* | **0.7842** [0.7506, 0.8128] | **0.7757** [0.7372, 0.8074] | 0.6999 / 0.6788 | **0.7692** [0.7367, 0.7960] | **0.8267** [0.7422, 0.8887] | **0.1482 / 0.0185** | **0.6178** [0.5566, 0.6634] |
| **`TinyVir-MM-Fast`** *(Row 11, 209.5M)* | **0.7820** [0.7489, 0.8097] | **0.7732** [0.7348, 0.8054] | **0.7025** / **0.7096** | **0.7687** [0.7372, 0.7956] | **0.8267** [0.7415, 0.8930] | 0.1503 / 0.0201 | 0.6147 [0.5546, 0.6617] |
| **`Gemma-4-E2B-MM`** *(Row 12, LoRA)* | 0.7405 [0.7001, 0.7718] | 0.7200 [0.6800, 0.7556] | 0.6679 / 0.6168 | 0.6610 [0.6269, 0.6913] | 0.7900 [0.6954, 0.8646] | 0.1762 / **0.0172** | 0.5273 [0.4469, 0.5795] |
| **`TinyVir-Sc-v1.0.0`** *(Row 7 Script)* | 0.7032 [0.6645, 0.7390] | 0.6916 [0.6514, 0.7306] | 0.6332 / 0.6467 | 0.6791 [0.6439, 0.7132] | 0.7333 [0.6415, 0.8238] | 0.1939 / 0.0191 | 0.4683 [0.3966, 0.5284] |
| *Standalone `SigLIP2` Visual Only* | 0.7787 [0.7415, 0.8072] | 0.7687 [0.7227, 0.8034] | 0.7381 / 0.5900 | 0.7146 [0.6795, 0.7484] | 0.7700 [0.6814, 0.8434] | 0.1527 / 0.0176 | 0.5914 [0.5208, 0.6397] |
| *Standalone Editing/Motion (28 feat.)* | 0.6683 [0.6295, 0.7087] | 0.6634 [0.6187, 0.7068] | 0.5265 / 0.4266 | 0.6426 [0.5990, 0.6823] | 0.7000 [0.5928, 0.7852] | 0.2115 / 0.0386 | 0.3549 [0.2654, 0.4344] |
| *Standalone Audio Pacing (27 feat.)* | 0.5920 [0.5454, 0.6322] | 0.5730 [0.5159, 0.6193] | 0.5554 / 0.5615 | 0.6127 [0.5726, 0.6518] | 0.6267 [0.5121, 0.7188] | 0.2425 / 0.0546 | 0.2133 [0.1073, 0.2888] |

### Cumulative Modality Ablation Ladder (Rows 0–12b, All Measured)

Full table in [`experiments/modality_ablations.csv`](../experiments/modality_ablations.csv):

| Row | Ablation | S1 Overall | S1 Same-Topic | S2 Temporal | Spearman $\rho$ | Brier | ECE | $\Delta$ vs Prev | $\Delta$ vs BGE+LGBM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | Random Coin Flip | 0.5000 | 0.5000 | 0.5000 | 0.0000 | 0.2500 | 0.0000 | — | — |
| `1` | Word-Count Ridge Heuristic | 0.5121 | 0.5186 | 0.5244 | 0.0183 | 0.2499 | 0.0038 | +1.21 pp | — |
| `2` | Naive Raw-View Regression | 0.5612 | 0.5438 | 0.4817 | 0.1525 | 0.2498 | 0.0603 | +4.91 pp | — |
| `3` | Script Structural Only (37 feat.) | 0.5880 | 0.5776 | 0.5780 | 0.2213 | 0.2380 | 0.0223 | +2.69 pp | — |
| `4` | Frozen BGE-small + LGBM | 0.6813 | 0.6602 | 0.6599 | 0.4255 | 0.2031 | 0.0165 | +9.33 pp | 0.00 pp |
| `5` | Frozen BGE + Pairwise MLP | 0.6409 | 0.6303 | 0.6037 | 0.3300 | 0.2230 | 0.0103 | -4.04 pp | -4.04 pp |
| `6` | Fine-Tuned `distilroberta-base` | 0.6755 | 0.6691 | 0.6594 | 0.4121 | 0.2087 | 0.0273 | +3.46 pp | -0.58 pp |
| `7` | `TinyVir-Sc-v1.0.0` Calibrated Ens. | 0.7032 | 0.6916 | 0.6791 | 0.4683 | 0.1939 | 0.0191 | +2.77 pp | +2.19 pp |
| `8` | + On-Screen Sticker Text (OCR) | 0.6967 | 0.6781 | 0.6633 | 0.4521 | 0.1959 | 0.0101 | -0.65 pp | +1.55 pp |
| `8b` | Goodhart Hardened v2 (Pareto) | 0.6906 | 0.6721 | 0.6432 | 0.4496 | 0.2006 | 0.0381 | -1.26 pp | +0.94 pp |
| `9` | + Audio Pacing & Prosody (27 feat.) | 0.6964 | 0.6819 | 0.6849 | 0.4642 | 0.1975 | 0.0416 | -0.68 pp | +1.51 pp |
| `10` | + Editing, Cuts & Motion (28 feat.) | 0.7295 | 0.7197 | 0.7298 | 0.5186 | 0.1797 | 0.0359 | **+3.32 pp** | +4.83 pp |
| `11` | **`TinyVir-MM-Fast`** (+ SigLIP2) | 0.7820 | 0.7732 | 0.7687 | 0.6147 | 0.1503 | 0.0201 | **+5.25 pp** | **+10.07 pp** |
| `12` | `Gemma-4-E2B-MM` (Native LoRA) | 0.7405 | 0.7200 | 0.6610 | 0.5273 | 0.1762 | **0.0172** | -4.15 pp | +5.93 pp |
| `12b` | **`TinyVir-MM-v1.0.0`** (Calibrated Ens.) | **0.7842** | **0.7757** | **0.7692** | **0.6178** | **0.1482** | 0.0185 | **+4.37 pp** | **+10.30 pp** |

### Phase 2 Frontier Gains, Failure Recovery & Compression

- **Frontier 300 Paired Delta CIs (`300` pairs, `262` creators):**
  - `TinyVir-MM-v1.0.0` reaches **82.67%** [74.22%, 88.87%] overall and **83.33%** [70.80%, 92.47%] same-topic (`Brier=0.1258`, `ECE=0.0622`), leading:
    - `TinyVir-Sc-v1.0.0` by **+9.33 pp** [**+0.61, +18.33**]
    - `pplx-decider-flash-v1.3:free` (4B) by **+22.67 pp** [**+9.31, +36.25**]
    - `nemotron-3.5-super-vl` by **+26.33 pp** [**+13.15, +40.63**]
  - `TinyVir-MM-Fast` matches **82.67%** [74.15%, 89.30%] at **644.05 ms/pair** (B1) / **672.80 ms/pair** (B8) on GTX 1050 Ti (`$0.02013` elec / `$0.626` cloud T4 equiv per 10K pairs; **1.92 ms/eval** when features are cached).
  - `Gemma-4-E2B-MM` reaches **79.00%** [69.54%, 86.46%] (`78.67%` same-topic) at **674.71 ms/pair** (B1) / **563.23 ms/pair** (B4) on NVIDIA L4 (`$0.02024` elec / `$1.499` L4 per 10K pairs).
- **Phase-1 Top-20 Confident Failure Audit ([`experiments/phase2_failure_recovery.csv`](../experiments/phase2_failure_recovery.csv)):**
  - Across the 20 most extreme Phase-1 misclassifications (`p1_sc_v1_prob` ~ `0.03–0.05` or `0.95–0.97`, including `15` tagged `visual_or_audio_carried`), **0 / 20** crossed the `0.50` decision boundary (`0 / 15` on `visual_or_audio_carried`), though **`Gemma-4-E2B-MM` reduced prediction error toward ground truth on 13 / 15 (86.7%)** of those pairs (mean error `0.9580 -> 0.8830`, e.g., Rank 1 `0.9696 -> 0.7637`, Rank 17 `0.0470 -> 0.3171`) and `MM-Fast` / `MM-v1.0.0` improved on **7 / 15 (46.7%)**. Across the full 20,000-pair Split-1 test set, total errors drop from **29.69%** (`TinyVir-Sc-v1.0.0`) to **21.58%** (`TinyVir-MM-v1.0.0`) — an **8.11 pp** absolute (**27.3% relative**) error reduction.
- **Storage Compression ([`experiments/compression_ratio.json`](../experiments/compression_ratio.json)):**
  - Filtered 6,412 Shofo MP4s (`115.75 hours` = **`48.56 GB`**) compress to **`19.28 MB`** (`20,212,824` bytes) of Phase-2 compact multimodal features (`audio_features.parquet` + `editing_motion_features.parquet` + `siglip2_embeddings.npz`) — a **`2,579.38x`** reduction vs raw video (`14,040.94x` for scripts parquet alone).

---

## Key Phase 1 Results (With 95% Cluster-Bootstrapped CIs)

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

### Detailed Notes & Audits

- **Within-Creator Creator-Macro vs. Pair-Weighted Note (`61` unseen creators):** Creator `espn` contributes `1,934 / 2,249` (**86.0%**) within-creator pairs (top-3 `espn`, `shadyhoopcuts`, `aliviadonai` = **94.9%**), which pulls pair-weighted creator-bootstrap lower bounds downward whenever `espn` is omitted or down-weighted. Equal-weight **creator-macro-averaged** accuracy (`1/61` per creator) removes this skew and produces symmetric CIs: `baseline_naive_raw_views_lgbm` = **0.5570** [0.4500, 0.6650], `model_pairwise_transformer` = **0.6147** [0.5029, 0.7260], `model_calibrated_ensemble` = **0.6467** [0.5355, 0.7572], `fix_c_pareto_hardened` = **0.6792** [0.5723, 0.7856], `model_rate_normalized_lgbm` = **0.6998** [0.5969, 0.8029], and **`TinyVir-MM-Fast`** = **0.7096** [0.6106, 0.8072].
- **Phase 1 Frontier Gains (`n=300`):**
  - **vs. OpenRouter Generative Judges:** System 1 (`TinyVir-Sc-v1.0.0`) outperforms `nemotron-3-ultra-550b` by **+20.33 pp** [**+5.40, +36.13**] and `nemotron-3.5-super-vl` by **+17.00 pp** [**+1.74, +34.26**] while running at **67.13 ms/pair** (batch=1) / **111.26 ms/pair** (batch=32): **229.9x / 165.0x faster** (batch=1) and **102.9x / 75.1x cheaper** than paid API cloud pricing (**3,200x / 2,335x** cheaper on local electricity). *(Batch=32 is slower per pair than Batch=1 because dynamic padding stretches sequences from **163.4** mean tokens at `B=1` to **320.0** padded tokens at `B=32`, multiplying quadratic $O(L^2)$ attention FLOPs by **2.94x** while FP32 compute without Tensor Cores on the 4 GB GTX 1050 Ti already saturates.)*
  - **vs. Open-Weight Frontier Decision/Reward Models:**
    - `perplexity/pplx-decider-v1.3:free` (27B Qwen3.8, Apache 2.0): **57.33%** [45.22%, 67.79%] at **448.8 ms/pair** — System 1 leads by **+16.00 pp** [**+1.48, +32.14**] and runs **6.69x** faster (B1) / **4.03x** (B32).
    - `perplexity/pplx-decider-flash-v1.3:free` (4B Qwen3.5 distilled, Apache 2.0): **60.00%** [49.41%, 69.69%] (**63.33%** same-topic) at **405.2 ms/pair** — System 1 leads by **+13.33 pp** [**-1.27, +28.67**] and runs **6.04x** faster (B1) / **3.64x** (B32). *(Creator-grouped 5-fold CV distillation check: zero-shot `pplx-decider-v1.3` only agrees **52.0%** with System 1 ($\rho = +0.0246$) and blending shifts OOF accuracy `73.33% -> 72.33%` (`-1.00 pp`, though ECE improves `0.0599 -> 0.0378`). Directly fine-tuning Apache-2.0 `pplx-decider-flash-v1.3` (4B) on ground-truth labels dominates zero-shot distillation.)*
    - `Skywork-Reward-V2`: System 1 beats `Skywork-Reward-V2-Qwen3-4B` (NF4) by **+28.33 pp** [**+13.56, +41.41**] (**37.41x** faster & cheaper at B1: `67.13 ms` vs `2,511.0 ms/pair`), `Skywork-Reward-V2-Qwen3-0.6B` (FP16) by **+32.67 pp** [**+17.68, +45.65**] (**4.97x** faster & cheaper), and `Skywork-Reward-V2-Llama-3.2-1B` (FP16) by **+35.33 pp** [**+21.14, +47.83**] (**7.76x** faster & cheaper). General RLHF preference models score below 50% here because helpfulness/assistant rewards do not transfer to organic audience retention/engagement rates.
- **Apples-to-Apples Local Speed/Cost (`n=150` vs `TinyJev-4B`):** Batch=1 speedup **96.42x** matches Batch=1 electricity ratio **96.41x** (`\$0.20226 / \$0.00210`); Batch=32 speedup **58.17x** matches Batch=32 electricity ratio **58.17x** (`\$0.20226 / \$0.00348`).
- **Goodhart Clickbait Fix ([`experiments/goodhart_fix_ablation.csv`](../experiments/goodhart_fix_ablation.csv)):** `fix_c_pareto_hardened` (canonicalized text + 33 features + 75/25 safety blend) cuts ALL-CAPS spam fooled rate from **85%** (original) and **65%** (held-out unseen spam) down to **0% / 0%**, raises filler-intro rejection from **65% to 95%**, and keeps clean test accuracy at **69.06%** (**-1.26 pp**).
- **YouTube Transfer (`Splits 3 & 4`):** Zero-shot engagement rate transfers on 211 Cross-Niche Shorts (`comment_rate` $\rho = +0.2911$ [+0.1574, +0.4238], `like_rate` $\rho = +0.2396$ [+0.0879, +0.3734]); 5-fold CV Ridge on 89 scripted YouTube videos hits **0.5794** [0.5106, 0.6471] within-channel pairwise accuracy ($\rho = +0.2769$ on `outlier_x`, $+0.3273$ on `views`; tuned CV **0.6151**).

---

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

---

## Training Your Own Weights

Pre-trained checkpoints are excluded from git to keep the repository lightweight and respect upstream dataset licenses (`Shofo` custom terms, `Lingbow` CC-BY-NC-4.0). To build datasets and train `TinyVir-Sc-v1.0.0` locally:

```bash
# 1. Build clean English script dataset + 200K/20K/20K creator-disjoint pairs
python3 src/build_tiktok_dataset.py
python3 src/build_temporal_and_ablation_splits.py

# 2. Train Model A (LightGBM 5-head + LambdaRank + BGE-MLP) and Model B (distilroberta-base pairwise ranker)
python3 src/train_baseline_lgbm.py
python3 src/train_neural_ranker.py

# 3. Apply Goodhart clickbait hardening (canonicalized text + 33 features)
python3 src/eval_goodhart_fix.py
```

For `TinyVir-Sc-v1.1.0` (`lingbow/tiktok-video-engagement-200k`):

```bash
python3 src/build_lingbow_dataset.py
python3 src/train_tinyvir_sc_v1_1.py
python3 src/finalize_v1_1_ensemble.py
```

For Phase 2 Multimodal (`TinyVir-MM-Fast` and `TinyVir-MM-v1.0.0` via `google/gemma-4-E2B`):

```bash
# 1. Stream-extract audio (27), editing/motion (28), SigLIP2 embeddings, and 4-keyframe + 10s-audio shards
python3 src/extract_multimodal_features.py

# 2. Train Rows 9, 10, 11 (TinyVir-MM-Fast) & standalone modality towers (Split 1 + Split 2 Temporal)
python3 src/train_phase2_ablations.py

# 3. Train Row 12 native multimodal LoRA ranker (google/gemma-4-E2B on L4/A100) + TinyVir-MM-v1.0.0 ensemble
python3 src/colab_train_gemma4_mm.py --run_temporal

# 4. Run 1,000-rep creator-cluster bootstrap CIs, failure recovery audit, and latency/cost benchmarks
python3 src/eval_phase2_multimodal.py --stage mm_fast_bench
python3 src/eval_phase2_multimodal.py --stage full --B 1000
```

---

## Repository Layout

```text
tinyvir/
├── docs/
│   └── BENCHMARKS.md                       # Full tables, 95% CIs, audits & training guide
├── scripts/
│   ├── ab_score.py                         # Score & A/B-rank 2-100 draft scripts (`--hardened`)
│   ├── mm_score.py                         # Score & A/B-rank 2+ local .mp4 videos (`TinyVir-MM-Fast`)
│   ├── prospective_log.py                  # Freeze SHA-256 predictions pre-publish & log live outcomes
│   └── human_blind_eval.py                 # Blind 100-pair Human vs System 1 evaluation CLI
├── src/
│   ├── common.py                           # Head names, composite weights, Bradley-Terry + SmoothL1 loss
│   ├── features.py                         # 37 text features + canonicalize_script_text + 33 hardened features
│   ├── build_tiktok_dataset.py             # Filtered 6,412 EN scripts + 200K/20K/20K creator-disjoint pairs
│   ├── build_temporal_and_ablation_splits.py # Strict forward-in-time + within-creator + sticker_text splits
│   ├── export_my_youtube.py                # YouTube Data/Analytics + local script merge (89 scripted)
│   ├── build_yt_cross_niche.py             # 211 Cross-Niche spoken EN YouTube Shorts across 16 niches
│   ├── train_baseline_lgbm.py              # Model A: 5-head LightGBM + LambdaRank + BGE-MLP
│   ├── train_neural_ranker.py              # Model B: FP32 distilroberta-base pairwise ranker + val ensemble fit
│   ├── eval_confounder_and_calibration.py  # Suite 1: 7 models x 4 benchmarks + temporal zero-leak + calibration
│   ├── eval_ablations_and_failures.py      # Suite 2: Phase 1 ablations + Top-20 failures + Goodhart stress test
│   ├── eval_frontier_s1_vs_s2.py           # Suite 3: Local TinyJev-4B frontier + 100-pair blind human kit
│   ├── eval_openrouter_frontier.py         # Suite 3b: 300-pair OpenRouter Frontier System-2 + cost analysis
│   ├── eval_pplx_decider_frontier.py       # Suite 3d: Perplexity Decider V1.3 (27B & Flash 4B) + distillation CV
│   ├── eval_decision_models.py             # Suite 3c: Batch=32 padding diagnostic + Skywork-Reward-V2 benchmark
│   ├── build_lingbow_dataset.py            # Lingbow 49K adapter (exact day-14, follower-normalized, Shofo-deduped)
│   ├── train_tinyvir_sc_v1_1.py            # Model A trainer for TinyVir-Sc-v1.1.0
│   ├── colab_train_v1_1_transformer.py     # Colab T4/L4 AMP trainer for distilroberta-base (80K-200K pairs)
│   ├── finalize_v1_1_ensemble.py           # Fit convex ensemble weights & Platt temperature on Lingbow val
│   ├── eval_tinyvir_v1_1_vs_v1_0.py        # Head-to-head cluster-CI benchmark (v1.1.0 vs v1.0.0)
│   ├── eval_goodhart_fix.py                # Goodhart before/after Pareto defense (fix_a, fix_b, fix_c)
│   ├── eval_cluster_bootstrap.py           # 1,000-replicate creator/channel/video cluster-bootstrapped 95% CIs
│   ├── extract_multimodal_features.py      # Phase 2 streaming audio, editing/motion, SigLIP2 & Gemma-4 shards
│   ├── train_phase2_ablations.py           # Phase 2 Rows 9-11 (TinyVir-MM-Fast) & standalone modality trainers
│   ├── colab_train_gemma4_mm.py            # Phase 2 Row 12 google/gemma-4-E2B native multimodal LoRA trainer
│   ├── eval_phase2_multimodal.py           # Phase 2 1,000-rep CIs, failure recovery & latency/cost verifier
│   ├── plot_benchmarks.py                  # Regenerate all 4 benchmark figures in reports/figures/
│   └── build_and_run_notebook.py           # Builds, executes, and nbformat-validates benchmark notebook
└── experiments/
    ├── 01_virality_benchmarks.ipynb        # Executed & validated summary notebook
    ├── modality_ablations.{csv,json}       # Full Rows 0-12b ablation ladder (all MEASURED)
    ├── phase2_multimodal_summary.{csv,json}# Phase 2 1,000-rep creator-cluster 95% CIs across all splits
    ├── phase2_ablations_summary.json       # Phase 2 standalone modality & Rows 9-11 ensemble weights
    ├── phase2_failure_recovery.{csv,json}  # Top-20 Phase-1 outlier audit + Top-10 new MM failures
    ├── ab_hook_stress_test.{csv,json}      # 20 scripts x 4 perturbations (80 pairs) Goodhart stress test
    ├── calibration_reliability.{csv,json}  # Pre/post calibration Brier, ECE, and 10-bin reliability tables
    ├── cluster_bootstrap_ci.{csv,json}     # Phase 1 cluster-bootstrapped 95% CIs across all benchmarks
    ├── confident_failures.{csv,json}       # Phase 1 Top-20 highest-confidence errors with structured tags
    ├── confounder_control.{csv,json}       # Split 1 & Split 2 metrics across all 7 Phase 1 models
    ├── decision_models_frontier_300.json   # Skywork-Reward-V2 (0.6B/1B/4B) raw scores & B=32 padding diagnostic
    ├── pplx_decider_frontier_300.json      # Perplexity Decider V1.3 (27B & Flash 4B) scores & distillation CV
    ├── tinyvir_sc_v1_1_0_comparison.{csv,json} # TinyVir-Sc-v1.1.0 (Lingbow 49K) vs v1.0.0 head-to-head CIs
    ├── frontier_system1_vs_system2.{csv,json} # Phase 1 & Phase 2 vs OpenRouter S2 + Perplexity + Skywork RMs
    ├── frontier_300_pairs.csv              # Stratified 300-pair frontier sample metadata
    ├── compression_ratio.json              # Raw MP4 -> Parquet -> Phase 2 compact features storage ratios
    ├── human_blind_test_100pairs.csv       # Strictly blind 100-pair human test (no labels/metrics)
    ├── human_blind_test_key.json           # Answer key + System 1 predictions for blind test
    └── prospective_log.csv                 # Clean header-only log ready for live pre-publish freezes
```
