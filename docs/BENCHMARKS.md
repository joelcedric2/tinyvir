# TinyVir Technical Benchmarks, Fairness Disclosures & Audit Record

Full quantitative results, 1,000-replicate creator-cluster 95% confidence intervals, Phase 2 multimodal ablations, latency breakdowns, calibration comparisons, and independent audit disclosures for **TinyVir**:

- **`TinyVir-Sc` (`Sc` = Script-Only):** `TinyVir-Sc-v1.0.0` & `TinyVir-Sc-v1.1.0` — spoken script text only (before filming).
- **`TinyVir-MM` (`MM` = Multimodal):** `TinyVir-MM-Fast` & `TinyVir-MM-v1.0.0` — spoken script + audio pacing + cuts/motion + visual keyframes (finished videos).

For plain-English usage instructions, start with [`README.md`](../README.md). To rebuild datasets or train checkpoints yourself, see [`docs/REPRODUCE.md`](REPRODUCE.md).

---

## Plain-English Metric Glossary

- **Pairwise Accuracy (`50%` = random coin flip):** Out of two unseen scripts or videos, how often the model correctly predicts which one earns higher engagement.
- **Spearman Rank Correlation ($\rho$, `-1` to `+1`):** How accurately the model ranks an entire batch from weakest to strongest (`0` = random order, `1` = perfect order).
- **Calibration Error (`Brier` / `ECE`, `0` = perfect):** Whether confidence probabilities match reality — when a model says "70% chance A beats B", A should actually win ~70% of the time.
- **95% Creator-Cluster Confidence Interval (`[low, high]`):** Uncertainty bounds computed by resampling whole creators (`1,000` replicates) instead of treating correlated pairs from one prolific account as independent samples.

---

## Independent Audit Disclosures (Please Read Before Comparing Numbers)

Two read-only verification audits checked data leakage, checkpoint reproducibility, and comparison fairness across every script and result file:

1. **Data Leakage & Checkpoint Reproducibility Audit (`PASS`):** Zero creator or `video_id` overlap exists across `tiktok_scripts` (`6,412`), `temporal_scripts` (`6,044`, strict chronological cutoffs `2025-04-10` / `2025-08-04`), or `lingbow_scripts` (`48,927`). Imputers, scalers, and `TruncatedSVD` (`64+32`) fit strictly on `train`; ensemble weights and Platt scaling fit strictly on `val`. Confounder correlations vs. target on test (`word_count`, `duration_ms`, `aspect_ratio`) are all null (`|r| <= 0.028`, $p \ge 0.48$). CPU re-inference on random test rows reproduced stored `.npz` predictions within `0.0` (LightGBM) to `8.2e-7` (PyTorch). *(Minor note: 2 identical viral-skit transcript strings and `2.65%` near-duplicates `>0.95` cosine sim appear in both `train` and `test` of Shofo.)*
2. **Comparison Fairness Disclosures (Addressed Explicitly Throughout This Document):**
   - **Multimodal vs. Text-Only Separation:** `TinyVir-MM-Fast` and `TinyVir-MM-v1.0.0` watch video keyframes and hear audio; every external Frontier 300 baseline received **script text only** (even `nvidia/nemotron-3.5-super-vl` only received `1,300`-character truncated transcripts in `src/eval_openrouter_frontier.py`). Only `TinyVir-Sc` models are apples-to-apples text baselines on Frontier 300, where `TinyVir-Sc-v1.0.0` (`73.3%`) vs. `pplx-decider-flash-v1.3:free` (`60.0%`) has an overlapping 95% CI (`+13.33 pp [-1.27, +28.67]`).
   - **In-Domain vs. Zero-Shot Framing:** `TinyVir-Sc-v1.0.0` and `TinyVir-MM-*` are trained in-domain on Shofo TikTok's custom engagement formula (`0.35 comment + 0.25 share + 0.15 save + 0.15 reach + 0.10 like`, creator-normalized within duration buckets), whereas external baselines are zero-shot. Testing `TinyVir-Sc-v1.1.0` (trained on Lingbow 49K) **zero-shot** on Frontier 300 lowers accuracy from `73.3%` to **`68.0%`** (`59.92%` on Lingbow's 20K test set).
   - **End-to-End vs. Neural-Only Latency:** `644 ms/pair` for `TinyVir-MM-Fast` times GPU/CPU neural & GBDT inference on pre-decoded frames and cached tabular tensors (`src/eval_phase2_multimodal.py`); raw `.mp4` decoding + audio/motion extraction adds **`3.85 s/pair`** on Dell CPU (`~4.49 s/pair` warm end-to-end). `MM-v1.0.0`'s `1,319 ms/pair` neural time sums GTX 1050 Ti + Colab L4 times across two GPUs.
   - **Calibration Asymmetry:** TinyVir applies `val`-fit Platt scaling; `Skywork-Reward-V2` table ECE/Brier (`0.43–0.51`) reflects unscaled raw `sigmoid(r_a - r_b)` logits (whereas oracle post-temperature ECE logged in `src/eval_decision_models.py` was `0.050–0.120`), and OpenRouter / `TinyJev-4B` used uncalibrated verbalized confidences.
   - **YouTube Zero-Shot Performance:** `TinyVir-Sc-v1.0.0` scored **`48.03%`** zero-shot on Cedric's 89 YouTube videos (`57.94%` only after in-domain 5-fold CV) and **`49.90%`** on cross-niche YouTube Shorts `outlier_x` (only rate heads transferred zero-shot).
   - **Creator Concentration:** In `frontier_300_pairs.parquet`, `espn` appears in `62/300` pairs (`20.7%`, raising `MM-Fast` overall accuracy by `+1.58 pp`, `88.71%` on `espn` vs. `81.09%` non-`espn`); creator-cluster resampling groups all 62 pairs under 1 cluster (`n_clusters = 262`).

---

## Architecture & Exact Parameter Counts

- **`TinyVir-Sc-v1.0.0` / `v1.1.0`:** **`115.83M`** neural weights (`82.12M` `distilroberta-base` + `0.21M` multi-head ranker + `33.36M` `bge-small-en-v1.5` + `0.14M` BGE-MLP) + 5-head LightGBM GBDTs (GBDT leaf/tree counts excluded from neural param totals).
- **`TinyVir-MM-Fast` (Row 11):** **`209,527,636` (`209.53M`)** neural weights = `33.36M` (`bge-small`) + `82.33M` (`distilroberta-base` ranker) + `0.14M` (BGE-MLP) + `92.88M` (`google/siglip2-base-patch16-224` vision tower) + `0.81M` fusion/pure-MM MLPs, paired with 5-head LightGBM + LambdaRank over `[script + 27 audio + 28 editing/motion + 64+32 SVD SigLIP2 + 6 visual dynamics]`.
- **`Gemma-4-E2B-MM` (Row 12):** **`5,128,921,573` (`5.13B`)** total weights (`5.10B` base `google/gemma-4-E2B` + `24.16M` LoRA `r=16` adapters + `0.47M` 5-head projection = **`24.62M`** trainable), ingesting 4 keyframes (`224x224`) + 10s 16kHz audio clip + transcript prompt + standardized tabular features.
- **`TinyVir-MM-v1.0.0` (Row 12b):** Calibrated `val`-fit convex ensemble combining `TinyVir-MM-Fast` (`0.8623` S1 / `0.9626` Temporal) + `Gemma-4-E2B-MM` (`0.1377` S1 / `0.0374` Temporal) + `TinyVir-Sc-v1.0.0` (`1.1e-5` S1 / `1e-6` Temporal) = `5.34B` combined loaded weights.

---

## Phase 2 Multimodal Results (In-Domain & Temporal Zero-Leak, Same Shofo Videos)

- **Split 1 (`20K`, `434` unseen creators):** All preprocessing, SVD (`64d` mean + `32d` hook), LightGBM/MLP/LoRA weights, ensemble blends, and Platt calibration fit strictly on `train`/`val`.
- **Split 2 Temporal (`20K`, `611` creators from `2025-08-04` onward):** Separate models trained strictly on `temporal_split == 'train'` (`2020-02-04` to `2025-04-10`) and tuned on `temporal_val`.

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

---

## Latency Breakdown (End-to-End vs. Neural-Only) & Storage Compression

| Pipeline | Hardware Measured | Decode + Extract / Pair | Neural / API Pass / Pair | Total Warm / Pair | Cost per 10K Pairs (Elec / Cloud) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`TinyVir-Sc-v1.0.0`** | GTX 1050 Ti (B1) | `0 ms` (text input) | `67.1 ms` | **`67.1 ms`** | `$0.0021` / `$0.065` (T4) |
| **`TinyVir-MM-Fast`** | GTX 1050 Ti GPU + Dell CPU | **`3,850 ms`** (`0.43s` aud + `3.42s` vis)* | `644.1 ms` (`3.8 ms` if features cached) | **`~4.49 s`** | `$0.0201` / `$0.626` (T4, neural) |
| **`Gemma-4-E2B-MM`** | Colab L4 (B1 / B4) | `~3.85 s` (4 keyframes + 10s audio) | `674.7 ms` (B1) / `563.2 ms` (B4) | `~4.52 s` | `$0.0202` / `$1.499` (L4, neural) |
| **`TinyVir-MM-v1.0.0`** | Dual-GPU (`1050 Ti` + `L4`) | `~3.85 s` (shared decode) | `1,318.8 ms` *(summed across 2 GPUs)* | `~5.17 s` | `$0.0404` / `$2.125` (T4+L4, neural) |

*\*CPU decode + extraction timed directly on two real held-out Shofo `.mp4` test clips on Dell (`57.9s` clip: `0.236s` audio + `2.019s` visual = `2.255s`; `24.2s` clip: `0.195s` audio + `1.399s` visual = `1.595s`; mean `1.925 s/video` = `3.850 s/pair`). `batch=32` on `TinyVir-Sc-v1.0.0` runs slower per pair (`111.3 ms`) than `batch=1` (`67.1 ms`) because dynamic padding stretches mean sequence length from `163.4` to `320.0` tokens (`2.94x` attention FLOPs) on FP32 GTX 1050 Ti without Tensor Cores.*

- **Storage compression ([`experiments/compression_ratio.json`](../experiments/compression_ratio.json)):** Filtered 6,412 Shofo MP4s (`115.75 hours` = **`48.56 GB`**) compress to **`19.28 MB`** (`20,212,824` bytes) of Phase-2 compact multimodal features (`audio_features.parquet` + `editing_motion_features.parquet` + `siglip2_embeddings.npz`) — a **`2,579.38x`** reduction vs. raw video (`14,040.94x` for scripts parquet alone).

---

## Script-Only Benchmarks vs. External Frontier & Decision Models

### Frontier 300 (`300` pairs, `262` creators) — Strict Text-Only Apples-to-Apples Subset

All external models below were evaluated **zero-shot** on the exact same 300 unseen creator pairs using script text only; `TinyVir-Sc-v1.0.0` is **in-domain** on Shofo, whereas `TinyVir-Sc-v1.1.0` is **zero-shot OOD** from Lingbow 49K:

| Model | Framing & Size | Pairwise Acc [95% CI] | Same Topic [95% CI] | Brier | Raw ECE *(Post-Temp)* | Paired Diff vs `Sc-v1.0.0` [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TinyVir-Sc-v1.0.0`** | In-domain (`115.8M`) | **0.7333** [0.6415, 0.8238] | **0.7200** [0.5895, 0.8347] | **0.1753** | **0.0599** *(Platt)* | baseline |
| **`TinyVir-Sc-v1.1.0`** | Zero-shot OOD (`115.8M`) | **0.6800** [0.5824, 0.7695] | — | 0.2168 | 0.1044 *(Platt)* | `-5.33 pp` [-17.55, +6.72] |
| `pplx-decider-flash-v1.3:free` | Zero-shot (`4B`) | 0.6000 [0.4941, 0.6969] | 0.6333 [0.4966, 0.7592] | 0.3003 | 0.2245 *(raw)* | `+13.33 pp` [-1.27, +28.67] |
| `pplx-decider-v1.3:free` | Zero-shot (`27B`) | 0.5733 [0.4522, 0.6779] | 0.5867 [0.4246, 0.7190] | 0.3044 | 0.2155 *(raw)* | `+16.00 pp` [+1.48, +32.14] |
| `nemotron-3.5-super-vl` | Zero-shot, **text-only input** | 0.5633 [0.4485, 0.6667] | — | 0.3411 | 0.3004 *(verbal)* | `+17.00 pp` [+1.74, +34.26] |
| `nemotron-3-ultra-550b` | Zero-shot (`550B / A55B`) | 0.5300 [0.4162, 0.6471] | — | 0.3915 | 0.3840 *(verbal)* | `+20.33 pp` [+5.40, +36.13] |
| `TinyJev-4B-Q4_K_M` *(n=150)* | Zero-shot (`4B`) | 0.4933 [0.3624, 0.6389] | — | 0.4364 | 0.4344 *(verbal)* | — |
| `Skywork-Reward-V2-Qwen3-4B` | Zero-shot, **chat RM off-label** | 0.4500 [0.3492, 0.5567] | 0.4733 [0.3347, 0.6334] | 0.4830 | 0.4630 *(raw; 0.05–0.12 temp)* | `+28.33 pp` [+13.56, +41.41] |
| `Skywork-Reward-V2-Qwen3-0.6B` | Zero-shot, **chat RM off-label** | 0.4067 [0.3043, 0.5235] | 0.4267 [0.2807, 0.5726] | 0.4603 | 0.4290 *(raw)* | `+32.67 pp` [+17.68, +45.65] |
| `Skywork-Reward-V2-Llama-3.2-1B` | Zero-shot, **chat RM off-label** | 0.3800 [0.2851, 0.4814] | 0.4000 [0.2678, 0.5518] | 0.5179 | 0.5125 *(raw)* | `+35.33 pp` [+21.14, +47.83] |

### Other Phase 1 Audits (Within-Creator, Clickbait Hardening, Lingbow 49K & YouTube)

- **Within-Creator Skew Audit (`61` unseen creators):** Creator `espn` contributes `1,934 / 2,249` (**86.0%**) within-creator pairs (top-3 = **94.9%**), pulling pair-weighted lower bounds down whenever `espn` is omitted. Equal-weight **creator-macro average** (`1/61` per creator) gives symmetric CIs: `baseline_naive_raw_views_lgbm` = **0.5570** [0.4500, 0.6650], `model_calibrated_ensemble` = **0.6467** [0.5355, 0.7572], `fix_c_pareto_hardened` = **0.6792** [0.5723, 0.7856], `model_rate_normalized_lgbm` = **0.6998** [0.5969, 0.8029], and **`TinyVir-MM-Fast`** = **0.7096** [0.6106, 0.8072].
- **Distillation Check (`pplx-decider-v1.3` 27B):** Zero-shot `pplx-decider-v1.3` agrees **52.0%** with `TinyVir-Sc-v1.0.0` ($\rho = +0.0246$); 5-fold creator-CV blending shifts OOF accuracy `73.33% -> 72.33%` (`-1.00 pp`, ECE `0.0599 -> 0.0378`).
- **Goodhart Clickbait Fix ([`experiments/goodhart_fix_ablation.csv`](../experiments/goodhart_fix_ablation.csv)):** `fix_c_pareto_hardened` (canonicalized text + 33 features + 75/25 safety blend) drops ALL-CAPS spam fooled rate from **85%** (original) and **65%** (unseen held-out spam) to **0% / 0%**, raises filler-intro rejection from **65% to 95%**, and keeps Split-1 accuracy at **69.06%** (`-1.26 pp`).
- **`TinyVir-Sc-v1.1.0` (Lingbow 49K, Day-14, Follower-Normalized):** Scores **0.5992** [0.5736, 0.6250] on Lingbow Test (`20K`, `151` creators; **0.6910** on `gap>=0.30`, `ECE=0.0141`, $\rho=+0.3458$) vs. naive raw views **0.4615** ($\rho=-0.1373$); **0.5733** [0.5483, 0.5955] on balanced Lingbow Within-Creator (`4,047`, `138` creators); and **0.6274** [0.5858, 0.6613] zero-shot OOD on Shofo Test (`20K`). Note: on the Goodhart spam stress test without `v1.0.0`'s adversarial blend, `v1.1.0` still gets fooled **60%** (orig) / **10%** (held-out).
- **YouTube Transfer (`Splits 3 & 4` — Both Zero-Shot Failures & Positive Signals):**
  - **Split 3 (Cedric's `89` scripted YouTube videos):** Zero-shot `TinyVir-Sc-v1.0.0` scored **0.4803** [0.4099, 0.5535] (`outlier_x` $\rho = -0.0372$ — worse than naive raw views `0.5306`, $\rho=+0.1157$), and `TinyVir-Sc-v1.1.0` scored **0.4948** ($\rho = -0.0418$). Fitting an in-domain 5-fold CV Ridge adapter on channel features lifts within-channel accuracy to **0.5794** [0.5106, 0.6471] (`outlier_x` $\rho = +0.2769$, `views` $\rho = +0.3273$; tuned CV **0.6151**).
  - **Split 4 (`211` Cross-Niche YouTube Shorts across `181` channels):** Zero-shot `TinyVir-Sc-v1.0.0` transfers positively on rate targets (`comment_rate` $\rho = +0.2911$ [+0.1574, +0.4238], `like_rate` $\rho = +0.2396$ [+0.0879, +0.3734]; `v1.1.0`: `like_rate` $+0.2261$, `comment_rate` $+0.1138$), **but fails** to rank cross-channel `outlier_x` zero-shot (**0.4990** all / **0.4946** within-niche for `v1.0.0`; $\rho = -0.0102$ for `v1.1.0`).
- **Phase-1 Top-20 Extreme Outlier Audit ([`experiments/phase2_failure_recovery.csv`](../experiments/phase2_failure_recovery.csv)):** Across the 20 most extreme Phase-1 misclassifications (`15` tagged `visual_or_audio_carried`), **0 / 20** flipped across the `0.50` decision boundary, though **`Gemma-4-E2B-MM` shrank prediction error on 13 / 15 (86.7%)** and `MM-Fast` / `MM-v1.0.0` on **7 / 15 (46.7%)**. Across the full 20,000-pair Split-1 test set, total errors drop from **29.69%** (`Sc-v1.0.0`) to **21.58%** (`MM-v1.0.0`, **`-27.3%` relative**).
