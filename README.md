# TinyVir

TinyVir scores and A/B-ranks short-form video scripts — and in Phase 2, full videos — by predicted audience engagement (comments, shares, saves, likes, and reach) **before you post**. It runs locally in milliseconds without a massive cloud LLM and strips out follower-count bias so a strong script from a small creator ranks fairly.

---

## Quickstart: How to Use TinyVir

> **Note on model weights:** Trained checkpoints are not committed to git so this repo stays small and respects upstream dataset licenses (`Shofo` and `Lingbow`). To build or train weights locally first, see [Training Your Own Weights](docs/BENCHMARKS.md#training-your-own-weights).

### 1. Install

```bash
git clone https://github.com/joelcedric2/tinyvir.git
cd tinyvir
pip install torch transformers lightgbm sentence-transformers numpy pandas scipy
```

### 2. Compare two or more draft scripts

Use `--hardened` to turn on clickbait protection so ALL-CAPS hype cannot game the score:

```bash
python3 scripts/ab_score.py --hardened --texts \
  "Stop paying twenty dollars a month for AI when your laptop runs this locally." \
  "Hey guys today I wanted to share a quick update about software tools."
```

**Sample output:**

```text
Rank  ID       Words  EstSec    Comp    Comm   Share    Save    Like   Reach  Hook
------------------------------------------------------------------------------------------------------------
   1  draft_1     14     5.4  0.6396  0.7213  0.7037  0.5485  0.5388  0.4579  Stop paying twenty dollars a mon
   2  draft_2     13     5.0  0.4991  0.5401  0.5029  0.4657  0.3575  0.4979  Hey guys today I wanted to share
```

- **Comp** is the overall blended score; **Comm / Share / Save / Like / Reach** break down where each draft wins.
- Notice `draft_1` wins clearly on predicted **comments (`0.721`)** and **shares (`0.704`)** — the strongest organic growth signals.

### 3. Score a folder of `.txt` files or a JSON file

```bash
# Rank every .txt script in a folder
python3 scripts/ab_score.py --hardened --files path/to/drafts/

# Rank scripts from a JSON list (save output to results.json)
python3 scripts/ab_score.py --hardened --scripts_json drafts.json --out_json results.json
```

### 4. Customize what you optimize for

For example, prioritize shares and saves above everything else:

```bash
python3 scripts/ab_score.py --hardened \
  --weights share=0.5,comment=0.3,save=0.2,like=0.0,reach=0.0 \
  --files path/to/drafts/
```

### 5. Track predictions against real post results (optional)

Freeze a timestamped prediction before uploading a video, then log how it actually performed after posting:

```bash
python3 scripts/prospective_log.py freeze --title "My Short" --file script.txt --channel my-channel
python3 scripts/prospective_log.py log-outcome --prediction-id <PRED_ID> --video-id <YT_ID> --views 2450 --avg-view-pct 74.2
```

---

## How Well Does It Work?

- **Beats models 4,000x larger:** On the 300-pair unseen benchmark (`frontier_300_pairs`), `TinyVir-Sc-v1.0.0` picks the higher-engagement script **73.3%** of the time, beating `nemotron-3-ultra-550b` (53.0%), `nemotron-3.5-super-vl` (56.3%), and Perplexity's `pplx-decider-v1.3` 27B / 4B decision models (57.3% / 60.0%).
- **67 ms per A/B test:** Runs locally on an entry-level 2016 4 GB GPU (GTX 1050 Ti) at ~50x–230x faster and ~100x+ cheaper than cloud judge APIs.
- **Clickbait-resistant:** With `--hardened`, synthetic ALL-CAPS spam fooled rate drops from **85% → 0%**, and filler-intro rejection rises from **65% → 95%**.
- **Phase 2 Multimodal (in progress):** Adding video cuts, motion, audio pacing, and visual keyframes (`TinyVir-MM-Fast`, 209.5M params) raises accuracy to **78.2%** overall and **82.7%** on the 300-pair benchmark.

### Model Comparison (300 Unseen Creator Pairs)

| Model | Type & Size | Accuracy | Speed / Pair | Cost per 10K A/B Tests |
| :--- | :--- | :---: | :---: | :---: |
| **`TinyVir-MM-Fast`** *(Phase 2)* | Video + Audio + Script (`209.5M`) | **82.7%** | 644 ms | `$0.020` elec |
| **`TinyVir-Sc-v1.0.0`** *(Phase 1)* | Script Only (`115.8M`) | **73.3%** | **67 ms** | **`$0.002`** elec |
| **`TinyVir-Sc-v1.1.0`** *(Zero-Shot OOD)* | Script Only, Lingbow 49K (`115.8M`) | **68.0%** | **67 ms** | **`$0.002`** elec |
| `pplx-decider-flash-v1.3:free` | Frontier Decision (`4B`) | 60.0% | 405 ms | `$0` (free tier) |
| `pplx-decider-v1.3:free` | Frontier Decision (`27B`) | 57.3% | 449 ms | `$0` (free tier) |
| `nemotron-3.5-super-vl` | Cloud Frontier LLM | 56.3% | 11,076 ms | `$4.90` API |
| `nemotron-3-ultra-550b` | Cloud Frontier LLM (`550B`) | 53.0% | 15,429 ms | `$6.71` API |
| `TinyJev-4B-Q4_K_M` *(n=150)* | Local 4B LLM Judge | 49.3% | 6,472 ms | `$0.202` elec |
| `Skywork-Reward-V2-Qwen3-4B` | Open-Weight Reward (`4B`) | 45.0% | 2,511 ms | `$0.078` elec / `$2.44` GPU |

![TinyVir-Sc vs All Tested Frontier Models & Reward Models](reports/figures/01_accuracy_vs_models.png)

![Speed vs Accuracy Frontier & Calibration Quality](reports/figures/02_accuracy_vs_latency_and_calibration.png)

![Local Electricity & Cloud/API Cost per 10K A/B Pairs](reports/figures/03_cost_and_electricity.png)

---

## Models in This Repo

| Model | What It Uses | Best For |
| :--- | :--- | :--- |
| **`TinyVir-Sc-v1.0.0`** | Spoken script text only | Default clickbait-safe script A/B testing (`--hardened`) before filming. |
| **`TinyVir-Sc-v1.1.0`** | Spoken script text only (trained on 49K Lingbow videos) | Cross-dataset generalization with exact day-14 follower-normalized labels. |
| **`TinyVir-MM-v1.0.0`** *(Phase 2)* | Video keyframes + cuts/motion + audio pacing + script | Scoring finished edits when visuals, pacing, and audio delivery matter. |

---

## Full Benchmarks, Methodology & Training

For researchers and engineers looking for 1,000-replicate cluster-bootstrapped 95% confidence intervals, temporal forward splits, within-creator macro averages, calibration error, failure analysis, and step-by-step training commands, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [experiments/01_virality_benchmarks.ipynb](experiments/01_virality_benchmarks.ipynb).
