# TinyVir

TinyVir scores and A/B-ranks short-form video scripts — and finished `.mp4` videos — by predicted audience engagement (comments, shares, saves, likes, and reach) **before you post**. It runs locally in milliseconds without a massive cloud LLM and strips out follower-count bias so a strong video from a small creator ranks fairly.

---

## Quickstart: How to Use TinyVir

> **Note on model weights:** Trained checkpoints are not committed to git so this repo stays small and respects upstream dataset licenses (`Shofo` and `Lingbow`). To build or train weights locally first, see [Training Your Own Weights](docs/BENCHMARKS.md#training-your-own-weights).

### 1. Install

```bash
git clone https://github.com/joelcedric2/tinyvir.git
cd tinyvir
pip install torch transformers lightgbm sentence-transformers "numpy<2.3" pandas scipy joblib "opencv-python-headless<5" imageio-ffmpeg
```

### 2. Compare two or more draft scripts (before filming)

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

You can also rank a folder of `.txt` files, pass a JSON list, or re-weight what you care about most:

```bash
# Rank every .txt script in a folder
python3 scripts/ab_score.py --hardened --files path/to/drafts/

# Prioritize shares and saves above everything else
python3 scripts/ab_score.py --hardened \
  --weights share=0.5,comment=0.3,save=0.2,like=0.0,reach=0.0 \
  --files path/to/drafts/
```

### 3. Compare two or more finished videos (`.mp4`)

Once you have exported video cuts, `scripts/mm_score.py` uses **`TinyVir-MM-Fast`** to combine spoken script, audio pacing, scene cuts, camera motion, and visual keyframes:

```bash
python3 scripts/mm_score.py --videos cut_a.mp4 cut_b.mp4 \
  --transcripts "Stop paying twenty dollars a month for AI..." "Hey guys today I wanted to share..."
```

*(If a `.txt` transcript sits next to each video, e.g. `cut_a.txt`, it is loaded automatically; pass `--auto_transcribe` to transcribe audio on the fly with `whisper-tiny.en`.)*

**Sample output:**

```text
TinyVir-MM-Fast Multimodal A/B Grader | device=cuda | weights={'comment': 0.35, 'share': 0.25, 'save': 0.15, 'reach': 0.15, 'like': 0.1}
--------------------------------------------------------------------------------------------------------------------
Rank  Video ID                Dur(s)    Comp    Comm   Share    Save    Like   Reach  Cuts/s  HookCuts  Motion  FaceHook
--------------------------------------------------------------------------------------------------------------------
   1  cut_a                    126.7  0.4763  0.5480  0.4632  0.3365  0.4405  0.5853    0.07         0    4.06     False
   2  cut_b                     67.2  0.3230  0.2532  0.5037  0.4238  0.4439  0.2280    0.25         0    5.13     False
--------------------------------------------------------------------------------------------------------------------
Audio & Pacing Diagnostics:
  #1 cut_a: audio=True, wpm=48.8, hook/body_rms=2.04, silence=21.2%, bpm=208.3, shot_med=11.25s, hook/body_motion=0.85, face_ratio=38%
  #2 cut_b: audio=True, wpm=129.6, hook/body_rms=0.21, silence=0.5%, bpm=208.3, shot_med=2.75s, hook/body_motion=0.11, face_ratio=0%
```

### 4. Track predictions against real post results (optional)

Freeze a timestamped prediction before uploading a video, then log how it actually performed after posting:

```bash
python3 scripts/prospective_log.py freeze --title "My Short" --file script.txt --channel my-channel
python3 scripts/prospective_log.py log-outcome --prediction-id <PRED_ID> --video-id <YT_ID> --views 2450 --avg-view-pct 74.2
```

---

## How Well Does It Work?

- **Beats models 4,000x larger (scripts only):** On the 300-pair unseen benchmark, `TinyVir-Sc-v1.0.0` picks the higher-engagement script **73.3%** of the time, beating `nemotron-3-ultra-550b` (53.0%), `nemotron-3.5-super-vl` (56.3%), and Perplexity's `pplx-decider-v1.3` 27B / 4B decision models (57.3% / 60.0%).
- **Multimodal jumps to 78.4% overall and 82.7% on Frontier 300:** Adding audio pacing, editing/cuts/motion, visual keyframes (`SigLIP2`), and `Gemma-4-E2B` raises accuracy from **70.3% → 78.4%** on unseen creators (**67.9% → 76.9%** on future videos, and **73.3% → 82.7%** on the 300-pair benchmark — beating `pplx-decider-flash-v1.3` by **+22.7 points**).
- **Fast and cheap locally:** `TinyVir-Sc-v1.0.0` runs in **67 ms** per pair (`$0.002` electricity per 10,000 tests on a 2016 4 GB GTX 1050 Ti). `TinyVir-MM-Fast` runs in **644 ms** per pair (`$0.020` electricity per 10,000 tests) and captures **99.7%** of the full `TinyVir-MM-v1.0.0` ensemble's accuracy at 2x faster speed.
- **Clickbait-resistant:** With `--hardened`, synthetic ALL-CAPS spam fooled rate drops from **85% → 0%**, and filler-intro rejection rises from **65% → 95%**.

### Model Comparison (300 Unseen Creator Pairs)

| Model | Type & Size | Accuracy | Speed / Pair | Cost per 10K A/B Tests |
| :--- | :--- | :---: | :---: | :---: |
| **`TinyVir-MM-v1.0.0`** *(Phase 2)* | Video + Audio + Script + Gemma-4 (`5.34B` ens.) | **82.7%** | 1,319 ms | `$0.040` elec / `$2.13` GPU |
| **`TinyVir-MM-Fast`** *(Phase 2 Local)* | Video + Audio + Script (`209.5M`) | **82.7%** | 644 ms | `$0.020` elec / `$0.63` GPU |
| **`Gemma-4-E2B-MM`** *(Phase 2 LoRA)* | Native Vision + Audio + Text (`5.13B`) | **79.0%** | 675 ms *(L4)* | `$0.020` elec / `$1.50` L4 |
| **`TinyVir-Sc-v1.0.0`** *(Phase 1)* | Script Only (`115.8M`) | **73.3%** | **67 ms** | **`$0.002`** elec |
| **`TinyVir-Sc-v1.1.0`** *(Zero-Shot OOD)* | Script Only, Lingbow 49K (`115.8M`) | **68.0%** | **67 ms** | **`$0.002`** elec |
| `pplx-decider-flash-v1.3:free` | Frontier Decision (`4B`) | 60.0% | 405 ms | `$0` (free tier) |
| `pplx-decider-v1.3:free` | Frontier Decision (`27B`) | 57.3% | 449 ms | `$0` (free tier) |
| `nemotron-3.5-super-vl` | Cloud Frontier LLM | 56.3% | 11,076 ms | `$4.90` API |
| `nemotron-3-ultra-550b` | Cloud Frontier LLM (`550B`) | 53.0% | 15,429 ms | `$6.71` API |
| `TinyJev-4B-Q4_K_M` *(n=150)* | Local 4B LLM Judge | 49.3% | 6,472 ms | `$0.202` elec |
| `Skywork-Reward-V2-Qwen3-4B` | Open-Weight Reward (`4B`) | 45.0% | 2,511 ms | `$0.078` elec / `$2.44` GPU |

![TinyVir Phase 2 Multimodal & Phase 1 Script vs All Tested Frontier Models & Reward Models](reports/figures/01_accuracy_vs_models.png)

![Phase 2 Cumulative Modality Ablation Ladder & Standalone Signals](reports/figures/04_phase2_modality_ablations.png)

![Speed vs Accuracy Frontier & Calibration Quality](reports/figures/02_accuracy_vs_latency_and_calibration.png)

![Local Electricity & Cloud/API Cost per 10K A/B Pairs](reports/figures/03_cost_and_electricity.png)

---

## Models in This Repo

| Model | What It Uses | Best For |
| :--- | :--- | :--- |
| **`TinyVir-Sc-v1.0.0`** | Spoken script text only (`115.8M`) | Default clickbait-safe script A/B testing (`ab_score.py --hardened`) before filming. |
| **`TinyVir-Sc-v1.1.0`** | Spoken script text only, Lingbow 49K (`115.8M`) | Cross-dataset generalization with exact day-14 follower-normalized labels. |
| **`TinyVir-MM-Fast`** | Script + audio pacing + cuts/motion + SigLIP2 keyframes (`209.5M`) | Fast local `.mp4` A/B ranking (`mm_score.py`) on a single GPU or CPU. |
| **`TinyVir-MM-v1.0.0`** | `TinyVir-MM-Fast` + `Gemma-4-E2B` native multimodal LoRA (`5.34B` ens.) | Highest-accuracy multimodal ranking when maximum accuracy matters. |

---

## Full Benchmarks, Methodology & Training

For researchers and engineers looking for 1,000-replicate cluster-bootstrapped 95% confidence intervals, modality ablation tables, temporal forward splits, within-creator macro averages, calibration error, failure recovery audits, and step-by-step training commands, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [experiments/01_virality_benchmarks.ipynb](experiments/01_virality_benchmarks.ipynb).
