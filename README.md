# TinyVir

TinyVir helps short-form creators choose **which script or `.mp4` video cut to post** before uploading. Given two or more options, it predicts which one is more likely to earn higher audience engagement (comments, shares, saves, likes, and reach) locally, without paying for massive cloud AI or favoring accounts just because they already have millions of followers.

---

## Two Versions of TinyVir

TinyVir comes in two separate model families depending on whether you are testing **words before filming** or **finished video edits**:

| Version | What `Sc` / `MM` Means | What It Reads | Best For & Script |
| :--- | :--- | :--- | :--- |
| **`TinyVir-Sc`** | **`Sc` = Script-Only** | Spoken text only (`115.8M` params) | Ranking draft scripts **before you film** in **67 ms/pair** (`scripts/ab_score.py`). |
| **`TinyVir-MM`** | **`MM` = Multimodal** | Script **+ audio pacing, cuts, motion & video frames** | Ranking finished `.mp4` edits (`scripts/mm_score.py`) when visuals and pacing matter. |

- **`TinyVir-Sc` family:** Includes **`TinyVir-Sc-v1.0.0`** (our default clickbait-safe script ranker) and **`TinyVir-Sc-v1.1.0`** (trained on a separate 49K TikTok dataset with day-14 follower-normalized labels to test cross-dataset generalization).
- **`TinyVir-MM` family:** Includes **`TinyVir-MM-Fast`** (`209.5M`, lightweight local model that captures 99.7% of full multimodal accuracy on one GPU/CPU in `~4.49 s/pair` including `.mp4` decoding) and **`TinyVir-MM-v1.0.0`** (an ensemble adding `Gemma-4-E2B`, a `5.13B` native video+audio+text LoRA model).

---

## Quickstart: How to Use TinyVir

> **Where are the model weights?** Pre-trained weights are not stored in this git repository so the download stays small (`< 10 MB`) and respects the licenses of the TikTok datasets (`Shofo` and `Lingbow`). To build or train weights locally first, follow [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

### 1. Install

```bash
git clone https://github.com/joelcedric2/tinyvir.git
cd tinyvir
pip install torch transformers lightgbm sentence-transformers "numpy<2.3" pandas scipy joblib "opencv-python-headless<5" imageio-ffmpeg
```

### 2. Using `TinyVir-Sc` (Scripts Only — Before Filming)

Pass two or more spoken scripts to `scripts/ab_score.py`. Add `--hardened` to stop ALL-CAPS hype or clickbait tricks from inflating scores:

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

- **Comp** is the overall score (higher wins); **Comm / Share / Save / Like / Reach** show which kind of reaction each script drives.
- You can also pass a folder of `.txt` files (`--files path/to/drafts/`), a JSON file (`--scripts_json drafts.json`), or re-weight what matters to you (`--weights share=0.5,comment=0.3,save=0.2,like=0.0,reach=0.0`).

### 3. Using `TinyVir-MM` (Multimodal — Finished `.mp4` Videos)

Once you have exported video edits, `scripts/mm_score.py` runs **`TinyVir-MM-Fast`** using the spoken words, audio pacing, scene cuts, camera motion, and video frames:

```bash
python3 scripts/mm_score.py --videos cut_a.mp4 cut_b.mp4 \
  --transcripts "Stop paying twenty dollars a month for AI..." "Hey guys today I wanted to share..."
```

*(Put `cut_a.txt` next to `cut_a.mp4` to load scripts automatically, or add `--auto_transcribe` to transcribe speech locally with Whisper.)*

**Sample output:**

```text
Rank  Video ID                Dur(s)    Comp    Comm   Share    Save    Like   Reach  Cuts/s  HookCuts  Motion  FaceHook
--------------------------------------------------------------------------------------------------------------------
   1  cut_a                    126.7  0.4763  0.5480  0.4632  0.3365  0.4405  0.5853    0.07         0    4.06     False
   2  cut_b                     67.2  0.3230  0.2532  0.5037  0.4238  0.4439  0.2280    0.25         0    5.13     False
--------------------------------------------------------------------------------------------------------------------
Audio & Pacing Diagnostics:
  #1 cut_a: audio=True, wpm=48.8, hook/body_rms=2.04, silence=21.2%, bpm=208.3, shot_med=11.25s, hook/body_motion=0.85, face_ratio=38%
  #2 cut_b: audio=True, wpm=129.6, hook/body_rms=0.21, silence=0.5%, bpm=208.3, shot_med=2.75s, hook/body_motion=0.11, face_ratio=0%
```

### 4. Log Real Upload Results (Optional)

Save a timestamped prediction before posting, then record real views and retention later to verify accuracy on your own channel:

```bash
python3 scripts/prospective_log.py freeze --title "My Short" --file script.txt --channel my-channel
python3 scripts/prospective_log.py log-outcome --prediction-id <PRED_ID> --video-id <YT_ID> --views 2450 --avg-view-pct 74.2
```

---

## How Well Does It Work?

To keep comparisons fair, **`TinyVir-Sc` (script-only)** and **`TinyVir-MM` (video + audio + script)** are shown in separate tables (`50%` = random coin flip).

### 1. `TinyVir-Sc` (Script-Only) vs. External Text Models (`300` Unseen Creator Pairs)

| Model | Domain & Size | Accuracy | Speed / Pair | Cost per 10K Pairs |
| :--- | :--- | :---: | :---: | :---: |
| **`TinyVir-Sc-v1.0.0`** *(Trained on Shofo)* | In-domain (`115.8M`) | **73.3%** | **67 ms** | **`$0.002`** elec |
| **`TinyVir-Sc-v1.1.0`** *(Trained on Lingbow 49K)* | Zero-shot on Shofo (`115.8M`) | **68.0%** | **67 ms** | **`$0.002`** elec |
| `pplx-decider-flash-v1.3:free` | Zero-shot decision (`4B`) | 60.0% | 405 ms | `$0` (free tier) |
| `pplx-decider-v1.3:free` | Zero-shot decision (`27B`) | 57.3% | 449 ms | `$0` (free tier) |
| `nemotron-3.5-super-vl` *(received text only)* | Zero-shot cloud LLM | 56.3% | 11.1 s | `$4.90` API |
| `nemotron-3-ultra-550b` | Zero-shot cloud LLM (`550B`) | 53.0% | 15.4 s | `$6.71` API |
| `TinyJev-4B-Q4_K_M` *(n=150)* | Zero-shot local LLM (`4B`) | 49.3% | 6.5 s | `$0.202` elec |
| `Skywork-Reward-V2-Qwen3-4B` *(chat RM, off-label)* | Zero-shot reward (`4B`) | 45.0% | 2.5 s | `$0.078` elec / `$2.44` GPU |

> **Fairness note:** All external models were tested **zero-shot** without TikTok training, whereas `TinyVir-Sc-v1.0.0` was trained on TikTok (`Shofo`). Even `nemotron-3.5-super-vl` only received script text (not video frames). On this 300-pair sample, `TinyVir-Sc-v1.0.0` (`73.3%`) vs. `pplx-decider-flash-v1.3` (`60.0%`) still has overlapping 95% confidence bounds (`[-1.3, +28.7]` percentage points).

### 2. `TinyVir-MM` (Multimodal) vs. `TinyVir-Sc` (Script-Only) on the Exact Same TikTok Videos

| Model | Unseen Creators (`20K`) | Future Videos (`20K`) | `300`-Pair Slice | Speed / Pair |
| :--- | :---: | :---: | :---: | :---: |
| **`TinyVir-Sc-v1.0.0`** *(Script only, `115.8M`)* | 70.3% | 67.9% | 73.3% | **67 ms** total |
| **`TinyVir-MM-Fast`** *(+ Audio, Cuts/Motion, Keyframes, `209.5M`)* | **78.2%** | **76.9%** | **82.7%** | **`~4.49 s` end-to-end** (`644 ms` GPU neural + `3.85 s` `.mp4` decode) |
| **`TinyVir-MM-v1.0.0`** *(`MM-Fast` + `Gemma-4-E2B` LoRA, `5.34B` ens.)* | **78.4%** | **76.9%** | **82.7%** | `~5.17 s` est. (`1.32 s` dual-GPU neural + `3.85 s` decode) |

- **`TinyVir-MM-Fast`** captures **99.7%** of the full ensemble's accuracy locally on one GPU (`GTX 1050 Ti`), cutting overall errors by **27% relative** (`29.7% → 21.6%` error rate) vs. scripts alone.
- **Clickbait safety:** With `--hardened`, synthetic ALL-CAPS spam fooled rate drops from **85% → 0%**, and filler-intro rejection rises from **65% → 95%**.

---

## Honest Limitations

1. **TikTok-trained, not plug-and-play on YouTube yet:** Zero-shot accuracy on a personal YouTube channel (`89` videos) was **48.0%** (coin flip) until fine-tuned on that channel (**57.9%**). Across 211 cross-niche YouTube Shorts, predicted comment/like rates correlated positively (`0.29` / `0.24`), but breakout view multipliers did not (`49.9%`).
2. **In-domain vs. new datasets:** When `TinyVir-Sc-v1.1.0` was trained on an independent TikTok dataset (`Lingbow 49K`, strict day-14 snapshots) and tested zero-shot on `Shofo`, accuracy dropped from `73.3% → 68.0%` on Frontier 300 (`59.9%` on Lingbow's own test set).
3. **Extreme viral outliers remain unpredictable:** Even with video + audio, `0 / 20` of the hardest extreme Phase-1 outliers flipped across the 50% boundary — news events, trends, and platform algorithm boosts still drive huge spikes.
4. **Raw video decoding takes seconds, not milliseconds:** Script scoring (`TinyVir-Sc`) runs in **67 ms/pair** end-to-end. For `.mp4` files (`TinyVir-MM`), the **644 ms/pair** figure measures neural inference only — decoding raw `.mp4` audio/video on CPU adds **`~3.85 s/pair`** (measured on real 24s–58s test clips, **`~4.49 s/pair`** total warm).

![Frontier 300 Benchmark: Multimodal Models vs. Script-Only Models](reports/figures/01_accuracy_vs_models.png)

![Phase 2 Cumulative Modality Ablation Ladder & Standalone Signals](reports/figures/04_phase2_modality_ablations.png)

![Speed vs Accuracy Frontier & Calibration Quality](reports/figures/02_accuracy_vs_latency_and_calibration.png)

![Local Electricity & Cloud/API Cost per 10K A/B Pairs](reports/figures/03_cost_and_electricity.png)

---

## Where to Go Next

- **Full numbers, confidence intervals & audit notes:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) *(every split, metric glossary, latency breakdown, calibration audit, and YouTube results)*
- **Interactive notebook summary:** [`experiments/01_virality_benchmarks.ipynb`](experiments/01_virality_benchmarks.ipynb)
- **How to rebuild datasets & train weights yourself:** [`docs/REPRODUCE.md`](docs/REPRODUCE.md)
