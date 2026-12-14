"""Streaming multimodal feature extraction for all 6,412 Shofo TikTok videos.

Designed to run on Google Colab (GPU) with minimal disk footprint (<3 GB raw MP4s):
- Downloads videos in streaming batches of 64 via aiohttp with retry/backoff
- Extracts:
  1. audio_features.parquet (27 audio pacing & prosody features, zero NaN/Inf)
  2. editing_motion_features.parquet (28 editing, cut, optical flow & face features)
  3. siglip2_embeddings.npz (mean_emb, hook_emb, visual_dynamics via google/siglip2-base-patch16-224)
  4. mm_keyframes_6412.parquet (4 x 224x224 JPEG q=70 keyframes for Gemma-4-E2B)
  5. mm_audio_10s_6412.parquet (10s 16kHz mono OGG/Opus 24kbps clip for Gemma-4-E2B)
- Immediately deletes raw MP4s after each batch and checkpoints every 256 videos.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import threading

os.environ.setdefault("OMP_NUM_THREADS", "1")
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from scipy.signal import find_peaks, stft
from transformers import AutoModel, AutoProcessor

HF_VIDEO_BASE_URL = (
    "https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small/resolve/main/"
)

AUDIO_FEATURE_COLS: list[str] = [
    "has_audio",
    "audio_dur_sec",
    "true_wpm",
    "rms_mean",
    "rms_std",
    "rms_p90",
    "rms_p10",
    "rms_dynamic_range_db",
    "hook_rms_mean",
    "hook_to_body_rms_ratio",
    "silence_ratio",
    "hook_silence_ratio",
    "speech_bursts_per_sec",
    "mean_pause_sec",
    "max_pause_sec",
    "zcr_mean",
    "zcr_std",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "spectral_flatness_mean",
    "onset_rate_per_sec",
    "hook_onset_rate_per_sec",
    "tempo_bpm",
    "pitch_proxy_mean",
    "pitch_proxy_std",
]

EDITING_FEATURE_COLS: list[str] = [
    "valid_visual",
    "video_dur_sec",
    "aspect_ratio",
    "is_vertical",
    "cut_count",
    "cuts_per_sec",
    "hook_3s_cut_count",
    "median_shot_len_sec",
    "shot_len_std",
    "cut_rate_first_half_vs_second",
    "motion_mean",
    "motion_std",
    "motion_p90",
    "hook_motion_mean",
    "hook_to_body_motion_ratio",
    "static_frame_ratio",
    "luma_mean",
    "luma_std",
    "luma_hook_mean",
    "sat_mean",
    "sat_std",
    "colorfulness_mean",
    "sharpness_laplacian_mean",
    "edge_density_mean",
    "edge_density_std",
    "center_vs_border_energy_ratio",
    "face_present_ratio",
    "face_in_hook_3s",
    "face_area_ratio_mean",
]


def _finite_float(val: float, default: float = 0.0) -> float:
    if val is None or not math.isfinite(float(val)):
        return float(default)
    return float(val)


def _zero_audio_row(row_idx: int, video_id: int) -> dict[str, Any]:
    out: dict[str, Any] = {"row_idx": int(row_idx), "video_id": int(video_id)}
    for col in AUDIO_FEATURE_COLS:
        out[col] = 0.0
    return out


def _zero_editing_row(row_idx: int, video_id: int) -> dict[str, Any]:
    out: dict[str, Any] = {"row_idx": int(row_idx), "video_id": int(video_id)}
    for col in EDITING_FEATURE_COLS:
        out[col] = 0.0
    return out


def extract_audio_for_video(
    mp4_path: str, row_idx: int, video_id: int, word_count: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode 16kHz mono PCM + 10s OGG/Opus clip via ffmpeg and compute 27 audio features."""
    audio_shard = {
        "row_idx": int(row_idx),
        "video_id": int(video_id),
        "has_audio": False,
        "audio_codec": "ogg_opus_16k",
        "audio_bytes": b"",
    }
    if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) == 0:
        return _zero_audio_row(row_idx, video_id), audio_shard

    sr = 16000
    max_sec = 180
    cmd_pcm = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        mp4_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-t",
        str(max_sec),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd_pcm, capture_output=True, timeout=20)
    except Exception:
        return _zero_audio_row(row_idx, video_id), audio_shard

    if proc.returncode != 0 or len(proc.stdout) < sr * 2 * 0.2:
        return _zero_audio_row(row_idx, video_id), audio_shard

    y = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if len(y) < int(sr * 0.2) or float(np.max(np.abs(y))) < 1e-6:
        return _zero_audio_row(row_idx, video_id), audio_shard

    audio_dur = float(len(y) / sr)

    # Extract compact 10s OGG/Opus @ 24kbps shard for Gemma-4-E2B
    cmd_opus = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        mp4_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-t",
        "10",
        "-c:a",
        "libopus",
        "-b:a",
        "24k",
        "-f",
        "ogg",
        "pipe:1",
    ]
    try:
        proc_opus = subprocess.run(cmd_opus, capture_output=True, timeout=15)
        if proc_opus.returncode == 0 and len(proc_opus.stdout) > 0:
            audio_shard["has_audio"] = True
            audio_shard["audio_bytes"] = proc_opus.stdout
    except Exception:
        pass

    n_fft = 512
    hop = 256
    frame_dur = hop / sr

    if len(y) < n_fft:
        y_pad = np.pad(y, (0, n_fft - len(y)))
    else:
        y_pad = y
    frames = sliding_window_view(y_pad, n_fft)[::hop]
    if len(frames) == 0:
        return _zero_audio_row(row_idx, video_id), audio_shard

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    freqs, _, Zxx = stft(
        y_pad,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    S = np.abs(Zxx).astype(np.float32)
    S_sum = np.sum(S, axis=0) + 1e-10
    prob = S / S_sum[None, :]
    centroid = np.sum(freqs[:, None] * prob, axis=0)
    bandwidth = np.sqrt(
        np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * prob, axis=0) + 1e-12
    )
    cumsum = np.cumsum(S, axis=0)
    rolloff_idx = np.argmax(cumsum >= 0.85 * S_sum[None, :], axis=0)
    rolloff = freqs[rolloff_idx]
    flatness = np.exp(np.mean(np.log(S + 1e-10), axis=0)) / (
        np.mean(S, axis=0) + 1e-10
    )

    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_p90 = float(np.percentile(rms, 90))
    rms_p10 = float(np.percentile(rms, 10))
    rms_dyn = float(np.clip(20.0 * math.log10((rms_p90 + 1e-8) / (rms_p10 + 1e-8)), 0.0, 80.0))

    hook_frames = max(1, min(len(rms), int(round(3.0 / frame_dur))))
    hook_rms = rms[:hook_frames]
    hook_rms_mean = float(np.mean(hook_rms))
    if len(rms) > hook_frames:
        body_rms_mean = float(np.mean(rms[hook_frames:]))
    else:
        body_rms_mean = rms_mean
    hook_to_body_rms_ratio = float(np.clip(hook_rms_mean / (body_rms_mean + 1e-6), 0.0, 20.0))

    # Silence relative to -35 dB below peak RMS
    peak_rms = float(np.max(rms))
    sil_thresh = max(1e-7, peak_rms * (10.0 ** (-35.0 / 20.0)))
    is_silent = rms < sil_thresh
    silence_ratio = float(np.mean(is_silent))
    hook_silence_ratio = float(np.mean(is_silent[:hook_frames]))

    # Speech bursts & pause durations
    active = (~is_silent).astype(np.int8)
    padded_act = np.concatenate(([0], active, [0]))
    starts = np.where((padded_act[1:] == 1) & (padded_act[:-1] == 0))[0]
    speech_bursts_per_sec = float(len(starts) / max(0.5, audio_dur))

    padded_sil = np.concatenate(([0], is_silent.astype(np.int8), [0]))
    sil_starts = np.where((padded_sil[1:] == 1) & (padded_sil[:-1] == 0))[0]
    sil_ends = np.where((padded_sil[1:] == 0) & (padded_sil[:-1] == 1))[0]
    if len(sil_starts) > 0:
        pause_durs = (sil_ends - sil_starts) * frame_dur
        mean_pause_sec = float(np.mean(pause_durs))
        max_pause_sec = float(np.max(pause_durs))
    else:
        mean_pause_sec = 0.0
        max_pause_sec = 0.0

    # Onset rate & tempo from log-magnitude spectral flux (pure numpy/scipy)
    log_S = np.log1p(S * 10.0)
    onset_env = np.mean(
        np.maximum(0.0, np.diff(log_S, axis=1, prepend=log_S[:, :1])), axis=0
    )
    if len(onset_env) > 3:
        oe_std = float(np.std(onset_env))
        oe_thr = float(np.mean(onset_env)) + 0.5 * oe_std
        min_dist = max(1, int(0.08 * sr / hop))
        onset_frames, _ = find_peaks(onset_env, height=oe_thr, distance=min_dist)
    else:
        onset_frames = np.array([], dtype=np.int64)
    onset_rate_per_sec = float(len(onset_frames) / max(0.5, audio_dur))
    hook_onset_count = int(np.sum(onset_frames < hook_frames)) if len(onset_frames) > 0 else 0
    hook_dur = min(3.0, audio_dur)
    hook_onset_rate_per_sec = float(hook_onset_count / max(0.25, hook_dur))

    tempo_bpm = 0.0
    if len(onset_env) > 30:
        oe_c = onset_env - float(np.mean(onset_env))
        ac = np.correlate(oe_c, oe_c, mode="full")[len(oe_c) - 1 :]
        fps_oe = float(sr) / float(hop)
        lag_min = max(1, int(fps_oe * 60.0 / 200.0))
        lag_max = min(len(ac) - 1, int(fps_oe * 60.0 / 50.0))
        if lag_max > lag_min and ac[0] > 1e-8:
            best_lag = lag_min + int(np.argmax(ac[lag_min : lag_max + 1]))
            tempo_bpm = float(60.0 * fps_oe / best_lag)

    # Fast pitch proxy via autocorrelation on ~30 active windows (512 samples = 32ms)
    win_len = 512
    min_lag = int(sr / 360)  # ~44
    max_lag = int(sr / 70)   # ~228
    pitches: list[float] = []
    n_wins = min(40, len(y) // win_len)
    if n_wins > 0:
        step = max(1, (len(y) - win_len) // n_wins)
        for idx in range(0, len(y) - win_len, step):
            seg = y[idx : idx + win_len]
            energy = float(np.dot(seg, seg))
            if energy < 1e-5:
                continue
            seg_c = seg - float(np.mean(seg))
            ac = np.correlate(seg_c, seg_c, mode="full")[win_len - 1 :]
            if ac[0] <= 1e-7:
                continue
            ac_norm = ac / ac[0]
            sub = ac_norm[min_lag : min(max_lag, len(ac_norm))]
            if len(sub) == 0:
                continue
            best_rel = int(np.argmax(sub))
            if sub[best_rel] > 0.35:
                lag = min_lag + best_rel
                pitches.append(float(sr / lag))
            if len(pitches) >= 30:
                break
    pitch_proxy_mean = float(np.mean(pitches)) if pitches else 0.0
    pitch_proxy_std = float(np.std(pitches)) if len(pitches) > 1 else 0.0

    true_wpm = float(word_count / max(1.0, audio_dur) * 60.0)

    feat = {
        "row_idx": int(row_idx),
        "video_id": int(video_id),
        "has_audio": 1.0,
        "audio_dur_sec": _finite_float(audio_dur),
        "true_wpm": _finite_float(true_wpm),
        "rms_mean": _finite_float(rms_mean),
        "rms_std": _finite_float(rms_std),
        "rms_p90": _finite_float(rms_p90),
        "rms_p10": _finite_float(rms_p10),
        "rms_dynamic_range_db": _finite_float(rms_dyn),
        "hook_rms_mean": _finite_float(hook_rms_mean),
        "hook_to_body_rms_ratio": _finite_float(hook_to_body_rms_ratio),
        "silence_ratio": _finite_float(silence_ratio),
        "hook_silence_ratio": _finite_float(hook_silence_ratio),
        "speech_bursts_per_sec": _finite_float(speech_bursts_per_sec),
        "mean_pause_sec": _finite_float(mean_pause_sec),
        "max_pause_sec": _finite_float(max_pause_sec),
        "zcr_mean": _finite_float(float(np.mean(zcr))),
        "zcr_std": _finite_float(float(np.std(zcr))),
        "spectral_centroid_mean": _finite_float(float(np.mean(centroid))),
        "spectral_centroid_std": _finite_float(float(np.std(centroid))),
        "spectral_bandwidth_mean": _finite_float(float(np.mean(bandwidth))),
        "spectral_rolloff_mean": _finite_float(float(np.mean(rolloff))),
        "spectral_flatness_mean": _finite_float(float(np.mean(flatness))),
        "onset_rate_per_sec": _finite_float(onset_rate_per_sec),
        "hook_onset_rate_per_sec": _finite_float(hook_onset_rate_per_sec),
        "tempo_bpm": _finite_float(tempo_bpm),
        "pitch_proxy_mean": _finite_float(pitch_proxy_mean),
        "pitch_proxy_std": _finite_float(pitch_proxy_std),
    }
    return feat, audio_shard


def _resize_short_side(frame: np.ndarray, short_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if min(h, w) == 0:
        return frame
    scale = short_side / float(min(h, w))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


def _resize_square(frame_bgr: np.ndarray, size: int = 224) -> bytes:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
    from io import BytesIO

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=70, optimize=True)
    return buf.getvalue()


def _hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


_THREAD_LOCAL = threading.local()


def _get_haar() -> cv2.CascadeClassifier:
    haar = getattr(_THREAD_LOCAL, "haar", None)
    if haar is None:
        xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        haar = cv2.CascadeClassifier(xml)
        _THREAD_LOCAL.haar = haar
    return haar


def extract_visual_for_video(
    mp4_path: str, row_idx: int, video_id: int
) -> tuple[dict[str, Any], list[Image.Image] | None, dict[str, Any]]:
    """Single-pass decode: editing/motion features, 8 SigLIP2 PIL frames, 4 Gemma-4 JPEG keyframes."""
    kf_shard = {
        "row_idx": int(row_idx),
        "video_id": int(video_id),
        "valid_video": False,
        "kf_0": b"",
        "kf_1": b"",
        "kf_2": b"",
        "kf_3": b"",
    }
    if not os.path.exists(mp4_path) or os.path.getsize(mp4_path) == 0:
        return _zero_editing_row(row_idx, video_id), None, kf_shard

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        cap.release()
        return _zero_editing_row(row_idx, video_id), None, kf_shard

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 1.0 or fps > 240.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if total_frames <= 0 or orig_w <= 0 or orig_h <= 0:
        cap.release()
        return _zero_editing_row(row_idx, video_id), None, kf_shard

    dur = float(total_frames / fps)
    dur_capped = min(180.0, dur)
    max_frame_idx = min(total_frames - 1, int(round(dur_capped * fps)))

    # Target timestamps for 2 FPS full + 4 FPS in 0..3s hook
    hook_ts = [round(i * 0.25, 3) for i in range(int(math.floor(min(3.0, dur_capped) / 0.25)) + 1)]
    body_ts = [round(t, 3) for t in np.arange(0.0, dur_capped + 1e-6, 0.5) if t <= dur_capped + 0.05]

    # 8 SigLIP2 keyframe timestamps
    max_t = max(0.0, dur - 0.05)
    sig_ts = [min(0.5, max_t), min(1.5, max_t), min(3.0, max_t)]
    if dur > 3.5:
        body_grid = np.linspace(3.0, max(3.05, dur - 0.5), 5)
        sig_ts.extend([min(float(x), max_t) for x in body_grid])
    else:
        body_grid = np.linspace(0.0, max_t, 5)
        sig_ts.extend([float(x) for x in body_grid])

    # 4 Gemma-4 keyframe timestamps: 0.5s, 2.5s, 50%, 85%
    gemma_ts = [
        min(0.5, max_t),
        min(2.5, max_t),
        min(0.50 * dur, max_t),
        min(0.85 * dur, max_t),
    ]

    # Map all needed frame indices
    def ts_to_fidx(t: float) -> int:
        return int(np.clip(round(t * fps), 0, max(0, total_frames - 1)))

    hook_fidxs = [ts_to_fidx(t) for t in hook_ts]
    body_fidxs = [ts_to_fidx(t) for t in body_ts]
    sig_fidxs = [ts_to_fidx(t) for t in sig_ts]
    gemma_fidxs = [ts_to_fidx(t) for t in gemma_ts]

    needed_set = set(hook_fidxs) | set(body_fidxs) | set(sig_fidxs) | set(gemma_fidxs)
    max_needed = max(needed_set) if needed_set else 0

    decoded_256: dict[int, np.ndarray] = {}
    decoded_sig: dict[int, Image.Image] = {}
    decoded_gemma: dict[int, bytes] = {}
    sig_set = set(sig_fidxs)
    gemma_set = set(gemma_fidxs)
    sample_set = set(hook_fidxs) | set(body_fidxs)

    f_idx = 0
    while f_idx <= max_needed:
        ret = cap.grab()
        if not ret:
            break
        if f_idx in needed_set:
            ret2, frame = cap.retrieve()
            if ret2 and frame is not None:
                if f_idx in sample_set:
                    decoded_256[f_idx] = _resize_short_side(frame, 256)
                if f_idx in sig_set:
                    rgb = cv2.cvtColor(_resize_short_side(frame, 256), cv2.COLOR_BGR2RGB)
                    decoded_sig[f_idx] = Image.fromarray(rgb)
                if f_idx in gemma_set:
                    decoded_gemma[f_idx] = _resize_square(frame, 224)
        f_idx += 1
    cap.release()

    if len(decoded_256) < 2 or len(decoded_sig) == 0:
        return _zero_editing_row(row_idx, video_id), None, kf_shard

    # Assemble ordered SigLIP2 8 PIL frames (fallback to nearest decoded frame)
    sig_avail = sorted(decoded_sig.keys())
    sig_imgs: list[Image.Image] = []
    for fi in sig_fidxs:
        if fi in decoded_sig:
            sig_imgs.append(decoded_sig[fi])
        else:
            nearest = min(sig_avail, key=lambda x: abs(x - fi))
            sig_imgs.append(decoded_sig[nearest])

    # Assemble 4 Gemma-4 JPEG bytes
    gemma_avail = sorted(decoded_gemma.keys())
    if gemma_avail:
        gemma_bytes: list[bytes] = []
        for fi in gemma_fidxs:
            if fi in decoded_gemma:
                gemma_bytes.append(decoded_gemma[fi])
            else:
                nearest = min(gemma_avail, key=lambda x: abs(x - fi))
                gemma_bytes.append(decoded_gemma[nearest])
        kf_shard["valid_video"] = True
        kf_shard["kf_0"], kf_shard["kf_1"], kf_shard["kf_2"], kf_shard["kf_3"] = gemma_bytes

    # Ordered 2 FPS frames + 4 FPS hook frames
    body_frames = [(t, decoded_256[fi]) for t, fi in zip(body_ts, body_fidxs) if fi in decoded_256]
    hook_frames = [(t, decoded_256[fi]) for t, fi in zip(hook_ts, hook_fidxs) if fi in decoded_256]

    if len(body_frames) < 2:
        return _zero_editing_row(row_idx, video_id), sig_imgs, kf_shard

    # Cuts on 2 FPS body frames (Bhattacharyya distance on H-S histogram)
    cut_thresh = 0.35
    body_hists = [_hsv_hist(fr) for _, fr in body_frames]
    cut_times: list[float] = []
    for i in range(1, len(body_hists)):
        dist = cv2.compareHist(body_hists[i - 1], body_hists[i], cv2.HISTCMP_BHATTACHARYYA)
        if dist > cut_thresh:
            cut_times.append(body_frames[i][0])

    # Hook cuts at 4 FPS
    hook_hists = [_hsv_hist(fr) for _, fr in hook_frames]
    hook_3s_cut_count = 0
    for i in range(1, len(hook_hists)):
        dist = cv2.compareHist(hook_hists[i - 1], hook_hists[i], cv2.HISTCMP_BHATTACHARYYA)
        if dist > cut_thresh:
            hook_3s_cut_count += 1

    cut_count = len(cut_times)
    cuts_per_sec = float(cut_count / max(1.0, dur_capped))

    shot_bounds = [0.0] + cut_times + [dur_capped]
    shot_lens = np.diff(shot_bounds)
    median_shot_len_sec = float(np.median(shot_lens)) if len(shot_lens) > 0 else dur_capped
    shot_len_std = float(np.std(shot_lens)) if len(shot_lens) > 1 else 0.0

    half_t = 0.5 * dur_capped
    cuts_first = sum(1 for t in cut_times if t <= half_t)
    cuts_second = sum(1 for t in cut_times if t > half_t)
    cut_rate_first_half_vs_second = float((cuts_first + 0.5) / (cuts_second + 0.5))

    # Motion magnitude: abs diff + Farneback optical flow at 128px short side
    small_grays = [
        cv2.cvtColor(_resize_short_side(fr, 128), cv2.COLOR_BGR2GRAY) for _, fr in body_frames
    ]
    motion_vals: list[float] = []
    abs_diffs: list[float] = []
    motion_times: list[float] = []
    for i in range(1, len(small_grays)):
        g0, g1 = small_grays[i - 1], small_grays[i]
        ad = float(np.mean(cv2.absdiff(g0, g1)) / 255.0)
        abs_diffs.append(ad)
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        motion_vals.append(float(np.mean(mag)))
        motion_times.append(body_frames[i][0])

    motion_arr = np.asarray(motion_vals, dtype=np.float32)
    motion_mean = float(np.mean(motion_arr))
    motion_std = float(np.std(motion_arr))
    motion_p90 = float(np.percentile(motion_arr, 90))

    hook_m_idx = [i for i, t in enumerate(motion_times) if t <= 3.0]
    body_m_idx = [i for i, t in enumerate(motion_times) if t > 3.0]
    hook_motion_mean = (
        float(np.mean(motion_arr[hook_m_idx])) if hook_m_idx else motion_mean
    )
    body_motion_mean = (
        float(np.mean(motion_arr[body_m_idx])) if body_m_idx else motion_mean
    )
    hook_to_body_motion_ratio = float(
        np.clip(hook_motion_mean / (body_motion_mean + 1e-4), 0.0, 20.0)
    )
    static_frame_ratio = float(
        np.mean((np.asarray(abs_diffs) < 0.015) & (motion_arr < 0.3))
    )

    # Visual framing & aesthetics
    lumas, sats, colorfuls, sharps, edges, cb_ratios = [], [], [], [], [], []
    hook_lumas = []
    for t, fr in body_frames:
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        luma = float(np.mean(hsv[..., 2]) / 255.0)
        sat = float(np.mean(hsv[..., 1]) / 255.0)
        lumas.append(luma)
        sats.append(sat)
        if t <= 3.0:
            hook_lumas.append(luma)

        # Hasler-Susstrunk colorfulness
        b, g, r = cv2.split(fr.astype(np.float32))
        rg = r - g
        yb = 0.5 * (r + g) - b
        cf = math.sqrt(float(np.std(rg) ** 2 + np.std(yb) ** 2)) + 0.3 * math.sqrt(
            float(np.mean(rg) ** 2 + np.mean(yb) ** 2)
        )
        colorfuls.append(cf)

        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        sharps.append(float(np.var(lap)))

        ed = cv2.Canny(gray, 80, 160)
        edges.append(float(np.mean(ed > 0)))

        # Center 50% vs border gradient energy
        gh, gw = gray.shape
        y0, y1 = gh // 4, (3 * gh) // 4
        x0, x1 = gw // 4, (3 * gw) // 4
        lap_abs = np.abs(lap)
        center_e = float(np.mean(lap_abs[y0:y1, x0:x1]))
        total_sum = float(np.sum(lap_abs))
        center_sum = float(np.sum(lap_abs[y0:y1, x0:x1]))
        border_px = max(1, gh * gw - (y1 - y0) * (x1 - x0))
        border_e = max(0.0, (total_sum - center_sum) / border_px)
        cb_ratios.append(float(np.clip(center_e / (border_e + 1e-4), 0.0, 20.0)))

    # Face detection on up to 8 SigLIP2 keyframes (faster and covers full video)
    haar = _get_haar()
    face_hits = 0
    face_in_hook = 0.0
    face_areas: list[float] = []
    n_face_checked = 0
    for idx_k, pil_img in enumerate(sig_imgs):
        gray_k = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2GRAY)
        faces = haar.detectMultiScale(gray_k, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
        n_face_checked += 1
        img_area = float(gray_k.shape[0] * gray_k.shape[1])
        if len(faces) > 0:
            face_hits += 1
            if idx_k < 3:  # t=0.5, 1.5, 3.0s
                face_in_hook = 1.0
            max_area = max(float(fw * fh) for (_, _, fw, fh) in faces)
            face_areas.append(max_area / max(1.0, img_area))
        else:
            face_areas.append(0.0)

    feat = {
        "row_idx": int(row_idx),
        "video_id": int(video_id),
        "valid_visual": 1.0,
        "video_dur_sec": _finite_float(dur),
        "aspect_ratio": _finite_float(orig_w / max(1.0, float(orig_h))),
        "is_vertical": 1.0 if orig_h > orig_w else 0.0,
        "cut_count": _finite_float(cut_count),
        "cuts_per_sec": _finite_float(cuts_per_sec),
        "hook_3s_cut_count": _finite_float(hook_3s_cut_count),
        "median_shot_len_sec": _finite_float(median_shot_len_sec),
        "shot_len_std": _finite_float(shot_len_std),
        "cut_rate_first_half_vs_second": _finite_float(cut_rate_first_half_vs_second),
        "motion_mean": _finite_float(motion_mean),
        "motion_std": _finite_float(motion_std),
        "motion_p90": _finite_float(motion_p90),
        "hook_motion_mean": _finite_float(hook_motion_mean),
        "hook_to_body_motion_ratio": _finite_float(hook_to_body_motion_ratio),
        "static_frame_ratio": _finite_float(static_frame_ratio),
        "luma_mean": _finite_float(float(np.mean(lumas))),
        "luma_std": _finite_float(float(np.std(lumas))),
        "luma_hook_mean": _finite_float(float(np.mean(hook_lumas)) if hook_lumas else float(np.mean(lumas))),
        "sat_mean": _finite_float(float(np.mean(sats))),
        "sat_std": _finite_float(float(np.std(sats))),
        "colorfulness_mean": _finite_float(float(np.mean(colorfuls))),
        "sharpness_laplacian_mean": _finite_float(float(np.mean(sharps))),
        "edge_density_mean": _finite_float(float(np.mean(edges))),
        "edge_density_std": _finite_float(float(np.std(edges))),
        "center_vs_border_energy_ratio": _finite_float(float(np.mean(cb_ratios))),
        "face_present_ratio": _finite_float(face_hits / max(1, n_face_checked)),
        "face_in_hook_3s": _finite_float(face_in_hook),
        "face_area_ratio_mean": _finite_float(float(np.mean(face_areas)) if face_areas else 0.0),
    }
    return feat, sig_imgs, kf_shard


def process_single_video(args_tuple: tuple[int, int, int, str]) -> dict[str, Any]:
    row_idx, video_id, word_count, mp4_path = args_tuple
    audio_feat, audio_shard = extract_audio_for_video(mp4_path, row_idx, video_id, word_count)
    edit_feat, sig_imgs, kf_shard = extract_visual_for_video(mp4_path, row_idx, video_id)
    return {
        "row_idx": row_idx,
        "video_id": video_id,
        "audio_feat": audio_feat,
        "audio_shard": audio_shard,
        "edit_feat": edit_feat,
        "sig_imgs": sig_imgs,
        "kf_shard": kf_shard,
    }


async def download_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    row_idx: int,
    video_id: int,
    file_name: str,
    dest_path: Path,
    max_retries: int = 6,
) -> tuple[int, bool, str]:
    url = f"{HF_VIDEO_BASE_URL}{file_name}"
    for attempt in range(max_retries):
        async with sem:
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        if len(data) < 1024:
                            return row_idx, False, "empty_or_tiny"
                        dest_path.write_bytes(data)
                        return row_idx, True, "ok"
                    elif resp.status in (429, 500, 502, 503, 504):
                        ra = resp.headers.get("Retry-After")
                        wait_s = float(ra) if ra and ra.isdigit() else (1.5 * (2**attempt) + random.uniform(0.2, 1.2))
                        wait_s = min(wait_s, 45.0)
                    else:
                        return row_idx, False, f"http_{resp.status}"
            except Exception as exc:
                wait_s = min(30.0, 1.2 * (2**attempt) + random.uniform(0.1, 0.8))
                last_err = str(exc)[:80]
        await asyncio.sleep(wait_s)
    return row_idx, False, "max_retries_exceeded"


async def download_batch(
    batch_df: pd.DataFrame, tmp_dir: Path, concurrency: int = 20
) -> dict[int, tuple[bool, str]]:
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=90, connect=20)
    connector = aiohttp.TCPConnector(limit=concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = []
        for row in batch_df.itertuples(index=False):
            dest = tmp_dir / f"{int(row.row_idx)}_{int(row.video_id)}.mp4"
            tasks.append(
                download_one(
                    session,
                    sem,
                    int(row.row_idx),
                    int(row.video_id),
                    str(row.file_name),
                    dest,
                )
            )
        results = await asyncio.gather(*tasks)
    return {r_idx: (ok, msg) for (r_idx, ok, msg) in results}


def encode_siglip2_batch(
    sig_items: list[tuple[int, list[Image.Image]]],
    processor: Any,
    model: Any,
    device: str,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Batch-encode 8-frame lists on GPU and compute mean_emb, hook_emb, visual_dynamics."""
    if not sig_items:
        return {}
    flat_imgs: list[Image.Image] = []
    row_indices: list[int] = []
    for r_idx, imgs in sig_items:
        assert len(imgs) == 8
        row_indices.append(r_idx)
        flat_imgs.extend(imgs)

    # Process in GPU sub-batches of 64 images (8 videos) to keep VRAM tiny & steady
    all_embs = []
    sub_bs = 64
    for start in range(0, len(flat_imgs), sub_bs):
        chunk = flat_imgs[start : start + sub_bs]
        inputs = processor(images=chunk, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model.get_image_features(**inputs)
            feats = out.pooler_output if hasattr(out, "pooler_output") else out
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        all_embs.append(feats.cpu().numpy())

    embs = np.concatenate(all_embs, axis=0).reshape(len(row_indices), 8, 768)
    out_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i, r_idx in enumerate(row_indices):
        e = embs[i]  # (8, 768), already L2-normalized
        mean_raw = e.mean(axis=0)
        mean_norm = mean_raw / max(1e-8, float(np.linalg.norm(mean_raw)))

        hook_raw = e[:3].mean(axis=0)
        hook_norm = hook_raw / max(1e-8, float(np.linalg.norm(hook_raw)))

        body_raw = e[3:].mean(axis=0)
        body_norm = body_raw / max(1e-8, float(np.linalg.norm(body_raw)))

        consec = np.sum(e[:-1] * e[1:], axis=-1)
        hook_vs_body = float(np.dot(hook_norm, body_norm))
        first_vs_last = float(np.dot(e[0], e[7]))
        dispersion = float(1.0 - np.mean(e @ mean_norm))

        dyn = np.array(
            [
                _finite_float(float(np.mean(consec))),
                _finite_float(float(np.min(consec))),
                _finite_float(float(np.std(consec))),
                _finite_float(hook_vs_body),
                _finite_float(first_vs_last),
                _finite_float(dispersion),
            ],
            dtype=np.float32,
        )
        out_map[r_idx] = (mean_norm.astype(np.float16), hook_norm.astype(np.float16), dyn)
    return out_map


def save_outputs(
    out_dir: Path,
    manifest_df: pd.DataFrame,
    audio_rows: dict[int, dict[str, Any]],
    edit_rows: dict[int, dict[str, Any]],
    audio_shards: dict[int, dict[str, Any]],
    kf_shards: dict[int, dict[str, Any]],
    valid_mask: np.ndarray,
    mean_emb: np.ndarray,
    hook_emb: np.ndarray,
    visual_dynamics: np.ndarray,
    failed_log: dict[int, str],
    started_ts: float,
    drive_dir: Path | None = None,
    sync_drive: bool = False,
) -> dict[str, Any]:
    n_total = len(manifest_df)
    ordered_audio = [
        audio_rows.get(int(r.row_idx), _zero_audio_row(int(r.row_idx), int(r.video_id)))
        for r in manifest_df.itertuples(index=False)
    ]
    ordered_edit = [
        edit_rows.get(int(r.row_idx), _zero_editing_row(int(r.row_idx), int(r.video_id)))
        for r in manifest_df.itertuples(index=False)
    ]
    ordered_a_shards = [
        audio_shards.get(
            int(r.row_idx),
            {
                "row_idx": int(r.row_idx),
                "video_id": int(r.video_id),
                "has_audio": False,
                "audio_codec": "ogg_opus_16k",
                "audio_bytes": b"",
            },
        )
        for r in manifest_df.itertuples(index=False)
    ]
    ordered_k_shards = [
        kf_shards.get(
            int(r.row_idx),
            {
                "row_idx": int(r.row_idx),
                "video_id": int(r.video_id),
                "valid_video": False,
                "kf_0": b"",
                "kf_1": b"",
                "kf_2": b"",
                "kf_3": b"",
            },
        )
        for r in manifest_df.itertuples(index=False)
    ]

    df_audio = pd.DataFrame(ordered_audio)
    df_edit = pd.DataFrame(ordered_edit)
    for col in AUDIO_FEATURE_COLS:
        df_audio[col] = df_audio[col].astype(np.float32)
    for col in EDITING_FEATURE_COLS:
        df_edit[col] = df_edit[col].astype(np.float32)

    p_audio = out_dir / "audio_features.parquet"
    p_edit = out_dir / "editing_motion_features.parquet"
    p_sig = out_dir / "siglip2_embeddings.npz"
    p_kf_shard = out_dir / "mm_keyframes_6412.parquet"
    p_au_shard = out_dir / "mm_audio_10s_6412.parquet"
    p_manifest = out_dir / "mm_extraction_manifest.json"

    df_audio.to_parquet(p_audio, index=False)
    df_edit.to_parquet(p_edit, index=False)

    np.savez_compressed(
        p_sig,
        row_idx=manifest_df["row_idx"].to_numpy(dtype=np.int64),
        video_id=manifest_df["video_id"].to_numpy(dtype=np.int64),
        valid_mask=valid_mask.astype(bool),
        mean_emb=mean_emb.astype(np.float16),
        hook_emb=hook_emb.astype(np.float16),
        visual_dynamics=visual_dynamics.astype(np.float32),
    )

    # Write shard parquets cleanly with explicit binary schema
    kf_schema = pa.schema(
        [
            ("row_idx", pa.int64()),
            ("video_id", pa.int64()),
            ("valid_video", pa.bool_()),
            ("kf_0", pa.binary()),
            ("kf_1", pa.binary()),
            ("kf_2", pa.binary()),
            ("kf_3", pa.binary()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(ordered_k_shards, schema=kf_schema),
        p_kf_shard,
        compression="zstd",
    )

    au_schema = pa.schema(
        [
            ("row_idx", pa.int64()),
            ("video_id", pa.int64()),
            ("has_audio", pa.bool_()),
            ("audio_codec", pa.string()),
            ("audio_bytes", pa.binary()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(ordered_a_shards, schema=au_schema),
        p_au_shard,
        compression="zstd",
    )

    n_valid_visual = int(np.sum(valid_mask))
    n_valid_audio = int(df_audio["has_audio"].sum())
    n_kf_shard = int(sum(1 for x in ordered_k_shards if x["valid_video"]))
    n_au_shard = int(sum(1 for x in ordered_a_shards if x["has_audio"]))

    summary = {
        "total_rows": int(n_total),
        "processed_rows": int(len(edit_rows)),
        "valid_visual_count": n_valid_visual,
        "valid_visual_coverage": round(n_valid_visual / max(1, n_total), 6),
        "valid_audio_count": n_valid_audio,
        "valid_audio_coverage": round(n_valid_audio / max(1, n_total), 6),
        "gemma_keyframe_shard_valid": n_kf_shard,
        "gemma_audio_shard_valid": n_au_shard,
        "failed_count": len(failed_log),
        "failed_samples": dict(list(failed_log.items())[:50]),
        "elapsed_sec": round(time.time() - started_ts, 2),
        "byte_sizes": {
            "audio_features.parquet": os.path.getsize(p_audio),
            "editing_motion_features.parquet": os.path.getsize(p_edit),
            "siglip2_embeddings.npz": os.path.getsize(p_sig),
            "mm_keyframes_6412.parquet": os.path.getsize(p_kf_shard),
            "mm_audio_10s_6412.parquet": os.path.getsize(p_au_shard),
        },
        "nan_inf_checks": {
            "audio_nonfinite": int(
                (~np.isfinite(df_audio[AUDIO_FEATURE_COLS].to_numpy())).sum()
            ),
            "editing_nonfinite": int(
                (~np.isfinite(df_edit[EDITING_FEATURE_COLS].to_numpy())).sum()
            ),
            "siglip2_mean_nonfinite": int((~np.isfinite(mean_emb)).sum()),
            "siglip2_hook_nonfinite": int((~np.isfinite(hook_emb)).sum()),
            "siglip2_dyn_nonfinite": int((~np.isfinite(visual_dynamics)).sum()),
        },
    }
    p_manifest.write_text(json.dumps(summary, indent=2))
    summary["byte_sizes"]["mm_extraction_manifest.json"] = os.path.getsize(p_manifest)
    p_manifest.write_text(json.dumps(summary, indent=2))

    if sync_drive and drive_dir is not None and drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        for p in [p_audio, p_edit, p_sig, p_kf_shard, p_au_shard, p_manifest]:
            shutil.copy2(p, drive_dir / p.name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="/content/tinyvir_phase2")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/tinyvir/phase2")
    parser.add_argument("--tmp-dir", type=str, default="/content/tmp_mp4_batch")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=256)
    parser.add_argument("--download-workers", type=int, default=20)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="0 = all rows")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    started = time.time()
    cv2.setNumThreads(1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    drive_path = Path(args.drive_dir)
    drive_dir: Path | None = drive_path if Path("/content/drive/MyDrive").exists() else None
    print(f"[setup] out_dir={out_dir} drive_mounted={drive_dir is not None}")

    manifest_df = pd.read_parquet(args.manifest)
    if args.limit > 0:
        manifest_df = manifest_df.iloc[: args.limit].copy().reset_index(drop=True)
    n_total = len(manifest_df)
    print(f"[setup] manifest rows={n_total}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[setup] loading google/siglip2-base-patch16-224 on {device}...")
    processor = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")
    sig_model = (
        AutoModel.from_pretrained(
            "google/siglip2-base-patch16-224",
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        .to(device)
        .eval()
    )

    audio_rows: dict[int, dict[str, Any]] = {}
    edit_rows: dict[int, dict[str, Any]] = {}
    audio_shards: dict[int, dict[str, Any]] = {}
    kf_shards: dict[int, dict[str, Any]] = {}
    failed_log: dict[int, str] = {}

    valid_mask = np.zeros(n_total, dtype=bool)
    mean_emb = np.zeros((n_total, 768), dtype=np.float16)
    hook_emb = np.zeros((n_total, 768), dtype=np.float16)
    visual_dynamics = np.zeros((n_total, 6), dtype=np.float32)

    ckpt_done_file = out_dir / "checkpoint_state.json"
    done_row_indices: set[int] = set()
    if args.resume and ckpt_done_file.exists():
        print("[resume] loading existing checkpoint files...")
        state = json.loads(ckpt_done_file.read_text())
        done_row_indices = set(state.get("done_row_indices", []))
        failed_log = {int(k): v for k, v in state.get("failed_log", {}).items()}
        if (out_dir / "audio_features.parquet").exists():
            for rec in pd.read_parquet(out_dir / "audio_features.parquet").to_dict("records"):
                if int(rec["row_idx"]) in done_row_indices:
                    audio_rows[int(rec["row_idx"])] = rec
        if (out_dir / "editing_motion_features.parquet").exists():
            for rec in pd.read_parquet(out_dir / "editing_motion_features.parquet").to_dict("records"):
                if int(rec["row_idx"]) in done_row_indices:
                    edit_rows[int(rec["row_idx"])] = rec
        if (out_dir / "mm_audio_10s_6412.parquet").exists():
            for rec in pd.read_parquet(out_dir / "mm_audio_10s_6412.parquet").to_dict("records"):
                if int(rec["row_idx"]) in done_row_indices:
                    audio_shards[int(rec["row_idx"])] = rec
        if (out_dir / "mm_keyframes_6412.parquet").exists():
            for rec in pd.read_parquet(out_dir / "mm_keyframes_6412.parquet").to_dict("records"):
                if int(rec["row_idx"]) in done_row_indices:
                    kf_shards[int(rec["row_idx"])] = rec
        if (out_dir / "siglip2_embeddings.npz").exists():
            npz = np.load(out_dir / "siglip2_embeddings.npz")
            valid_mask[: len(npz["valid_mask"])] = npz["valid_mask"]
            mean_emb[: len(npz["mean_emb"])] = npz["mean_emb"]
            hook_emb[: len(npz["hook_emb"])] = npz["hook_emb"]
            visual_dynamics[: len(npz["visual_dynamics"])] = npz["visual_dynamics"]
        print(f"[resume] restored {len(done_row_indices)} rows")

    # Map row_idx -> position in manifest_df
    pos_map = {int(r.row_idx): idx for idx, r in enumerate(manifest_df.itertuples(index=False))}

    processed_since_ckpt = 0
    with ThreadPoolExecutor(max_workers=args.cpu_workers) as cpu_pool:
        for batch_start in range(0, n_total, args.batch_size):
            batch_df = manifest_df.iloc[batch_start : batch_start + args.batch_size]
            todo_df = batch_df[~batch_df["row_idx"].isin(done_row_indices)]
            if len(todo_df) == 0:
                continue

            b_t0 = time.time()
            dl_status = asyncio.run(
                download_batch(todo_df, tmp_dir, concurrency=args.download_workers)
            )
            dl_t = time.time() - b_t0
            print(
                f"[batch {batch_start//args.batch_size + 1}] downloaded {sum(1 for v in dl_status.values() if v[0])}/{len(todo_df)} in {dl_t:.1f}s",
                flush=True,
            )

            cpu_tasks = []
            for row in todo_df.itertuples(index=False):
                r_idx = int(row.row_idx)
                vid = int(row.video_id)
                ok, msg = dl_status[r_idx]
                mp4_p = tmp_dir / f"{r_idx}_{vid}.mp4"
                if ok and mp4_p.exists():
                    cpu_tasks.append((r_idx, vid, int(row.word_count), str(mp4_p)))
                else:
                    failed_log[r_idx] = msg
                    audio_rows[r_idx] = _zero_audio_row(r_idx, vid)
                    edit_rows[r_idx] = _zero_editing_row(r_idx, vid)
                    done_row_indices.add(r_idx)

            sig_items: list[tuple[int, list[Image.Image]]] = []
            if cpu_tasks:
                for res in cpu_pool.map(process_single_video, cpu_tasks):
                    r_idx = res["row_idx"]
                    audio_rows[r_idx] = res["audio_feat"]
                    edit_rows[r_idx] = res["edit_feat"]
                    audio_shards[r_idx] = res["audio_shard"]
                    kf_shards[r_idx] = res["kf_shard"]
                    if res["sig_imgs"] is not None:
                        sig_items.append((r_idx, res["sig_imgs"]))
                    else:
                        failed_log[r_idx] = "cv2_decode_failed"
                    done_row_indices.add(r_idx)

            # Encode SigLIP2 embeddings on GPU
            sig_map = encode_siglip2_batch(sig_items, processor, sig_model, device)
            for r_idx, (m_emb, h_emb, dyn) in sig_map.items():
                pos = pos_map[r_idx]
                valid_mask[pos] = True
                mean_emb[pos] = m_emb
                hook_emb[pos] = h_emb
                visual_dynamics[pos] = dyn

            # Immediately delete all raw MP4s from this batch
            for f in tmp_dir.glob("*.mp4"):
                try:
                    f.unlink()
                except OSError:
                    pass

            processed_since_ckpt += len(todo_df)
            total_done = len(done_row_indices)
            b_dt = time.time() - b_t0
            n_ok = len(sig_map)
            print(
                f"[batch {batch_start//args.batch_size + 1}/{(n_total + args.batch_size - 1)//args.batch_size}] "
                f"done={total_done}/{n_total} batch_ok={n_ok}/{len(todo_df)} "
                f"dl={dl_t:.1f}s total={b_dt:.1f}s valid_vis={int(valid_mask.sum())} fail={len(failed_log)}",
                flush=True,
            )

            if processed_since_ckpt >= args.checkpoint_every or total_done >= n_total:
                is_final = total_done >= n_total
                summary = save_outputs(
                    out_dir,
                    manifest_df,
                    audio_rows,
                    edit_rows,
                    audio_shards,
                    kf_shards,
                    valid_mask,
                    mean_emb,
                    hook_emb,
                    visual_dynamics,
                    failed_log,
                    started,
                    drive_dir=drive_dir,
                    sync_drive=is_final,
                )
                ckpt_done_file.write_text(
                    json.dumps(
                        {
                            "done_row_indices": sorted(done_row_indices),
                            "failed_log": failed_log,
                        }
                    )
                )
                processed_since_ckpt = 0
                print(
                    f"[checkpoint] saved at {total_done}/{n_total} | vis_cov={summary['valid_visual_coverage']:.4f} "
                    f"aud_cov={summary['valid_audio_coverage']:.4f} nonfinite={summary['nan_inf_checks']}",
                    flush=True,
                )
                if total_done >= 256 and len(failed_log) / total_done > 0.10:
                    raise RuntimeError(
                        f"Aborting: failure rate {len(failed_log)}/{total_done} (>10%) exceeded threshold!"
                    )

    print("[done] Extraction finished!", flush=True)


if __name__ == "__main__":
    main()
