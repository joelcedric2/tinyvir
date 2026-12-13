#!/usr/bin/env python3
"""Build the Phase-1 System-1 TikTok Viral Script dataset, embeddings, pairs, and Colab shards.

Strict Input-Only Rule:
    Model inputs may ONLY use `clean_transcript` and text-derived features
    (`word_count`, `est_duration_sec`). Metadata such as `hashtags`, `description`,
    `creator`, `date_posted`, `sticker_text`, and `duration_ms` are NEVER included
    as model input features (`creator` and `duration_ms` are kept only for
    creator-disjoint splitting and duration-bucket target normalization).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

os.environ.setdefault("HF_HOME", "/home/cedricjoel2/virality-s1/.hf_cache")
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.stats import rankdata

# Non-speech ASR tags to strip while preserving natural spoken punctuation
ASR_TAG_RE = re.compile(
    r"\[(?i:music|applause|laughter|cheering|blank|silence|inaudible|noise|singing|sound|sfx|bleep|crosstalk|foreign|unintelligible)[^\]]*\]"
)
WHITESPACE_RE = re.compile(r"\s+")

DURATION_BUCKETS = ("<15s", "15-30s", "30-120s", ">120s")


def parse_json_dict(val: Any) -> dict[str, Any]:
    """Safely parse a JSON string into a dict, returning {} on failure."""
    if isinstance(val, dict):
        return val
    if not isinstance(val, str) or not val.strip():
        return {}
    try:
        parsed = json.loads(val)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def clean_transcript_text(text: Any) -> str:
    """Remove non-speech ASR tags and normalize whitespace while preserving punctuation."""
    if not isinstance(text, str):
        return ""
    cleaned = ASR_TAG_RE.sub(" ", text)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def assign_duration_bucket(duration_ms: float | int) -> str:
    """Map duration in milliseconds into one of the four audit/normalization buckets."""
    sec = float(duration_ms) / 1000.0
    if sec < 15.0:
        return "<15s"
    if sec < 30.0:
        return "15-30s"
    if sec <= 120.0:
        return "30-120s"
    return ">120s"


def rank_percentile(values: np.ndarray) -> np.ndarray:
    """Compute rank-percentile in [0, 1] using average ranks for ties."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.float32)
    if n == 1:
        return np.array([0.5], dtype=np.float32)
    ranks = rankdata(values, method="average")
    return ((ranks - 1.0) / (n - 1.0)).astype(np.float32)


def check_hf_phase15_datasets() -> dict[str, Any]:
    """Run a quick HF API metadata check for candidate Phase 1.5 spoken-word datasets."""
    candidates = [
        "Shofo/shofo-talking-head-en",
        "mxmprhd/youtube-shorts-dataset",
        "TornadoLabs/youtube-shorts-dataset",
        "datasocial/tiktok-5.6B-videos",
    ]
    results: dict[str, Any] = {}
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        for repo in candidates:
            try:
                info = api.dataset_info(repo, timeout=10)
                results[repo] = {
                    "id": info.id,
                    "gated": info.gated,
                    "private": info.private,
                    "downloads": info.downloads,
                    "likes": info.likes,
                    "size_tags": [t for t in (info.tags or []) if "size" in t or "language" in t],
                }
            except Exception as exc:
                results[repo] = {"error": str(exc)}
    except Exception as exc:
        results["error"] = str(exc)

    results["recommendation"] = (
        "Shofo/shofo-talking-head-en (1K-10K EN talking-head videos) is auto-gated (requires HF login + terms acceptance). "
        "Among ungated corpora, mxmprhd/youtube-shorts-dataset (1,077 EN Shorts across 19 categories, metadata-only requiring yt-dlp) "
        "and TornadoLabs/youtube-shorts-dataset (48 hosted videos / 32 subtitle files) are small; "
        "for Phase 1.5 scaling without gating, combining Cedric's YouTube export + cross-niche YouTube Shorts benchmark or accepting Shofo/shofo-talking-head-en gating is recommended."
    )
    return results


def audit_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Audit all rows of shofo_metadata.parquet and return a JSON-serializable summary."""
    total_rows = int(len(df))
    transcript_non_empty = int((df["transcript"].fillna("").astype(str).str.strip() != "").sum())
    is_ad_false = int((df["is_ad"] == False).sum())  # noqa: E712

    lang_parsed = df["language"].map(parse_json_dict)
    orig_audio_lang = lang_parsed.map(lambda d: d.get("original_audio_language"))
    desc_lang = lang_parsed.map(lambda d: d.get("desc_language"))

    eng_parsed = df["engagement_metrics"].map(parse_json_dict)
    valid_eng_json = eng_parsed.map(lambda d: "play_count" in d and d.get("play_count") is not None)
    play_count = pd.to_numeric(eng_parsed.map(lambda d: d.get("play_count")), errors="coerce")
    play_ge_500 = int((play_count >= 500).sum())

    buckets = df["duration_ms"].fillna(-1).map(assign_duration_bucket)
    bucket_counts = {b: int((buckets == b).sum()) for b in DURATION_BUCKETS}

    creators_norm = df["creator"].fillna("").astype(str).str.strip()
    unique_non_empty_creators = int(creators_norm[creators_norm != ""].nunique())
    null_or_empty_creators = int((creators_norm == "").sum())

    cleaned_t = df["transcript"].map(clean_transcript_text)
    wc_all_nonempty = cleaned_t[cleaned_t != ""].str.split().str.len()
    en_mask = orig_audio_lang.fillna("").astype(str).str.lower().str.startswith("en") & (cleaned_t != "")
    wc_en = cleaned_t[en_mask].str.split().str.len()

    def wc_stats(series: pd.Series) -> dict[str, float | int]:
        if len(series) == 0:
            return {"count": 0}
        qs = series.quantile([0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]).to_dict()
        return {
            "count": int(len(series)),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "quantiles": {str(k): float(v) for k, v in qs.items()},
        }

    return {
        "total_rows": total_rows,
        "non_empty_transcript": transcript_non_empty,
        "is_ad_false": is_ad_false,
        "valid_engagement_json": int(valid_eng_json.sum()),
        "play_count_ge_500": play_ge_500,
        "duration_buckets_all": bucket_counts,
        "unique_non_empty_creators_all": unique_non_empty_creators,
        "null_or_empty_creators_all": null_or_empty_creators,
        "original_audio_language_counts": {
            str(k): int(v) for k, v in orig_audio_lang.fillna("null").value_counts().head(25).items()
        },
        "desc_language_top15": {
            str(k): int(v) for k, v in desc_lang.fillna("null").value_counts().head(15).items()
        },
        "word_count_nonempty_transcript": wc_stats(wc_all_nonempty),
        "word_count_english_transcript": wc_stats(wc_en),
    }


def filter_and_compute_targets(df: pd.DataFrame, m_smooth: float = 2000.0) -> pd.DataFrame:
    """Filter for script-only English spoken videos and compute 5 multi-head Bayesian targets."""
    lang_parsed = df["language"].map(parse_json_dict)
    orig_lang = lang_parsed.map(lambda d: d.get("original_audio_language"))
    is_en_audio = orig_lang.fillna("").astype(str).str.lower().str.startswith("en")

    eng_parsed = df["engagement_metrics"].map(parse_json_dict)
    valid_eng = eng_parsed.map(
        lambda d: all(k in d and d.get(k) is not None for k in ("play_count", "like_count", "comment_count", "share_count", "collect_count"))
    )

    clean_t = df["transcript"].map(clean_transcript_text)
    word_count = clean_t.str.split().str.len()

    play_count_raw = pd.to_numeric(eng_parsed.map(lambda d: d.get("play_count")), errors="coerce")

    mask = (
        (df["is_ad"] == False)  # noqa: E712
        & valid_eng
        & (play_count_raw >= 500)
        & is_en_audio
        & (clean_t != "")
        & (word_count >= 35)
        & (word_count <= 550)
        & (df["duration_ms"] > 0)
    )

    filtered = df.loc[mask, ["video_id", "creator", "duration_ms"]].copy()
    filtered["clean_transcript"] = clean_t.loc[mask].values
    filtered["word_count"] = word_count.loc[mask].astype(np.int32).values
    filtered["est_duration_sec"] = (filtered["word_count"].astype(np.float32) / 2.6).astype(np.float32)
    filtered["in_target_30_120s"] = filtered["duration_ms"].between(30000, 120000).values
    filtered["duration_bucket"] = filtered["duration_ms"].map(assign_duration_bucket).values

    # Normalize creator identifier (null/empty -> unique per video_id)
    creator_clean = filtered["creator"].fillna("").astype(str).str.strip()
    filtered["creator_group"] = np.where(
        creator_clean != "",
        creator_clean,
        "__anon_" + filtered["video_id"].astype(str),
    )

    eng_sub = eng_parsed.loc[mask]
    for col in ("play_count", "like_count", "comment_count", "share_count", "collect_count"):
        filtered[col] = pd.to_numeric(eng_sub.map(lambda d: d[col]), errors="raise").astype(np.float64).values
    filtered["whatsapp_share_count"] = (
        pd.to_numeric(eng_sub.map(lambda d: d.get("whatsapp_share_count", 0) or 0), errors="coerce")
        .fillna(0.0)
        .astype(np.float64)
        .values
    )

    filtered = filtered.reset_index(drop=True)

    if len(filtered) < 3000:
        raise RuntimeError(f"BLOCKER: <3000 usable scripts (found {len(filtered)})")

    plays = filtered["play_count"].to_numpy(dtype=np.float64)
    p0_comment = float((filtered["comment_count"].to_numpy() / plays).mean())
    p0_share = float(((filtered["share_count"].to_numpy() + filtered["whatsapp_share_count"].to_numpy()) / plays).mean())
    p0_save = float((filtered["collect_count"].to_numpy() / plays).mean())
    p0_like = float((filtered["like_count"].to_numpy() / plays).mean())

    filtered["comment_rate"] = ((filtered["comment_count"] + m_smooth * p0_comment) / (plays + m_smooth)).astype(np.float32)
    filtered["share_rate"] = ((filtered["share_count"] + filtered["whatsapp_share_count"] + m_smooth * p0_share) / (plays + m_smooth)).astype(np.float32)
    filtered["save_rate"] = ((filtered["collect_count"] + m_smooth * p0_save) / (plays + m_smooth)).astype(np.float32)
    filtered["like_rate"] = ((filtered["like_count"] + m_smooth * p0_like) / (plays + m_smooth)).astype(np.float32)

    filtered["log1p_comment_rate"] = np.log1p(filtered["comment_rate"] * 1000.0).astype(np.float32)
    filtered["log1p_share_rate"] = np.log1p(filtered["share_rate"] * 1000.0).astype(np.float32)
    filtered["log1p_save_rate"] = np.log1p(filtered["save_rate"] * 1000.0).astype(np.float32)
    filtered["log1p_like_rate"] = np.log1p(filtered["like_rate"] * 1000.0).astype(np.float32)

    filtered["y_comment"] = rank_percentile(filtered["comment_rate"].to_numpy())
    filtered["y_share"] = rank_percentile(filtered["share_rate"].to_numpy())
    filtered["y_save"] = rank_percentile(filtered["save_rate"].to_numpy())
    filtered["y_like"] = rank_percentile(filtered["like_rate"].to_numpy())

    # Duration-bucket-normalized log10(play_count) rank-percentile
    log_plays = np.log10(plays)
    y_reach = np.zeros(len(filtered), dtype=np.float32)
    for bucket in DURATION_BUCKETS:
        b_idx = np.where(filtered["duration_bucket"].to_numpy() == bucket)[0]
        if len(b_idx) > 0:
            y_reach[b_idx] = rank_percentile(log_plays[b_idx])
    filtered["y_reach"] = y_reach

    filtered["y_composite"] = (
        0.35 * filtered["y_comment"]
        + 0.25 * filtered["y_share"]
        + 0.15 * filtered["y_save"]
        + 0.15 * filtered["y_reach"]
        + 0.10 * filtered["y_like"]
    ).astype(np.float32)

    filtered.attrs["p0"] = {
        "comment": p0_comment,
        "share": p0_share,
        "save": p0_save,
        "like": p0_like,
    }
    return filtered


def assign_creator_disjoint_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign deterministic creator-disjoint 80/10/10 train/val/test splits."""
    counts = df["creator_group"].value_counts()
    creators = sorted(counts.index.tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(creators)

    total_rows = len(df)
    targets = {"train": 0.80, "val": 0.10, "test": 0.10}
    assigned_rows = {"train": 0, "val": 0, "test": 0}
    creator_to_split: dict[str, str] = {}

    for creator in creators:
        # Pick split with largest deficit relative to target fraction
        best_split = max(
            targets.keys(),
            key=lambda s: targets[s] - (assigned_rows[s] / total_rows),
        )
        creator_to_split[creator] = best_split
        assigned_rows[best_split] += int(counts[creator])

    df = df.copy()
    df["split"] = df["creator_group"].map(creator_to_split)

    # Sort deterministically by split order + video_id, then assign contiguous row_idx
    split_order = {"train": 0, "val": 1, "test": 2}
    df["_split_ord"] = df["split"].map(split_order)
    df = df.sort_values(["_split_ord", "video_id"]).drop(columns=["_split_ord"]).reset_index(drop=True)
    df["row_idx"] = np.arange(len(df), dtype=np.int32)

    train_creators = set(df.loc[df["split"] == "train", "creator_group"])
    val_creators = set(df.loc[df["split"] == "val", "creator_group"])
    test_creators = set(df.loc[df["split"] == "test", "creator_group"])
    assert train_creators & val_creators == set(), "Creator overlap between train and val!"
    assert train_creators & test_creators == set(), "Creator overlap between train and test!"
    assert val_creators & test_creators == set(), "Creator overlap between val and test!"

    return df


def compute_bge_embeddings(
    texts: list[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 64,
) -> np.ndarray:
    """Embed clean transcripts in FP32 on GPU (or CPU fallback) with L2 normalization."""
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[embed] Loading {model_name} on {device} (FP32)...")
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    assert embeddings.shape == (len(texts), 384), f"Unexpected embedding shape: {embeddings.shape}"
    assert not np.isnan(embeddings).any(), "NaNs found in embeddings!"
    return embeddings


def build_pairs_for_split(
    df_split: pd.DataFrame,
    embeddings: np.ndarray,
    target_total: int,
    same_topic_frac: float = 0.60,
    top_k: int = 50,
    min_sim: float = 0.55,
    min_gap: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct hard same-topic (~60%) and cross-topic (~40%) pairs within a single split."""
    rng = np.random.default_rng(seed)
    idx_global = df_split["row_idx"].to_numpy(dtype=np.int32)
    n = len(idx_global)
    y_comp = df_split["y_composite"].to_numpy(dtype=np.float32)
    creators = df_split["creator_group"].to_numpy()

    emb_split = embeddings[idx_global]  # (n, 384), already L2-normalized
    sim_mat = emb_split @ emb_split.T
    np.fill_diagonal(sim_mat, -2.0)

    k_eff = min(top_k, n - 1)
    # Partition top-k indices per row
    top_indices = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[:, :k_eff]

    # Collect unique undirected candidate pairs (u < v in local split index)
    diff_creator_pairs: list[tuple[int, int, float, float]] = []
    same_creator_pairs: list[tuple[int, int, float, float]] = []
    seen_undirected: set[tuple[int, int]] = set()

    for i in range(n):
        nbrs = top_indices[i]
        # Sort neighbors by descending similarity
        nbrs = nbrs[np.argsort(-sim_mat[i, nbrs])]
        for j in nbrs:
            j_int = int(j)
            sim = float(sim_mat[i, j_int])
            if sim < min_sim:
                break
            gap = float(abs(y_comp[i] - y_comp[j_int]))
            if gap < min_gap:
                continue
            u, v = (i, j_int) if i < j_int else (j_int, i)
            if (u, v) in seen_undirected:
                continue
            seen_undirected.add((u, v))
            if creators[u] == creators[v]:
                same_creator_pairs.append((u, v, sim, gap))
            else:
                diff_creator_pairs.append((u, v, sim, gap))

    target_same = int(round(target_total * same_topic_frac))
    rng.shuffle(diff_creator_pairs)
    rng.shuffle(same_creator_pairs)

    # Prefer different-creator pairs, include within-creator pairs where available
    chosen_same: list[tuple[int, int, float, float, str]] = []
    # Reserve up to 15% of same-topic budget for available same-creator pairs (strong style-controlled signal)
    n_same_creator_take = min(len(same_creator_pairs), max(1, int(0.15 * target_same)))
    n_diff_take = min(len(diff_creator_pairs), target_same - n_same_creator_take)
    for u, v, sim, gap in diff_creator_pairs[:n_diff_take]:
        chosen_same.append((u, v, sim, gap, "same_topic"))
    for u, v, sim, gap in same_creator_pairs[:n_same_creator_take]:
        chosen_same.append((u, v, sim, gap, "same_creator"))

    # Top up from whichever pool remains if needed
    if len(chosen_same) < target_same:
        rem = target_same - len(chosen_same)
        for u, v, sim, gap in diff_creator_pairs[n_diff_take : n_diff_take + rem]:
            chosen_same.append((u, v, sim, gap, "same_topic"))
    if len(chosen_same) < target_same:
        rem = target_same - len(chosen_same)
        for u, v, sim, gap in same_creator_pairs[n_same_creator_take : n_same_creator_take + rem]:
            chosen_same.append((u, v, sim, gap, "same_creator"))

    # Cross-topic pairs (~40% of total, or proportional if same-topic pool is smaller)
    target_cross = target_total - len(chosen_same)
    chosen_cross: list[tuple[int, int, float, float, str]] = []
    attempts = 0
    max_attempts = max(target_cross * 25, 200_000)

    while len(chosen_cross) < target_cross and attempts < max_attempts:
        batch = min(65536, max_attempts - attempts)
        attempts += batch
        u_arr = rng.integers(0, n, size=batch)
        v_arr = rng.integers(0, n, size=batch)
        valid = u_arr != v_arr
        u_arr = u_arr[valid]
        v_arr = v_arr[valid]
        gaps = np.abs(y_comp[u_arr] - y_comp[v_arr])
        ok = gaps >= min_gap
        u_arr = u_arr[ok]
        v_arr = v_arr[ok]
        gaps = gaps[ok]
        sims = np.sum(emb_split[u_arr] * emb_split[v_arr], axis=1)
        # Keep true cross-topic (< min_sim) when possible
        cross_ok = sims < min_sim
        for u_val, v_val, s_val, g_val in zip(
            u_arr[cross_ok].tolist(),
            v_arr[cross_ok].tolist(),
            sims[cross_ok].tolist(),
            gaps[cross_ok].tolist(),
        ):
            u_ord, v_ord = (u_val, v_val) if u_val < v_val else (v_val, u_val)
            if (u_ord, v_ord) in seen_undirected:
                continue
            seen_undirected.add((u_ord, v_ord))
            chosen_cross.append((u_ord, v_ord, float(s_val), float(g_val), "cross_topic"))
            if len(chosen_cross) >= target_cross:
                break

    all_pairs = chosen_same + chosen_cross
    rng.shuffle(all_pairs)

    # Randomly flip (A, B) orientation 50/50 to eliminate positional bias
    flip = rng.random(len(all_pairs)) < 0.5
    local_a = np.array([p[1] if fl else p[0] for p, fl in zip(all_pairs, flip)], dtype=np.int32)
    local_b = np.array([p[0] if fl else p[1] for p, fl in zip(all_pairs, flip)], dtype=np.int32)
    sims_out = np.array([p[2] for p in all_pairs], dtype=np.float32)
    gaps_out = np.array([p[3] for p in all_pairs], dtype=np.float32)
    types_out = [p[4] for p in all_pairs]

    df_reset = df_split.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "row_idx_a": df_reset["row_idx"].to_numpy(dtype=np.int32)[local_a],
            "row_idx_b": df_reset["row_idx"].to_numpy(dtype=np.int32)[local_b],
            "video_id_a": df_reset["video_id"].to_numpy(dtype=np.int64)[local_a],
            "video_id_b": df_reset["video_id"].to_numpy(dtype=np.int64)[local_b],
            "pair_type": types_out,
            "cosine_sim": sims_out,
            "gap": gaps_out,
            "in_target_30_120s_a": df_reset["in_target_30_120s"].to_numpy(dtype=bool)[local_a],
            "in_target_30_120s_b": df_reset["in_target_30_120s"].to_numpy(dtype=bool)[local_b],
        }
    )

    for head in ("composite", "comment", "share", "save", "like", "reach"):
        col = f"y_{head}"
        ya = df_reset[col].to_numpy(dtype=np.float32)[local_a]
        yb = df_reset[col].to_numpy(dtype=np.float32)[local_b]
        out[f"{col}_a"] = ya
        out[f"{col}_b"] = yb
        out[f"delta_{head}"] = (ya - yb).astype(np.float32)
        out[f"label_{head}"] = (ya > yb).astype(np.float32)

    return out


def build_colab_shards(
    scripts_df: pd.DataFrame,
    pairs_by_split: dict[str, pd.DataFrame],
    shards_dir: Path,
    target_shard_mb: float = 80.0,
) -> dict[str, Any]:
    """Export self-contained sharded parquet files + manifest.json for Google Drive / Colab TPU."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shard files if re-running
    for old_file in shards_dir.glob("*.parquet"):
        old_file.unlink()

    # Save script-only master table (strictly text + targets + split, no metadata leaks)
    script_cols = [
        "row_idx",
        "video_id",
        "split",
        "clean_transcript",
        "word_count",
        "est_duration_sec",
        "in_target_30_120s",
        "y_comment",
        "y_share",
        "y_save",
        "y_like",
        "y_reach",
        "y_composite",
    ]
    scripts_path = shards_dir / "tiktok_scripts_colab.parquet"
    scripts_df[script_cols].to_parquet(scripts_path, index=False)

    # Lookup arrays indexed by row_idx for fast denormalization into pair shards
    texts = scripts_df.sort_values("row_idx")["clean_transcript"].to_numpy()
    wcs = scripts_df.sort_values("row_idx")["word_count"].to_numpy(dtype=np.int32)
    durs = scripts_df.sort_values("row_idx")["est_duration_sec"].to_numpy(dtype=np.float32)

    shard_records: list[dict[str, Any]] = []
    for split_name, pdf in pairs_by_split.items():
        ia = pdf["row_idx_a"].to_numpy(dtype=np.int32)
        ib = pdf["row_idx_b"].to_numpy(dtype=np.int32)
        enriched = pdf.copy()
        enriched["clean_transcript_a"] = texts[ia]
        enriched["clean_transcript_b"] = texts[ib]
        enriched["word_count_a"] = wcs[ia]
        enriched["word_count_b"] = wcs[ib]
        enriched["est_duration_sec_a"] = durs[ia]
        enriched["est_duration_sec_b"] = durs[ib]

        # Estimate uncompressed/compressed bytes to shard cleanly (~50-150 MB per shard)
        approx_mem_mb = float(enriched.memory_usage(deep=True).sum()) / (1024 * 1024)
        n_shards = max(1, int(np.ceil(approx_mem_mb / (target_shard_mb * 1.6))))
        if split_name == "train":
            n_shards = max(2, n_shards)

        chunk_size = int(np.ceil(len(enriched) / n_shards))
        for s_idx in range(n_shards):
            start = s_idx * chunk_size
            end = min(len(enriched), (s_idx + 1) * chunk_size)
            if start >= end:
                continue
            fname = f"pairs_{split_name}_shard_{s_idx:02d}.parquet"
            out_path = shards_dir / fname
            enriched.iloc[start:end].to_parquet(out_path, index=False)
            size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
            shard_records.append(
                {
                    "file": fname,
                    "split": split_name,
                    "rows": int(end - start),
                    "size_mb": size_mb,
                }
            )

    manifest = {
        "created_by": "build_tiktok_dataset.py",
        "strict_input_only_fields": ["clean_transcript_a", "clean_transcript_b", "word_count_a", "word_count_b", "est_duration_sec_a", "est_duration_sec_b"],
        "target_heads": ["y_comment", "y_share", "y_save", "y_like", "y_reach", "y_composite"],
        "composite_weights": {"y_comment": 0.35, "y_share": 0.25, "y_save": 0.15, "y_reach": 0.15, "y_like": 0.10},
        "scripts_file": {
            "file": scripts_path.name,
            "rows": int(len(scripts_df)),
            "size_mb": round(scripts_path.stat().st_size / (1024 * 1024), 2),
        },
        "pair_shards": shard_records,
        "total_size_mb": round(
            scripts_path.stat().st_size / (1024 * 1024) + sum(r["size_mb"] for r in shard_records),
            2,
        ),
    }
    (shards_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Phase-1 TikTok script dataset & pair pipeline.")
    parser.add_argument("--raw-parquet", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/raw/shofo_metadata.parquet"))
    parser.add_argument("--processed-dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/processed"))
    parser.add_argument("--shards-dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/colab_shards"))
    parser.add_argument("--train-pairs", type=int, default=200_000)
    parser.add_argument("--val-pairs", type=int, default=20_000)
    parser.add_argument("--test-pairs", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-hf-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", "/home/cedricjoel2/virality-s1/.hf_cache")
    args.processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] Reading {args.raw_parquet}...")
    raw_df = pd.read_parquet(args.raw_parquet)
    print(f"[audit] Auditing {len(raw_df)} rows...")
    audit = audit_raw_dataset(raw_df)
    if not args.skip_hf_check:
        print("[hf] Checking Phase 1.5 candidate datasets via HF API...")
        audit["phase_1_5_hf_check"] = check_hf_phase15_datasets()

    print("[filter] Cleaning transcripts and computing 5 multi-head Bayesian targets (m=2000)...")
    scripts_df = filter_and_compute_targets(raw_df, m_smooth=2000.0)
    scripts_df = assign_creator_disjoint_splits(scripts_df, seed=args.seed)

    # Record filtered stats into audit summary
    split_stats = {}
    for split_name in ("train", "val", "test"):
        sub = scripts_df[scripts_df["split"] == split_name]
        split_stats[split_name] = {
            "rows": int(len(sub)),
            "unique_creators": int(sub["creator_group"].nunique()),
            "in_target_30_120s": int(sub["in_target_30_120s"].sum()),
            "mean_y_composite": round(float(sub["y_composite"].mean()), 4),
        }

    audit["usable_clean_scripts"] = {
        "total_rows": int(len(scripts_df)),
        "unique_creators": int(scripts_df["creator_group"].nunique()),
        "in_target_30_120s": int(scripts_df["in_target_30_120s"].sum()),
        "duration_buckets": {
            b: int((scripts_df["duration_bucket"] == b).sum()) for b in DURATION_BUCKETS
        },
        "p0_dataset_mean_rates": scripts_df.attrs.get("p0", {}),
        "splits": split_stats,
    }

    audit_path = args.processed_dir / "audit_summary.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"[audit] Saved {audit_path} (usable scripts: {len(scripts_df)})")

    # Save tiktok_scripts.parquet (verify zero NaNs in targets)
    target_cols = ["y_comment", "y_share", "y_save", "y_like", "y_reach", "y_composite"]
    assert not scripts_df[target_cols].isna().any().any(), "NaNs detected in target columns!"
    scripts_out_cols = [
        "row_idx",
        "video_id",
        "split",
        "creator_group",
        "clean_transcript",
        "word_count",
        "est_duration_sec",
        "duration_ms",
        "duration_bucket",
        "in_target_30_120s",
        "play_count",
        "like_count",
        "comment_count",
        "share_count",
        "whatsapp_share_count",
        "collect_count",
        "comment_rate",
        "share_rate",
        "save_rate",
        "like_rate",
        "log1p_comment_rate",
        "log1p_share_rate",
        "log1p_save_rate",
        "log1p_like_rate",
        "y_comment",
        "y_share",
        "y_save",
        "y_like",
        "y_reach",
        "y_composite",
    ]
    scripts_parquet_path = args.processed_dir / "tiktok_scripts.parquet"
    scripts_df[scripts_out_cols].to_parquet(scripts_parquet_path, index=False)
    print(f"[save] Saved {scripts_parquet_path} ({len(scripts_df)} rows)")

    # Compute BGE-small embeddings aligned by row_idx
    texts_ordered = scripts_df.sort_values("row_idx")["clean_transcript"].tolist()
    embeddings = compute_bge_embeddings(texts_ordered, batch_size=args.batch_size)
    emb_path = args.processed_dir / "bge_small_embeddings.npy"
    np.save(emb_path, embeddings)
    print(f"[embed] Saved {emb_path} shape={embeddings.shape}")

    # Build pairs strictly within each split
    pair_targets = {"train": args.train_pairs, "val": args.val_pairs, "test": args.test_pairs}
    pairs_by_split: dict[str, pd.DataFrame] = {}
    pair_summary: dict[str, Any] = {}

    for split_offset, (split_name, n_target) in enumerate(pair_targets.items()):
        sub_df = scripts_df[scripts_df["split"] == split_name]
        pdf = build_pairs_for_split(
            sub_df,
            embeddings,
            target_total=n_target,
            seed=args.seed + split_offset + 1,
        )
        pairs_path = args.processed_dir / f"pairs_{split_name}.parquet"
        pdf.to_parquet(pairs_path, index=False)
        pairs_by_split[split_name] = pdf
        counts_by_type = {str(k): int(v) for k, v in pdf["pair_type"].value_counts().items()}
        pair_summary[split_name] = {
            "total_pairs": int(len(pdf)),
            "pair_types": counts_by_type,
            "mean_gap": round(float(pdf["gap"].mean()), 4),
            "mean_cosine_sim": round(float(pdf["cosine_sim"].mean()), 4),
        }
        print(f"[pairs] {split_name}: {len(pdf)} pairs -> {counts_by_type}")

    audit["pairs"] = pair_summary

    print("[shards] Building Colab TPU parquet shards...")
    manifest = build_colab_shards(scripts_df, pairs_by_split, args.shards_dir)
    audit["colab_shards"] = manifest
    audit_path.write_text(json.dumps(audit, indent=2))
    print(f"[done] Pipeline complete. Colab shards total: {manifest['total_size_mb']} MB")


if __name__ == "__main__":
    main()
