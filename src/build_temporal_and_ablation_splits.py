#!/usr/bin/env python3
"""Build strictly CPU-only temporal creator-disjoint splits, within-creator test pairs,
compression ratio accounting, and sticker_text ablation alignment.

Does NOT mutate any existing files in `/home/cedricjoel2/virality-s1/data/processed/`
and NEVER uses the GPU (safe to run concurrently while model training uses CUDA).
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WHITESPACE_RE = re.compile(r"\s+")
HF_RESOLVE_BASE = "https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small/resolve/main/"


def parse_sticker_text(val: Any) -> str:
    """Parse JSON-encoded sticker_text list/string into a clean single-line string."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, str):
        s = val.strip()
        if not s or s in ("[]", "null", "None"):
            return ""
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed = [s]
    elif isinstance(val, (list, tuple)):
        parsed = list(val)
    else:
        parsed = [str(val)]

    if not isinstance(parsed, list):
        parsed = [str(parsed)]

    parts: list[str] = []
    for item in parsed:
        if item is None:
            continue
        cleaned = WHITESPACE_RE.sub(" ", str(item)).strip()
        if cleaned:
            parts.append(cleaned)
    return " | ".join(parts)


def build_pairs_cpu(
    df_split: pd.DataFrame,
    embeddings: np.ndarray,
    target_total: int,
    same_topic_frac: float = 0.60,
    top_k: int = 50,
    min_sim: float = 0.55,
    min_gap: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct same-topic, same-creator, and cross-topic pairs within one split (CPU-only)."""
    rng = np.random.default_rng(seed)
    idx_global = df_split["row_idx"].to_numpy(dtype=np.int32)
    n = len(idx_global)
    y_comp = df_split["y_composite"].to_numpy(dtype=np.float32)
    creators = df_split["creator_group"].to_numpy()

    emb_split = embeddings[idx_global]  # (n, 384), L2-normalized
    sim_mat = emb_split @ emb_split.T
    np.fill_diagonal(sim_mat, -2.0)

    k_eff = min(top_k, n - 1)
    top_indices = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[:, :k_eff]

    diff_creator_pairs: list[tuple[int, int, float, float]] = []
    same_creator_pairs: list[tuple[int, int, float, float]] = []
    seen_undirected: set[tuple[int, int]] = set()

    for i in range(n):
        nbrs = top_indices[i]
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

    chosen_same: list[tuple[int, int, float, float, str]] = []
    n_sc = min(len(same_creator_pairs), max(1, int(0.15 * target_same))) if same_creator_pairs else 0
    n_diff = min(len(diff_creator_pairs), target_same - n_sc)
    for u, v, sim, gap in diff_creator_pairs[:n_diff]:
        chosen_same.append((u, v, sim, gap, "same_topic"))
    for u, v, sim, gap in same_creator_pairs[:n_sc]:
        chosen_same.append((u, v, sim, gap, "same_creator"))
    if len(chosen_same) < target_same:
        rem = target_same - len(chosen_same)
        for u, v, sim, gap in diff_creator_pairs[n_diff : n_diff + rem]:
            chosen_same.append((u, v, sim, gap, "same_topic"))
    if len(chosen_same) < target_same:
        rem = target_same - len(chosen_same)
        for u, v, sim, gap in same_creator_pairs[n_sc : n_sc + rem]:
            chosen_same.append((u, v, sim, gap, "same_creator"))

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
        u_arr, v_arr = u_arr[valid], v_arr[valid]
        gaps = np.abs(y_comp[u_arr] - y_comp[v_arr])
        ok = gaps >= min_gap
        u_arr, v_arr, gaps = u_arr[ok], v_arr[ok], gaps[ok]
        sims = np.sum(emb_split[u_arr] * emb_split[v_arr], axis=1)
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

    flip = rng.random(len(all_pairs)) < 0.5
    local_a = np.array([p[1] if fl else p[0] for p, fl in zip(all_pairs, flip)], dtype=np.int32)
    local_b = np.array([p[0] if fl else p[1] for p, fl in zip(all_pairs, flip)], dtype=np.int32)

    df_reset = df_split.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "row_idx_a": df_reset["row_idx"].to_numpy(dtype=np.int32)[local_a],
            "row_idx_b": df_reset["row_idx"].to_numpy(dtype=np.int32)[local_b],
            "video_id_a": df_reset["video_id"].to_numpy(dtype=np.int64)[local_a],
            "video_id_b": df_reset["video_id"].to_numpy(dtype=np.int64)[local_b],
            "pair_type": [p[4] for p in all_pairs],
            "cosine_sim": np.array([p[2] for p in all_pairs], dtype=np.float32),
            "gap": np.array([p[3] for p in all_pairs], dtype=np.float32),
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


def build_temporal_split(
    scripts_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    embeddings: np.ndarray,
    processed_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Create strict forward-in-time + creator-disjoint splits and within-split pairs."""
    merged = scripts_df.merge(raw_df[["video_id", "date_posted"]], on="video_id", how="left")
    merged["date_posted_dt"] = pd.to_datetime(merged["date_posted"], utc=True, errors="raise")

    # 75th / 87th percentiles yield ~75% train, ~9% val, ~10% test (~650 unseen test scripts >= 400)
    t_val = merged["date_posted_dt"].quantile(0.75)
    t_test = merged["date_posted_dt"].quantile(0.87)

    train_df = merged[merged["date_posted_dt"] < t_val].copy()
    train_creators = set(train_df["creator_group"])

    val_df = merged[
        (merged["date_posted_dt"] >= t_val)
        & (merged["date_posted_dt"] < t_test)
        & (~merged["creator_group"].isin(train_creators))
    ].copy()
    val_creators = set(val_df["creator_group"])

    test_df = merged[
        (merged["date_posted_dt"] >= t_test)
        & (~merged["creator_group"].isin(train_creators | val_creators))
    ].copy()
    test_creators = set(test_df["creator_group"])

    if len(test_df) < 400:
        raise RuntimeError(f"BLOCKER: temporal spread < 400 unseen-creator test videos ({len(test_df)})")

    # Strict temporal and creator-disjoint assertions
    assert train_df["date_posted_dt"].max() <= val_df["date_posted_dt"].min()
    assert val_df["date_posted_dt"].max() <= test_df["date_posted_dt"].min()
    assert train_df["date_posted_dt"].max() <= test_df["date_posted_dt"].min()
    assert train_creators & val_creators == set()
    assert train_creators & test_creators == set()
    assert val_creators & test_creators == set()

    train_df["temporal_split"] = "train"
    val_df["temporal_split"] = "val"
    test_df["temporal_split"] = "test"

    temporal_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    temporal_out_cols = [
        "row_idx",
        "video_id",
        "temporal_split",
        "split",
        "date_posted",
        "creator_group",
        "clean_transcript",
        "word_count",
        "est_duration_sec",
        "duration_ms",
        "duration_bucket",
        "in_target_30_120s",
        "y_comment",
        "y_share",
        "y_save",
        "y_like",
        "y_reach",
        "y_composite",
    ]
    temporal_path = processed_dir / "temporal_scripts.parquet"
    temporal_df[temporal_out_cols].to_parquet(temporal_path, index=False)

    pair_targets = {"train": 180_000, "val": 20_000, "test": 20_000}
    pair_stats: dict[str, Any] = {}
    for offset, (sp_name, n_target) in enumerate(pair_targets.items()):
        sub = temporal_df[temporal_df["temporal_split"] == sp_name]
        pdf = build_pairs_cpu(sub, embeddings, target_total=n_target, seed=seed + 100 + offset)
        out_p = processed_dir / f"pairs_temporal_{sp_name}.parquet"
        pdf.to_parquet(out_p, index=False)
        pair_stats[sp_name] = {
            "rows": int(len(pdf)),
            "pair_types": {str(k): int(v) for k, v in pdf["pair_type"].value_counts().items()},
            "mean_gap": round(float(pdf["gap"].mean()), 4),
        }

    return {
        "temporal_scripts_path": str(temporal_path),
        "t_val_cutoff": str(t_val),
        "t_test_cutoff": str(t_test),
        "kept_rows": int(len(temporal_df)),
        "dropped_cross_time_repeat_creator_rows": int(len(merged) - len(temporal_df)),
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "unique_creators": int(len(train_creators)),
                "min_date": str(train_df["date_posted_dt"].min()),
                "max_date": str(train_df["date_posted_dt"].max()),
            },
            "val": {
                "rows": int(len(val_df)),
                "unique_creators": int(len(val_creators)),
                "min_date": str(val_df["date_posted_dt"].min()),
                "max_date": str(val_df["date_posted_dt"].max()),
            },
            "test": {
                "rows": int(len(test_df)),
                "unique_creators": int(len(test_creators)),
                "min_date": str(test_df["date_posted_dt"].min()),
                "max_date": str(test_df["date_posted_dt"].max()),
            },
        },
        "pairs": pair_stats,
    }


def build_within_creator_test_pairs(
    scripts_df: pd.DataFrame,
    embeddings: np.ndarray,
    processed_dir: Path,
    min_gap: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build within-creator pairs across held-out (val+test) multi-video creators."""
    rng = np.random.default_rng(seed)
    held_out = scripts_df[scripts_df["split"].isin(["val", "test"])].copy()

    rows_a: list[int] = []
    rows_b: list[int] = []
    pair_sims: list[float] = []
    pair_gaps: list[float] = []
    pair_creators: list[str] = []
    pair_splits: list[str] = []

    held_out_indexed = held_out.set_index("row_idx", drop=False)

    for creator, grp in held_out.groupby("creator_group"):
        if len(grp) < 2:
            continue
        r_idx = grp["row_idx"].to_numpy(dtype=np.int32)
        y = grp["y_composite"].to_numpy(dtype=np.float32)
        sp = str(grp["split"].iloc[0])
        m = len(r_idx)
        for i in range(m):
            for j in range(i + 1, m):
                gap = float(abs(y[i] - y[j]))
                if gap < min_gap:
                    continue
                sim = float(np.dot(embeddings[r_idx[i]], embeddings[r_idx[j]]))
                if rng.random() < 0.5:
                    rows_a.append(int(r_idx[j]))
                    rows_b.append(int(r_idx[i]))
                else:
                    rows_a.append(int(r_idx[i]))
                    rows_b.append(int(r_idx[j]))
                pair_sims.append(sim)
                pair_gaps.append(gap)
                pair_creators.append(str(creator))
                pair_splits.append(sp)

    ia = np.array(rows_a, dtype=np.int32)
    ib = np.array(rows_b, dtype=np.int32)
    out = pd.DataFrame(
        {
            "row_idx_a": ia,
            "row_idx_b": ib,
            "video_id_a": held_out_indexed.loc[ia, "video_id"].to_numpy(dtype=np.int64),
            "video_id_b": held_out_indexed.loc[ib, "video_id"].to_numpy(dtype=np.int64),
            "creator_group": pair_creators,
            "source_split": pair_splits,
            "pair_type": ["within_creator"] * len(ia),
            "cosine_sim": np.array(pair_sims, dtype=np.float32),
            "gap": np.array(pair_gaps, dtype=np.float32),
            "in_target_30_120s_a": held_out_indexed.loc[ia, "in_target_30_120s"].to_numpy(dtype=bool),
            "in_target_30_120s_b": held_out_indexed.loc[ib, "in_target_30_120s"].to_numpy(dtype=bool),
        }
    )
    for head in ("composite", "comment", "share", "save", "like", "reach"):
        col = f"y_{head}"
        ya = held_out_indexed.loc[ia, col].to_numpy(dtype=np.float32)
        yb = held_out_indexed.loc[ib, col].to_numpy(dtype=np.float32)
        out[f"{col}_a"] = ya
        out[f"{col}_b"] = yb
        out[f"delta_{head}"] = (ya - yb).astype(np.float32)
        out[f"label_{head}"] = (ya > yb).astype(np.float32)

    out_path = processed_dir / "pairs_within_creator_test.parquet"
    out.to_parquet(out_path, index=False)
    return {
        "path": str(out_path),
        "total_pairs": int(len(out)),
        "unique_creators": int(out["creator_group"].nunique()),
        "test_only_pairs": int((out["source_split"] == "test").sum()),
        "val_only_pairs": int((out["source_split"] == "val").sum()),
        "mean_gap": round(float(out["gap"].mean()), 4),
        "mean_cosine_sim": round(float(out["cosine_sim"].mean()), 4),
    }


def head_content_length(file_name: str, timeout: float = 15.0) -> int | None:
    """Issue an HTTP HEAD request for an HF dataset video path and return Content-Length in bytes."""
    url = f"{HF_RESOLVE_BASE}{file_name.lstrip('/')}"
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl is not None else None
    except Exception:
        return None


def compute_compression_accounting(
    raw_df: pd.DataFrame,
    scripts_df: pd.DataFrame,
    raw_parquet_path: Path,
    processed_dir: Path,
    shards_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample 30 MP4 HTTP HEAD Content-Lengths and compute exact storage & compression ratios."""
    rng = np.random.default_rng(seed)
    filtered_ids = set(scripts_df["video_id"].tolist())
    filtered_raw = raw_df[raw_df["video_id"].isin(filtered_ids)]

    # Sample 15 valid HEADs from full corpus and 15 from filtered English spoken corpus (30 total)
    order_all = rng.permutation(len(raw_df))
    order_flt = rng.permutation(len(filtered_raw))

    samples: list[dict[str, Any]] = []
    for subset_label, sub_df, perm in [
        ("all_57960", raw_df, order_all),
        ("filtered_6412", filtered_raw, order_flt),
    ]:
        collected = 0
        for idx in perm:
            if collected >= 15:
                break
            row = sub_df.iloc[int(idx)]
            fn = str(row["file_name"])
            dur_s = float(row["duration_ms"]) / 1000.0
            if dur_s <= 0:
                continue
            size_bytes = head_content_length(fn)
            if size_bytes is not None:
                samples.append(
                    {
                        "subset": subset_label,
                        "video_id": int(row["video_id"]),
                        "file_name": fn,
                        "duration_sec": round(dur_s, 3),
                        "content_length_bytes": int(size_bytes),
                        "bytes_per_sec": round(size_bytes / dur_s, 2),
                    }
                )
                collected += 1

    all_samples = [s for s in samples if s["subset"] == "all_57960"]
    flt_samples = [s for s in samples if s["subset"] == "filtered_6412"]

    # Estimate both via per-video mean and duration-scaled bytes/sec across actual total durations
    total_dur_all_s = float(raw_df["duration_ms"].sum()) / 1000.0
    total_dur_flt_s = float(scripts_df["duration_ms"].sum()) / 1000.0

    # Pooled bytes_per_sec (sum of bytes / sum of seconds) is unbiased wrt video length
    bps_all = sum(s["content_length_bytes"] for s in all_samples) / sum(s["duration_sec"] for s in all_samples)
    bps_flt = sum(s["content_length_bytes"] for s in flt_samples) / sum(s["duration_sec"] for s in flt_samples)
    bps_pooled = sum(s["content_length_bytes"] for s in samples) / sum(s["duration_sec"] for s in samples)

    est_raw_mp4_all_bytes = int(round(bps_all * total_dur_all_s))
    est_raw_mp4_flt_bytes = int(round(bps_flt * total_dur_flt_s))

    mean_bytes_all = float(np.mean([s["content_length_bytes"] for s in all_samples]))
    mean_bytes_flt = float(np.mean([s["content_length_bytes"] for s in flt_samples]))

    shofo_meta_bytes = raw_parquet_path.stat().st_size
    tiktok_scripts_bytes = (processed_dir / "tiktok_scripts.parquet").stat().st_size
    embeddings_bytes = (processed_dir / "bge_small_embeddings.npy").stat().st_size
    colab_shards_bytes = sum(p.stat().st_size for p in shards_dir.iterdir() if p.is_file())

    def ratio(num: int, den: int) -> float:
        return round(float(num) / float(den), 2) if den > 0 else 0.0

    return {
        "sample_count": len(samples),
        "samples_all_57960": len(all_samples),
        "samples_filtered_6412": len(flt_samples),
        "sample_stats": {
            "all_mean_video_mb": round(mean_bytes_all / (1024**2), 3),
            "filtered_mean_video_mb": round(mean_bytes_flt / (1024**2), 3),
            "all_bytes_per_sec": round(bps_all, 1),
            "filtered_bytes_per_sec": round(bps_flt, 1),
            "pooled_bytes_per_sec": round(bps_pooled, 1),
        },
        "total_duration_hours": {
            "all_57960": round(total_dur_all_s / 3600.0, 2),
            "filtered_6412": round(total_dur_flt_s / 3600.0, 2),
        },
        "exact_and_estimated_bytes": {
            "est_raw_mp4_all_57960_bytes": est_raw_mp4_all_bytes,
            "est_raw_mp4_all_57960_gb": round(est_raw_mp4_all_bytes / (1024**3), 2),
            "est_raw_mp4_all_57960_by_mean_gb": round((mean_bytes_all * len(raw_df)) / (1024**3), 2),
            "est_raw_mp4_filtered_6412_bytes": est_raw_mp4_flt_bytes,
            "est_raw_mp4_filtered_6412_gb": round(est_raw_mp4_flt_bytes / (1024**3), 2),
            "est_raw_mp4_filtered_6412_by_mean_gb": round((mean_bytes_flt * len(scripts_df)) / (1024**3), 2),
            "shofo_metadata_parquet_bytes": int(shofo_meta_bytes),
            "shofo_metadata_parquet_mb": round(shofo_meta_bytes / (1024**2), 2),
            "tiktok_scripts_parquet_bytes": int(tiktok_scripts_bytes),
            "tiktok_scripts_parquet_mb": round(tiktok_scripts_bytes / (1024**2), 2),
            "bge_small_embeddings_npy_bytes": int(embeddings_bytes),
            "bge_small_embeddings_npy_mb": round(embeddings_bytes / (1024**2), 2),
            "colab_shards_total_bytes": int(colab_shards_bytes),
            "colab_shards_total_mb": round(colab_shards_bytes / (1024**2), 2),
        },
        "compression_ratios": {
            "raw_mp4_all_vs_shofo_metadata": ratio(est_raw_mp4_all_bytes, shofo_meta_bytes),
            "raw_mp4_all_vs_tiktok_scripts": ratio(est_raw_mp4_all_bytes, tiktok_scripts_bytes),
            "raw_mp4_filtered_vs_tiktok_scripts": ratio(est_raw_mp4_flt_bytes, tiktok_scripts_bytes),
            "raw_mp4_filtered_vs_bge_embeddings": ratio(est_raw_mp4_flt_bytes, embeddings_bytes),
            "raw_mp4_filtered_vs_colab_shards": ratio(est_raw_mp4_flt_bytes, colab_shards_bytes),
            "raw_mp4_all_vs_colab_shards": ratio(est_raw_mp4_all_bytes, colab_shards_bytes),
            "shofo_metadata_vs_tiktok_scripts": ratio(shofo_meta_bytes, tiktok_scripts_bytes),
        },
        "sampled_headers": samples,
    }


def build_sticker_text_ablation(
    scripts_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    processed_dir: Path,
) -> dict[str, Any]:
    """Align parsed on-screen sticker_text by row_idx for Wave-2 modality ablation."""
    merged = scripts_df[["row_idx", "video_id", "split"]].merge(
        raw_df[["video_id", "sticker_text"]],
        on="video_id",
        how="left",
    )
    merged = merged.sort_values("row_idx").reset_index(drop=True)
    assert (merged["row_idx"].to_numpy() == np.arange(len(merged))).all()

    clean_sticker = merged["sticker_text"].map(parse_sticker_text)
    merged["clean_sticker_text"] = clean_sticker
    merged["has_sticker_text"] = clean_sticker != ""
    merged["sticker_word_count"] = clean_sticker.str.split().str.len().astype(np.int32)

    out_cols = ["row_idx", "video_id", "split", "clean_sticker_text", "has_sticker_text", "sticker_word_count"]
    out_path = processed_dir / "sticker_text_ablation.parquet"
    merged[out_cols].to_parquet(out_path, index=False)
    return {
        "path": str(out_path),
        "rows": int(len(merged)),
        "with_sticker_text": int(merged["has_sticker_text"].sum()),
        "pct_with_sticker_text": round(100.0 * float(merged["has_sticker_text"].mean()), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build temporal/within-creator splits, compression accounting, and sticker ablation.")
    parser.add_argument("--raw-parquet", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/raw/shofo_metadata.parquet"))
    parser.add_argument("--processed-dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/processed"))
    parser.add_argument("--shards-dir", type=Path, default=Path("/home/cedricjoel2/virality-s1/data/colab_shards"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scripts_df = pd.read_parquet(args.processed_dir / "tiktok_scripts.parquet")
    raw_df = pd.read_parquet(
        args.raw_parquet,
        columns=["video_id", "file_name", "date_posted", "sticker_text", "duration_ms"],
    )

    if args.compression_only:
        print("[compression-only] Running 30 HTTP HEAD requests for MP4 compression accounting...")
        comp_summary = compute_compression_accounting(
            raw_df, scripts_df, args.raw_parquet, args.processed_dir, args.shards_dir, seed=args.seed
        )
        comp_path = args.processed_dir / "compression_ratio.json"
        comp_path.write_text(json.dumps(comp_summary, indent=2))
        print(f"Saved {comp_path} (sampled {comp_summary['sample_count']} HEADs)")
        return

    embeddings = np.load(args.processed_dir / "bge_small_embeddings.npy")

    print("[1/4] Building strict forward-in-time + creator-disjoint temporal split...")
    temporal_summary = build_temporal_split(scripts_df, raw_df, embeddings, args.processed_dir, seed=args.seed)
    print(json.dumps(temporal_summary, indent=2))

    print("[2/4] Building within-creator held-out test pairs...")
    wc_summary = build_within_creator_test_pairs(scripts_df, embeddings, args.processed_dir, seed=args.seed)
    print(json.dumps(wc_summary, indent=2))

    print("[3/4] Running 30 HTTP HEAD requests for MP4 compression accounting...")
    comp_summary = compute_compression_accounting(
        raw_df, scripts_df, args.raw_parquet, args.processed_dir, args.shards_dir, seed=args.seed
    )
    comp_path = args.processed_dir / "compression_ratio.json"
    comp_path.write_text(json.dumps(comp_summary, indent=2))
    print(f"Saved {comp_path} (sampled {comp_summary['sample_count']} HEADs)")
    print("Compression ratios:", json.dumps(comp_summary["compression_ratios"], indent=2))

    print("[4/4] Building sticker_text ablation alignment...")
    sticker_summary = build_sticker_text_ablation(scripts_df, raw_df, args.processed_dir)
    print(json.dumps(sticker_summary, indent=2))

    summary_path = args.processed_dir / "temporal_ablation_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "temporal": temporal_summary,
                "within_creator": wc_summary,
                "sticker_ablation": sticker_summary,
            },
            indent=2,
        )
    )
    print(f"[done] All CPU-only temporal & ablation outputs saved under {args.processed_dir}")


if __name__ == "__main__":
    main()
