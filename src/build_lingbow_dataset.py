#!/usr/bin/env python3
"""Build leak-free creator-disjoint dataset & BGE embeddings from lingbow/tiktok-video-engagement-200k.

Key upgrades over TinyVir-Sc-v1.0.0 (Shofo 6,412 scripts):
- Exact same-age snapshot (`days_since_post == 14`) across all videos (zero age bias).
- True follower-normalized virality (`reach` = `log1p(play_count / max(100, follower_count))`).
- Bayesian-smoothed engagement rates (`m = 2000`) fit strictly on `train` split priors.
- Train-only ECDF percentile targets in [0, 1] across [comment, share, save, like, reach].
- Strict deduplication against Shofo `tiktok_scripts.parquet` (0 leakage into frontier_300 / Shofo test).
- Balanced within-creator test pairs capped per creator so no single creator dominates CIs.
- Canonicalized transcripts + frozen BAAI/bge-small-en-v1.5 embeddings (Goodhart-hardened by default).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import DEFAULT_COMPOSITE_WEIGHTS, HEAD_NAMES, TARGET_COLS, save_json
from features import canonicalize_script_text

_WS_RE = re.compile(r"\s+")
_NORM_RE = re.compile(r"[^a-z0-9]+")


def clean_text(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "")).strip()


def norm_key(text: str) -> str:
    return _NORM_RE.sub(" ", str(text or "").lower()).strip()[:120]


def ecdf_pct_from_train(train_vals: np.ndarray, vals: np.ndarray) -> np.ndarray:
    s = np.sort(train_vals.astype(np.float64))
    idx = np.searchsorted(s, vals.astype(np.float64), side="right")
    return np.clip(idx / max(1, len(s)), 0.0, 1.0).astype(np.float32)


def sample_pairs_for_split(
    sub_df: pd.DataFrame,
    n_pairs: int,
    rng: np.random.Generator,
    same_topic_frac: float = 0.45,
    cross_topic_frac: float = 0.40,
    same_creator_frac: float = 0.15,
    min_gap: float = 0.02,
    max_per_creator: int = 200,
) -> pd.DataFrame:
    """Sample balanced (same_topic, cross_topic, same_creator) pairs within a split."""
    vids = sub_df["video_id"].astype(str).to_numpy()
    authors = sub_df["author_id"].astype(str).to_numpy()
    topics = sub_df["topic"].astype(str).to_numpy()
    comps = sub_df["y_composite"].to_numpy(dtype=np.float32)
    n = len(sub_df)

    by_topic: dict[str, np.ndarray] = {}
    for t in np.unique(topics):
        idxs = np.where(topics == t)[0]
        if len(idxs) >= 2:
            by_topic[t] = idxs
    topic_keys = list(by_topic.keys())

    by_creator: dict[str, np.ndarray] = {}
    for a in np.unique(authors):
        idxs = np.where(authors == a)[0]
        if len(idxs) >= 2:
            by_creator[a] = idxs
    creator_keys = list(by_creator.keys())

    n_st = int(n_pairs * same_topic_frac)
    n_ct = int(n_pairs * cross_topic_frac)
    n_sc = n_pairs - n_st - n_ct

    rows_a, rows_b, ptypes = [], [], []

    def _add_pair(ia: int, ib: int, pt: str) -> bool:
        if ia == ib:
            return False
        if abs(float(comps[ia]) - float(comps[ib])) < min_gap:
            return False
        if pt != "same_creator" and authors[ia] == authors[ib]:
            return False
        rows_a.append(ia)
        rows_b.append(ib)
        ptypes.append(pt)
        return True

    # 1. same_topic
    added = 0
    tries = 0
    while added < n_st and tries < n_st * 6:
        tries += 1
        tk = topic_keys[int(rng.integers(0, len(topic_keys)))]
        pool = by_topic[tk]
        ia = int(pool[int(rng.integers(0, len(pool)))])
        ib = int(pool[int(rng.integers(0, len(pool)))])
        if _add_pair(ia, ib, "same_topic"):
            added += 1

    # 2. cross_topic
    added = 0
    tries = 0
    while added < n_ct and tries < n_ct * 6:
        tries += 1
        ia = int(rng.integers(0, n))
        ib = int(rng.integers(0, n))
        if topics[ia] == topics[ib]:
            continue
        if _add_pair(ia, ib, "cross_topic"):
            added += 1

    # 3. same_creator (capped per creator to avoid single-creator CI skew)
    added = 0
    tries = 0
    c_used: dict[str, int] = {}
    if creator_keys:
        while added < n_sc and tries < n_sc * 10:
            tries += 1
            ck = creator_keys[int(rng.integers(0, len(creator_keys)))]
            if c_used.get(ck, 0) >= max_per_creator:
                continue
            pool = by_creator[ck]
            ia = int(pool[int(rng.integers(0, len(pool)))])
            ib = int(pool[int(rng.integers(0, len(pool)))])
            if _add_pair(ia, ib, "same_creator"):
                c_used[ck] = c_used.get(ck, 0) + 1
                added += 1

    ia_arr = np.asarray(rows_a, dtype=np.int64)
    ib_arr = np.asarray(rows_b, dtype=np.int64)
    out = pd.DataFrame({
        "video_id_a": vids[ia_arr],
        "video_id_b": vids[ib_arr],
        "creator_a": authors[ia_arr],
        "creator_b": authors[ib_arr],
        "pair_type": ptypes,
        "y_composite_a": comps[ia_arr],
        "y_composite_b": comps[ib_arr],
        "gap": np.abs(comps[ia_arr] - comps[ib_arr]),
        "label_composite": (comps[ia_arr] > comps[ib_arr]).astype(np.int8),
    })
    return out.sample(frac=1.0, random_state=int(rng.integers(0, 1000000))).reset_index(drop=True)


def sample_balanced_within_creator(
    sub_df: pd.DataFrame,
    max_per_creator: int = 40,
    min_gap: float = 0.03,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Balanced within-creator evaluation pairs capped at `max_per_creator` per creator."""
    if rng is None:
        rng = np.random.default_rng(42)
    rows = []
    for author, grp in sub_df.groupby("author_id"):
        if len(grp) < 2:
            continue
        vids = grp["video_id"].astype(str).to_numpy()
        comps = grp["y_composite"].to_numpy(dtype=np.float32)
        n = len(grp)
        picked = []
        tries = 0
        seen = set()
        target = min(max_per_creator, (n * (n - 1)) // 2)
        while len(picked) < target and tries < target * 8:
            tries += 1
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            if abs(float(comps[i]) - float(comps[j])) < min_gap:
                continue
            seen.add(key)
            picked.append((i, j))
        for i, j in picked:
            rows.append({
                "video_id_a": vids[i],
                "video_id_b": vids[j],
                "creator_a": str(author),
                "creator_b": str(author),
                "pair_type": "same_creator",
                "y_composite_a": float(comps[i]),
                "y_composite_b": float(comps[j]),
                "gap": float(abs(comps[i] - comps[j])),
                "label_composite": int(comps[i] > comps[j]),
            })
    return pd.DataFrame(rows).sample(frac=1.0, random_state=42).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/cedricjoel2/tinyvir"))
    parser.add_argument("--snapshot_day", type=int, default=14)
    parser.add_argument("--min_plays", type=int, default=250)
    parser.add_argument("--min_words", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    in_dir = args.root / "data" / "lingbow"
    out_dir = args.root / "data" / "lingbow_processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    v = pd.read_parquet(in_dir / "videos.parquet")
    e = pd.read_parquet(in_dir / "engagement_daily.parquet")
    c = pd.read_parquet(in_dir / "creator_daily.parquet")
    shofo = pd.read_parquet(args.root / "data" / "processed" / "tiktok_scripts.parquet")

    # 1. Exact same-age snapshot (`days_since_post == 14`)
    e_snap = e[e["days_since_post"] == args.snapshot_day].copy()
    e_snap = e_snap.drop_duplicates(subset=["video_id"], keep="last")
    e_snap["video_id"] = e_snap["video_id"].astype(str)

    # 2. Clean filter on videos
    v["video_id"] = v["video_id"].astype(str)
    v["author_id"] = v["author_id"].astype(str)
    v["clean_transcript"] = v["transcript"].map(clean_text)
    v["canon_transcript"] = v["clean_transcript"].map(canonicalize_script_text)
    v["wc"] = v["clean_transcript"].str.split().str.len()

    mask = (
        (v["is_english"] == 1)
        & (v["is_ads"].astype(str) == "0")
        & (v["created_by_ai"].fillna(0) == 0)
        & (v["wc"] >= args.min_words)
        & (v["duration"].between(5, 180))
    )
    vc = v.loc[mask, ["video_id", "author_id", "create_date", "duration", "topic", "clean_transcript", "canon_transcript", "wc"]].copy()
    df = vc.merge(e_snap[["video_id", "play_count", "like_count", "comment_count", "share_count", "collect_count", "whatsapp_share_count"]], on="video_id", how="inner")
    df = df[df["play_count"] >= args.min_plays].copy()

    # 3. Join median follower_count per creator
    c["author_id"] = c["author_id"].astype(str)
    c_med = c.groupby("author_id")["follower_count"].median()
    df["follower_count"] = df["author_id"].map(c_med).fillna(0.0).astype(np.float64)
    df = df[df["follower_count"] >= 100.0].copy()

    # 4. Strict deduplication (within Lingbow AND against Shofo so frontier_300 / Shofo test stay 100% unseen!)
    shofo_ids = set(shofo["video_id"].astype(str).tolist())
    shofo_norms = set(shofo["clean_transcript"].map(norm_key).tolist())
    df["norm_key"] = df["clean_transcript"].map(norm_key)
    before_dedup = len(df)
    df = df[~df["video_id"].isin(shofo_ids) & ~df["norm_key"].isin(shofo_norms)].copy()
    df = df.drop_duplicates(subset=["norm_key"], keep="first").reset_index(drop=True)
    print(f"[Lingbow Clean] {len(df)} scripts (removed {before_dedup - len(df)} dupes/Shofo overlaps), {df['author_id'].nunique()} creators")

    # 5. Creator-disjoint 80 / 10 / 10 split
    rng = np.random.default_rng(args.seed)
    creators = sorted(df["author_id"].unique().tolist())
    rng.shuffle(creators)
    n_c = len(creators)
    tr_c = set(creators[: int(0.80 * n_c)])
    va_c = set(creators[int(0.80 * n_c) : int(0.90 * n_c)])
    df["split"] = np.where(df["author_id"].isin(tr_c), "train", np.where(df["author_id"].isin(va_c), "val", "test"))
    df["in_target_30_120s"] = df["duration"].between(30, 120)
    df["creator_group"] = df["author_id"]

    tr_mask = (df["split"] == "train").to_numpy()
    print("[Splits]", df["split"].value_counts().to_dict(), "unique creators:", {s: int(df.loc[df["split"] == s, "author_id"].nunique()) for s in ("train", "val", "test")})

    # 6. Fit Bayesian-smoothed priors & ECDF strictly on `train`!
    m = 2000.0
    p_tr = df.loc[tr_mask, "play_count"].to_numpy(dtype=np.float64)
    raw_rates: dict[str, np.ndarray] = {}
    for head, col in [("comment", "comment_count"), ("share", "share_count"), ("save", "collect_count"), ("like", "like_count")]:
        cnt_tr = df.loc[tr_mask, col].to_numpy(dtype=np.float64)
        mu = float(np.sum(cnt_tr) / max(1.0, np.sum(p_tr)))
        cnt_all = np.maximum(0.0, df[col].to_numpy(dtype=np.float64))
        p_all = np.maximum(1.0, df["play_count"].to_numpy(dtype=np.float64))
        raw_rates[head] = np.log1p(((cnt_all + m * mu) / (p_all + m)) * 1000.0)

    # Reach head = TRUE follower-normalized virality: play_count / follower_count
    raw_rates["reach"] = np.log1p(df["play_count"].to_numpy(dtype=np.float64) / np.maximum(100.0, df["follower_count"].to_numpy(dtype=np.float64)))

    for head in HEAD_NAMES:
        df[f"raw_{head}"] = raw_rates[head].astype(np.float32)
        df[f"y_{head}"] = ecdf_pct_from_train(raw_rates[head][tr_mask], raw_rates[head])

    df["y_composite"] = sum(DEFAULT_COMPOSITE_WEIGHTS[h] * df[f"y_{h}"] for h in HEAD_NAMES).astype(np.float32)
    df["topic"] = df["topic"].fillna("Others").astype(str)

    # Save scripts table
    keep_cols = [
        "video_id", "author_id", "creator_group", "split", "create_date", "duration", "in_target_30_120s",
        "topic", "clean_transcript", "canon_transcript", "wc", "follower_count",
        "play_count", "like_count", "comment_count", "share_count", "collect_count", "whatsapp_share_count",
        *list(TARGET_COLS), "y_composite",
    ]
    df_out = df[keep_cols].copy()
    df_out.to_parquet(out_dir / "lingbow_scripts.parquet", index=False)

    # 7. Sample balanced pairs per split
    for sp, npairs in [("train", 200000), ("val", 20000), ("test", 20000)]:
        sp_df = df_out[df_out["split"] == sp].reset_index(drop=True)
        pdf = sample_pairs_for_split(sp_df, npairs, np.random.default_rng(args.seed + hash(sp) % 1000))
        pdf.to_parquet(out_dir / f"pairs_{sp}.parquet", index=False)
        print(f"[Pairs {sp}] {len(pdf)} rows: {pdf['pair_type'].value_counts().to_dict()}")

    wc_test = sample_balanced_within_creator(df_out[df_out["split"] == "test"], max_per_creator=40, rng=np.random.default_rng(args.seed + 7))
    wc_test.to_parquet(out_dir / "pairs_within_creator_test.parquet", index=False)
    print(f"[Pairs within_creator_test] {len(wc_test)} rows across {wc_test['creator_a'].nunique()} creators")

    # 8. Extract frozen BGE-small embeddings on canonicalized text (Goodhart-hardened by default!)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[BGE] Encoding {len(df_out)} canonicalized scripts on {device}...")
    t_emb = time.time()
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device, cache_folder=str(args.root / ".hf_cache"))
    emb = bge.encode(
        df_out["canon_transcript"].astype(str).tolist(),
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(out_dir / "bge_small_canon_embeddings.npy", emb)
    print(f"[BGE] Saved {emb.shape} embeddings in {time.time() - t_emb:.1f}s")

    save_json(
        out_dir / "dataset_summary.json",
        {
            "source": "lingbow/tiktok-video-engagement-200k",
            "snapshot_day": args.snapshot_day,
            "n_scripts": len(df_out),
            "n_creators": int(df_out["author_id"].nunique()),
            "splits": {s: {"scripts": int((df_out["split"] == s).sum()), "creators": int(df_out.loc[df_out["split"] == s, "author_id"].nunique())} for s in ("train", "val", "test")},
            "total_build_sec": round(time.time() - t0, 1),
        },
    )
    print(f"[Done] lingbow_processed ready in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
