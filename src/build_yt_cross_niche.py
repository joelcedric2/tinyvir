#!/usr/bin/env python3
"""Build the Cross-Niche Unseen YouTube Shorts Holdout Benchmark.

Starts from cached Study material video IDs (0 search quota), optionally runs
<= 15 search.list calls across broad non-explainer niches to ensure >= 6-10
diverse niches, fetches fresh metadata & last-25-upload channel medians (total
quota < 2,500 units), and downloads clean English spoken transcripts via yt-dlp
with immediate /tmp/yt_subs cleanup.

Strictly READ-ONLY on YouTube APIs. Never logs or writes OAuth secrets.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import html
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MEDIA_COMPANY = Path("/Users/joelc/Documents/Github/Media Company")
YT_API_DIR = MEDIA_COMPANY / ".studio" / "scripts"
STUDY_DIR = MEDIA_COMPANY / "Study material"
YT_DLP = "/Users/joelc/.local/bin/yt-dlp"
TMP_SUBS = Path("/tmp/yt_subs_cross_niche")
OUT_DATA_JSON = Path("/Users/joelc/.gemini/antigravity/scratch/virality-s1/reports/youtube_cross_niche_data.json")
OUT_SUMMARY_JSON = Path("/Users/joelc/.gemini/antigravity/scratch/virality-s1/reports/youtube_cross_niche_summary.json")

CEDRIC_CHANNEL_IDS = {"UCSzlqp8_2C6tZwzIVBqgDCQ", "UCJMSzpJMOoTECBVT-71WjvQ"}

MAX_SEARCH_CALLS = 15
MAX_QUOTA_UNITS = 2450
TARGET_CLEAN_SHORTS = 420
CANDIDATE_POOL_CAP = 650
MAX_PER_CHANNEL = 3

NON_EXPLAINER_SEARCHES = [
    ("finance", "personal finance investing tips"),
    ("fitness", "fitness workout gym advice"),
    ("cooking", "cooking recipe kitchen tips"),
    ("relationships", "relationship dating advice"),
    ("career", "career job interview advice"),
    ("tech", "tech gadget AI review"),
    ("sports", "sports athlete story"),
    ("philosophy", "philosophy stoicism life advice"),
    ("true_crime", "true crime mystery story"),
    ("comedy", "standup comedy skit"),
]

sys.path.insert(0, str(YT_API_DIR))
import yt_api as y  # noqa: E402


class QuotaTracker:
    def __init__(self, max_units: int = MAX_QUOTA_UNITS, max_searches: int = MAX_SEARCH_CALLS) -> None:
        self.units = 0
        self.searches = 0
        self.max_units = max_units
        self.max_searches = max_searches

    def api_get(self, endpoint: str, params: dict[str, Any], cost: int, is_search: bool = False) -> dict[str, Any]:
        if is_search and self.searches + 1 > self.max_searches:
            raise RuntimeError(f"Search limit exceeded ({self.max_searches})")
        if self.units + cost > self.max_units:
            raise RuntimeError(f"Quota budget exceeded ({self.units} + {cost} > {self.max_units})")
        url = f"{y.API}/{endpoint}?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + y.access_token()})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:400]
            raise RuntimeError(f"GET {endpoint} -> {e.code}: {body}") from e
        self.units += cost
        if is_search:
            self.searches += 1
        return data


def parse_iso8601_duration(dur: str | None) -> int:
    if not dur:
        return 0
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", dur)
    if not m:
        return 0
    return int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + int(m[3] or 0)


def is_likely_english_text(text: str) -> bool:
    """Heuristic check for clean English ASCII-dominant text."""
    if not text:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 10:
        return False
    ascii_letters = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return (ascii_letters / len(letters)) >= 0.85


def clean_text(text: str) -> str:
    t = html.unescape(text)
    t = re.sub(r"\[(Music|Applause|Laughter|Sound|SFX|Cheering|Silence)\]", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_vtt_file(vtt_path: Path) -> str:
    raw = vtt_path.read_text(encoding="utf-8", errors="replace")
    lines_out: list[str] = []
    seen_recent: list[str] = []
    blocks = re.split(r"\r?\n\r?\n+", raw)
    for block in blocks:
        block_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not block_lines or block_lines[0].startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        ts_idx = next((idx for idx, ln in enumerate(block_lines) if "-->" in ln), None)
        if ts_idx is None:
            continue
        for raw_ln in block_lines[ts_idx + 1 :]:
            cleaned = re.sub(r"<\d{2}:\d{2}:\d{2}\.\d{3}>", "", raw_ln)
            cleaned = re.sub(r"</?c[^>]*>", "", cleaned)
            cleaned = clean_text(cleaned)
            if not cleaned:
                continue
            if seen_recent and cleaned == seen_recent[-1]:
                continue
            if len(seen_recent) >= 2 and cleaned in seen_recent[-3:]:
                continue
            if lines_out and cleaned.startswith(lines_out[-1] + " "):
                lines_out[-1] = cleaned
            elif lines_out and lines_out[-1].endswith(cleaned):
                continue
            else:
                lines_out.append(cleaned)
            seen_recent.append(cleaned)
            if len(seen_recent) > 6:
                seen_recent.pop(0)
    return clean_text(" ".join(lines_out))


def fetch_yt_captions(video_id: str) -> str:
    TMP_SUBS.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(TMP_SUBS / f"{video_id}.%(ext)s")
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = [
        YT_DLP,
        "--no-warnings",
        "--quiet",
        "--write-auto-sub",
        "--write-sub",
        "--sub-lang",
        "en",
        "--skip-download",
        "--sleep-requests",
        "0.5",
        "-o",
        out_tmpl,
        url,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=40, check=False)
        vtt_files = sorted(TMP_SUBS.glob(f"{video_id}*.vtt"))
        if not vtt_files:
            return ""
        return parse_vtt_file(vtt_files[0])
    except Exception:
        return ""
    finally:
        for f in TMP_SUBS.glob(f"{video_id}*"):
            try:
                f.unlink()
            except OSError:
                pass


def infer_niche_from_cached(q_tags: list[str], title: str) -> str:
    joined = " ".join(q_tags).lower() + " " + title.lower()
    rules = [
        ("finance", ["money", "finance", "invest", "stock", "tax", "bank", "rich", "salary", "debt", "crypto"]),
        ("true_crime", ["scam", "crime", "heist", "murder", "mystery", "arrest", "prison", "fraud", "loophole"]),
        ("psychology", ["psychology", "mind", "brain", "habit", "manipulation", "memory", "mental"]),
        ("comedy", ["funny", "skit", "comedy", "joke", "meme", "pov"]),
        ("history", ["history", "ancient", "war", "king", "empire", "19", "18", "17", "century"]),
        ("science", ["science", "space", "physics", "chemistry", "ocean", "earth", "animal", "biology"]),
        ("survival", ["survival", "shark", "fire", "drown", "disaster", "crash", "emergency"]),
        ("tech", ["tech", "ai ", "chatgpt", "robot", "computer", "iphone", "software", "algorithm"]),
        ("career", ["job", "career", "boss", "work", "interview", "resume", "hired"]),
        ("storytime", ["storytime", "true story", "story"]),
    ]
    for niche, kws in rules:
        if any(kw in joined for kw in kws):
            return niche
    return "explainer"


def load_cached_candidates() -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}

    def add(vid: str, title: str, dur: int | None, lang: str, cid: str, views: int | None, q_tags: list[str], src: str) -> None:
        if not vid or cid in CEDRIC_CHANNEL_IDS:
            return
        if vid in candidates:
            return
        candidates[vid] = {
            "video_id": vid,
            "cached_title": title,
            "cached_duration_sec": dur,
            "cached_lang": lang,
            "cached_channel_id": cid,
            "cached_views": views,
            "niche_tag": infer_niche_from_cached(q_tags, title),
            "source_pool": src,
        }

    p_disc = STUDY_DIR / "shorts-market-2026-11-12" / "discover.json"
    if p_disc.exists():
        d = json.loads(p_disc.read_text(encoding="utf-8"))
        for vid, obj in d.get("vids", {}).items():
            add(vid, obj.get("title", ""), obj.get("s"), obj.get("lang", ""), obj.get("ch", ""), obj.get("v"), obj.get("q", []), "discover")

    p_out = STUDY_DIR / "shorts-market-2026-11-12" / "outliers.json"
    if p_out.exists():
        for obj in json.loads(p_out.read_text(encoding="utf-8")):
            add(obj.get("id", ""), obj.get("title", ""), obj.get("s"), "", "", obj.get("v"), [], "outliers")

    p_sw = STUDY_DIR / "shorts-market-2026-11-12" / "small_winners.json"
    if p_sw.exists():
        sw = json.loads(p_sw.read_text(encoding="utf-8"))
        for ch_obj in sw.values():
            cid = ch_obj.get("id", "")
            for obj in ch_obj.get("rows", []):
                add(obj.get("id", ""), obj.get("title", ""), obj.get("s"), "", cid, obj.get("v"), [], "small_winners")

    for fn in ("big-2026-11-17.json", "fresh-2026-11-17.json"):
        p_rt = STUDY_DIR / "research-tab" / fn
        if p_rt.exists():
            for obj in json.loads(p_rt.read_text(encoding="utf-8")):
                add(obj.get("id", ""), obj.get("title", ""), None, "", obj.get("cid", ""), obj.get("views"), [], fn)

    return candidates


def main() -> None:
    y.CONF = Path("~/.config/media-company/youtube").expanduser()
    y.SECRET = y.CONF / "client_secret.json"
    y.TOKEN = y.CONF / "token.json"

    qt = QuotaTracker()
    cached = load_cached_candidates()
    print(f"Loaded {len(cached)} unique cached candidates.")

    # Pre-filter cached pool to likely English 20-150s candidates (keep diverse niches)
    cached_filtered: list[dict[str, Any]] = []
    for c in cached.values():
        dur = c["cached_duration_sec"]
        lang = (c["cached_lang"] or "").lower()
        if dur is not None and not (20 <= dur <= 150):
            continue
        if lang and not lang.startswith("en"):
            continue
        if not lang and not is_likely_english_text(c["cached_title"]):
            continue
        cached_filtered.append(c)

    cached_by_niche: dict[str, list[dict[str, Any]]] = {}
    for c in cached_filtered:
        cached_by_niche.setdefault(c["niche_tag"], []).append(c)
    print("Cached English-likely candidates by niche:", {k: len(v) for k, v in sorted(cached_by_niche.items(), key=lambda x: -len(x[1]))})

    # Always add up to 10 non-explainer search.list calls (1000 units <= 15 calls)
    # when cached non-explainer niches are sparse, to ensure true cross-niche diversity.
    search_candidates: dict[str, dict[str, Any]] = {}
    published_after = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=150)).strftime("%Y-%m-%dT00:00:00Z")
    for niche, query in NON_EXPLAINER_SEARCHES:
        try:
            resp = qt.api_get(
                "search",
                {
                    "part": "id",
                    "type": "video",
                    "q": query,
                    "order": "relevance",
                    "publishedAfter": published_after,
                    "videoDuration": "short",
                    "regionCode": "US",
                    "relevanceLanguage": "en",
                    "maxResults": 50,
                },
                cost=100,
                is_search=True,
            )
            for item in resp.get("items", []):
                vid = item.get("id", {}).get("videoId")
                if vid and vid not in search_candidates:
                    search_candidates[vid] = {
                        "video_id": vid,
                        "niche_tag": niche,
                        "source_pool": f"search:{niche}",
                    }
        except RuntimeError as e:
            print(f"Search stopped early at {niche}: {e}")
            break

    print(f"Search yielded {len(search_candidates)} unique IDs across {qt.searches} search.list calls (quota={qt.units}).")

    # Combine balanced cached slice (max 70 per niche) + all search IDs for videos.list
    combined_meta: dict[str, dict[str, Any]] = {}
    for vid, meta in search_candidates.items():
        combined_meta[vid] = meta
    for niche, items in cached_by_niche.items():
        # Cap per channel in cached pool before videos.list too
        per_ch: dict[str, int] = {}
        taken = 0
        for item in items:
            cid = item["cached_channel_id"]
            if cid:
                if per_ch.get(cid, 0) >= MAX_PER_CHANNEL:
                    continue
                per_ch[cid] = per_ch.get(cid, 0) + 1
            vid = item["video_id"]
            if vid not in combined_meta:
                combined_meta[vid] = {
                    "video_id": vid,
                    "niche_tag": niche,
                    "source_pool": item["source_pool"],
                }
                taken += 1
            if taken >= 75:
                break

    candidate_ids = list(combined_meta.keys())[:1300]
    print(f"Fetching videos.list metadata for {len(candidate_ids)} candidate IDs...")

    enriched: list[dict[str, Any]] = []
    for i in range(0, len(candidate_ids), 50):
        batch = candidate_ids[i : i + 50]
        resp = qt.api_get(
            "videos",
            {"part": "snippet,statistics,contentDetails", "id": ",".join(batch)},
            cost=1,
        )
        for v in resp.get("items", []):
            vid = v["id"]
            snip = v.get("snippet", {})
            stats = v.get("statistics", {})
            cdet = v.get("contentDetails", {})
            cid = snip.get("channelId", "")
            if not cid or cid in CEDRIC_CHANNEL_IDS:
                continue
            dur_sec = parse_iso8601_duration(cdet.get("duration"))
            if not (20 <= dur_sec <= 150):
                continue
            lang = (snip.get("defaultAudioLanguage") or snip.get("defaultLanguage") or "").lower()
            title = snip.get("title", "")
            if lang and not lang.startswith("en"):
                continue
            if not lang and not is_likely_english_text(title):
                continue
            views = int(stats.get("viewCount", 0) or 0)
            if views < 500:
                continue
            likes = int(stats.get("likeCount", 0) or 0)
            comments = int(stats.get("commentCount", 0) or 0)
            meta = combined_meta[vid]
            enriched.append(
                {
                    "video_id": vid,
                    "title": title,
                    "channel_id": cid,
                    "channel_title": snip.get("channelTitle", ""),
                    "published_at": snip.get("publishedAt", ""),
                    "category_id": snip.get("categoryId", ""),
                    "default_audio_language": lang,
                    "duration_sec": dur_sec,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "niche_tag": meta["niche_tag"],
                    "source_pool": meta["source_pool"],
                }
            )

    # Round-robin balance across niches, max MAX_PER_CHANNEL per channel
    by_niche: dict[str, list[dict[str, Any]]] = {}
    for rec in enriched:
        by_niche.setdefault(rec["niche_tag"], []).append(rec)

    selected: list[dict[str, Any]] = []
    ch_counts: dict[str, int] = {}
    niche_keys = sorted(by_niche.keys())
    idx = 0
    while len(selected) < CANDIDATE_POOL_CAP:
        progressed = False
        for nk in niche_keys:
            bucket = by_niche[nk]
            while bucket:
                cand = bucket.pop(0)
                cid = cand["channel_id"]
                if ch_counts.get(cid, 0) >= MAX_PER_CHANNEL:
                    continue
                ch_counts[cid] = ch_counts.get(cid, 0) + 1
                selected.append(cand)
                progressed = True
                break
            if len(selected) >= CANDIDATE_POOL_CAP:
                break
        if not progressed:
            break
        idx += 1

    print(f"Selected {len(selected)} balanced English 20-150s candidates across {len(by_niche)} niches for transcript fetching.")

    # Fetch transcripts with max 3 workers and immediate cleanup
    TMP_SUBS.mkdir(parents=True, exist_ok=True)
    clean_rows: list[dict[str, Any]] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            fut_to_rec = {pool.submit(fetch_yt_captions, r["video_id"]): r for r in selected}
            for fut in concurrent.futures.as_completed(fut_to_rec):
                rec = fut_to_rec[fut]
                txt = fut.result()
                if not txt:
                    continue
                wc = len(txt.split())
                if wc < 35 or wc > 550:
                    continue
                if not is_likely_english_text(txt):
                    continue
                rec["transcript"] = txt
                rec["word_count"] = wc
                clean_rows.append(rec)
    finally:
        if TMP_SUBS.exists():
            shutil.rmtree(TMP_SUBS, ignore_errors=True)

    print(f"Clean spoken English transcripts obtained: {len(clean_rows)}")

    # Cap to TARGET_CLEAN_SHORTS if we got more than 500, preserving niche balance
    if len(clean_rows) > 500:
        capped: list[dict[str, Any]] = []
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in clean_rows:
            buckets.setdefault(r["niche_tag"], []).append(r)
        while len(capped) < TARGET_CLEAN_SHORTS:
            prog = False
            for nk in sorted(buckets.keys()):
                if buckets[nk]:
                    capped.append(buckets[nk].pop(0))
                    prog = True
                    if len(capped) >= TARGET_CLEAN_SHORTS:
                        break
            if not prog:
                break
        clean_rows = capped

    # Fetch last-25-upload channel medians for surviving channels within quota
    unique_cids = sorted({r["channel_id"] for r in clean_rows})
    print(f"Computing last-25-upload channel medians for {len(unique_cids)} unique channels (quota so far={qt.units})...")

    uploads_pid_by_cid: dict[str, str] = {}
    for i in range(0, len(unique_cids), 50):
        batch = unique_cids[i : i + 50]
        resp = qt.api_get("channels", {"part": "contentDetails", "id": ",".join(batch)}, cost=1)
        for ch in resp.get("items", []):
            pid = ch.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
            if pid:
                uploads_pid_by_cid[ch["id"]] = pid

    ch_recent_vids: dict[str, list[str]] = {}
    all_recent_vids: list[str] = []
    for cid in unique_cids:
        pid = uploads_pid_by_cid.get(cid)
        if not pid:
            continue
        # Leave margin for videos.list calls (~2 units per channel)
        if qt.units + 20 > qt.max_units:
            print(f"Stopping channel playlist fetches near quota cap ({qt.units}/{qt.max_units})")
            break
        try:
            pl = qt.api_get("playlistItems", {"part": "contentDetails", "playlistId": pid, "maxResults": 25}, cost=1)
            vids = [it["contentDetails"]["videoId"] for it in pl.get("items", []) if it.get("contentDetails", {}).get("videoId")]
            if vids:
                ch_recent_vids[cid] = vids
                all_recent_vids.extend(vids)
        except RuntimeError as e:
            print(f"Warning playlistItems {cid}: {e}")

    vid_views_map: dict[str, int] = {}
    dedup_recent = list(dict.fromkeys(all_recent_vids))
    for i in range(0, len(dedup_recent), 50):
        if qt.units + 1 > qt.max_units:
            break
        batch = dedup_recent[i : i + 50]
        resp = qt.api_get("videos", {"part": "statistics", "id": ",".join(batch)}, cost=1)
        for item in resp.get("items", []):
            vid_views_map[item["id"]] = int(item.get("statistics", {}).get("viewCount", 0) or 0)

    channel_median_map: dict[str, float] = {}
    for cid, vids in ch_recent_vids.items():
        vals = [vid_views_map[v] for v in vids if v in vid_views_map and vid_views_map[v] > 0]
        if vals:
            channel_median_map[cid] = float(statistics.median(vals))

    # Attach channel_median_views and outlier_x
    final_rows: list[dict[str, Any]] = []
    for r in clean_rows:
        cid = r["channel_id"]
        med = channel_median_map.get(cid)
        if med is None or med <= 0:
            # Keep only if we have a valid channel median
            continue
        r["channel_median_views"] = med
        r["outlier_x"] = r["views"] / med
        r["like_rate"] = r["likes"] / r["views"] if r["views"] > 0 else 0.0
        r["comment_rate"] = r["comments"] / r["views"] if r["views"] > 0 else 0.0
        final_rows.append(r)

    niche_counts: dict[str, int] = {}
    for r in final_rows:
        niche_counts[r["niche_tag"]] = niche_counts.get(r["niche_tag"], 0) + 1

    summary = {
        "created_at": dt.date.today().isoformat(),
        "total_shorts": len(final_rows),
        "unique_channels": len({r["channel_id"] for r in final_rows}),
        "niche_counts": dict(sorted(niche_counts.items(), key=lambda x: -x[1])),
        "quota_units_used": qt.units,
        "search_calls_used": qt.searches,
        "views_median": float(statistics.median([r["views"] for r in final_rows])) if final_rows else 0.0,
        "outlier_x_median": float(statistics.median([r["outlier_x"] for r in final_rows])) if final_rows else 0.0,
        "word_count_median": float(statistics.median([r["word_count"] for r in final_rows])) if final_rows else 0.0,
    }

    OUT_DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_DATA_JSON.write_text(json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_DATA_JSON} ({OUT_DATA_JSON.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {OUT_SUMMARY_JSON} ({OUT_SUMMARY_JSON.stat().st_size / 1024:.1f} KB)")
    print("Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
