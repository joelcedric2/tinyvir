#!/usr/bin/env python3
"""Export all videos, Analytics metrics, and matched scripts from Cedric's two YouTube channels.

Strictly READ-ONLY on YouTube Data API v3 and YouTube Analytics API v2.
Never modifies yt_api.py and never prints/logs/writes OAuth secrets or tokens.
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

MEDIA_COMPANY = Path("/Users/joelc/Documents/Github/Media Company")
YT_API_DIR = MEDIA_COMPANY / ".studio" / "scripts"
CONTENT_DB = MEDIA_COMPANY / ".studio" / "content.db"
YT_DLP = "/Users/joelc/.local/bin/yt-dlp"
TMP_SUBS = Path("/tmp/yt_subs")
OUT_JSON = Path("/Users/joelc/.gemini/antigravity/scratch/virality-s1/reports/my_youtube_channels.json")

CHANNELS = [
    ("cedric_shorts", Path("~/.config/media-company/youtube").expanduser()),
    ("cedric_joel", Path("~/.config/media-company/youtube-cj").expanduser()),
]

sys.path.insert(0, str(YT_API_DIR))
import yt_api as y  # noqa: E402


def set_channel_conf(conf_dir: Path) -> None:
    """Point yt_api module globals to a channel's secret/token folder without mutating yt_api.py."""
    y.CONF = conf_dir
    y.SECRET = conf_dir / "client_secret.json"
    y.TOKEN = conf_dir / "token.json"


def parse_iso8601_duration(dur: str | None) -> int:
    """Convert ISO-8601 YouTube duration like PT1M6S into integer seconds."""
    if not dur:
        return 0
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", dur)
    if not m:
        return 0
    return int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + int(m[3] or 0)


def extract_video_id(url: str | None) -> str | None:
    """Extract 11-char YouTube video ID from shorts/watch/youtu.be URL."""
    if not url:
        return None
    patterns = [
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        r"[?&]v=([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def norm_title(title: str) -> str:
    """Normalize a video title for fallback matching."""
    t = title.lower()
    t = re.sub(r"#\w+", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return t.strip()


def clean_text(text: str) -> str:
    """Normalize spoken script/caption text cleanly."""
    t = html.unescape(text)
    t = re.sub(r"\[(Music|Applause|Laughter|Sound|SFX|Cheering|Silence)\]", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_lines_json(path: Path) -> str:
    """Read a Media Company lines.json file and join spoken lines."""
    data = json.loads(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
            else:
                txt = str(item).strip()
            if txt:
                parts.append(txt)
    elif isinstance(data, dict) and "lines" in data:
        for item in data["lines"]:
            txt = str(item.get("text", "") if isinstance(item, dict) else item).strip()
            if txt:
                parts.append(txt)
    return clean_text(" ".join(parts))


def parse_queue_md(queue_path: Path, base_folder: Path, folder_suffix: str) -> dict[str, tuple[Path, str]]:
    """Parse queue.md mapping video_id -> (lines.json path, title)."""
    mapping: dict[str, tuple[Path, str]] = {}
    if not queue_path.exists():
        return mapping
    for line in queue_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) < 4:
            continue
        status, folder, title = cells[1], cells[2], cells[3]
        m = re.search(r"\bdone\s+([A-Za-z0-9_-]{11})\b", status)
        if not m:
            continue
        vid = m.group(1)
        lines_path = base_folder / folder / folder_suffix
        if lines_path.exists():
            mapping[vid] = (lines_path, title)
    return mapping


def find_lines_near_asset(asset_path_str: str) -> Path | None:
    """Resolve an asset_path from content.db to its local lines.json if present."""
    if not asset_path_str:
        return None
    p = Path(asset_path_str)
    if not p.is_absolute():
        p = MEDIA_COMPANY / p
    # Check export dir, project root, edit dir, audio dir
    candidates = [
        p.parent / "lines.json",
        p.parent.parent / "lines.json",
        p.parent.parent / "edit" / "lines.json",
        p.parent.parent / "audio" / "lines.json",
        p.parent.parent / "exports" / "lines.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def build_local_script_index() -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Return (by_video_id, by_norm_title) mapping to (clean_script, relative_source_path)."""
    by_vid: dict[str, tuple[str, str]] = {}
    by_title: dict[str, tuple[str, str]] = {}

    # 1. queue.md mappings (exact video IDs)
    toon_dir = MEDIA_COMPANY / "Videos" / "toon-shorts"
    cj_dir = MEDIA_COMPANY / "Videos" / "cedric-joel"
    for qpath, bdir, suffix in [
        (toon_dir / "queue.md", toon_dir, "audio/lines.json"),
        (cj_dir / "queue.md", cj_dir, "audio/lines.json"),
    ]:
        for vid, (lpath, title) in parse_queue_md(qpath, bdir, suffix).items():
            txt = load_lines_json(lpath)
            if txt:
                rel = str(lpath.relative_to(MEDIA_COMPANY))
                by_vid[vid] = (txt, rel)
                nt = norm_title(title)
                if nt:
                    by_title.setdefault(nt, (txt, rel))

    # 2. content.db mappings (YouTube post URL -> asset_path -> lines.json)
    if CONTENT_DB.exists():
        conn = sqlite3.connect(f"file:{CONTENT_DB}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                """
                SELECT p.post_url, a.name, a.asset_path
                FROM posts p
                LEFT JOIN assets a ON p.asset_id = a.id
                WHERE lower(p.platform) LIKE '%you%' OR p.post_url LIKE '%youtu%'
                """
            ).fetchall()
            for url, name, ap in rows:
                vid = extract_video_id(url)
                lpath = find_lines_near_asset(ap)
                if vid and lpath:
                    txt = load_lines_json(lpath)
                    if txt:
                        rel = str(lpath.relative_to(MEDIA_COMPANY))
                        by_vid.setdefault(vid, (txt, rel))
                        if name:
                            nt = norm_title(name)
                            if nt:
                                by_title.setdefault(nt, (txt, rel))
        finally:
            conn.close()

    # 3. Direct folder scan for remaining local lines.json (toon-shorts, cedric-joel, toon-lighthouse, posts)
    scan_globs = [
        MEDIA_COMPANY / "Videos" / "cedric-joel" / "*" / "audio" / "lines.json",
        MEDIA_COMPANY / "Videos" / "toon-shorts" / "*" / "audio" / "lines.json",
        MEDIA_COMPANY / "Videos" / "toon-lighthouse" / "audio" / "lines.json",
        MEDIA_COMPANY / "Videos" / "posts" / "*" / "edit" / "lines.json",
        MEDIA_COMPANY / "Don't Spill it" / "posts" / "*" / "exports" / "lines.json",
        MEDIA_COMPANY / "Tales" / "posts" / "*" / "exports" / "lines.json",
    ]
    for pattern in scan_globs:
        parent = pattern
        # Use rglob/glob from MEDIA_COMPANY via Path.glob with relative pattern
        rel_pat = str(pattern.relative_to(MEDIA_COMPANY))
        for lpath in sorted(MEDIA_COMPANY.glob(rel_pat)):
            txt = load_lines_json(lpath)
            if not txt:
                continue
            rel = str(lpath.relative_to(MEDIA_COMPANY))
            # Try extracting title from folder name or script.md sibling if any
            folder_name = lpath.parent.parent.name if lpath.parent.name in ("audio", "edit", "exports") else lpath.parent.name
            slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", folder_name).replace("-", " ")
            nt = norm_title(slug)
            if nt:
                by_title.setdefault(nt, (txt, rel))

    # Special known match: Videos/toon-lighthouse -> fresnel lighthouse
    lh = MEDIA_COMPANY / "Videos" / "toon-lighthouse" / "audio" / "lines.json"
    if lh.exists():
        txt = load_lines_json(lh)
        if txt:
            rel = str(lh.relative_to(MEDIA_COMPANY))
            by_title.setdefault(norm_title("Why Lighthouse Lenses Look Like Beehives"), (txt, rel))

    return by_vid, by_title


def parse_vtt_file(vtt_path: Path) -> str:
    """Parse YouTube VTT captions (including rolling auto-subs) without duplicating lines."""
    raw = vtt_path.read_text(encoding="utf-8", errors="replace")
    # Strip header
    lines_out: list[str] = []
    seen_recent: list[str] = []

    blocks = re.split(r"\r?\n\r?\n+", raw)
    for block in blocks:
        block_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not block_lines:
            continue
        # Skip WEBVTT header / NOTE / STYLE
        if block_lines[0].startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        # Find timestamp line
        ts_idx = None
        for idx, ln in enumerate(block_lines):
            if "-->" in ln:
                ts_idx = idx
                break
        if ts_idx is None:
            continue
        text_lines = block_lines[ts_idx + 1 :]
        for raw_ln in text_lines:
            # Remove inline VTT cue tags like <00:00:00.100><c> word</c>
            cleaned = re.sub(r"<\d{2}:\d{2}:\d{2}\.\d{3}>", "", raw_ln)
            cleaned = re.sub(r"</?c[^>]*>", "", cleaned)
            cleaned = clean_text(cleaned)
            if not cleaned:
                continue
            # Deduplicate exact repeats from rolling captions
            if seen_recent and cleaned == seen_recent[-1]:
                continue
            if len(seen_recent) >= 2 and cleaned in seen_recent[-3:]:
                continue
            # Handle prefix extension in rolling captions
            if lines_out and cleaned.startswith(lines_out[-1] + " "):
                lines_out[-1] = cleaned
            elif lines_out and lines_out[-1].endswith(cleaned):
                continue
            else:
                lines_out.append(cleaned)
            seen_recent.append(cleaned)
            if len(seen_recent) > 6:
                seen_recent.pop(0)

    joined = clean_text(" ".join(lines_out))
    return joined


def fetch_yt_captions(video_id: str) -> str:
    """Fetch English captions for one video via yt-dlp into /tmp/yt_subs and clean up immediately."""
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
        "-o",
        out_tmpl,
        url,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=35, check=False)
        vtt_files = sorted(TMP_SUBS.glob(f"{video_id}*.vtt"))
        if not vtt_files:
            return ""
        # Prefer manual .en.vtt over auto-generated if multiple exist (though yt-dlp usually outputs .en.vtt)
        text = parse_vtt_file(vtt_files[0])
        return text
    except Exception:
        return ""
    finally:
        for f in TMP_SUBS.glob(f"{video_id}*"):
            try:
                f.unlink()
            except OSError:
                pass


def fetch_analytics_reports(channel_label: str) -> tuple[dict[str, dict[str, Any]], bool]:
    """Query YouTube Analytics API v2 (with shares, falling back without shares if rejected).

    Strictly read-only GET. Never logs tokens.
    """
    base_url = "https://youtubeanalytics.googleapis.com/v2/reports"
    full_metrics = (
        "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,"
        "likes,comments,shares,subscribersGained"
    )
    fallback_metrics = (
        "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,"
        "likes,comments,subscribersGained"
    )

    def query_once(metrics_str: str) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        start_index = 1
        page_size = 200
        while True:
            params = {
                "ids": "channel==MINE",
                "startDate": "2020-01-01",
                "endDate": date.today().isoformat(),
                "metrics": metrics_str,
                "dimensions": "video",
                "sort": "-views",
                "maxResults": page_size,
                "startIndex": start_index,
            }
            url = base_url + "?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + y.access_token()})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            cols = [c["name"] for c in data.get("columnHeaders", [])]
            rows = data.get("rows", [])
            for row in rows:
                rec = dict(zip(cols, row))
                vid = rec.pop("video")
                results[vid] = rec
            if len(rows) < page_size:
                break
            start_index += page_size
        return results

    try:
        return query_once(full_metrics), True
    except urllib.error.HTTPError as e:
        err_body = e.read().decode(errors="replace")[:300]
        print(f"[{channel_label}] Analytics with 'shares' failed ({e.code}: {err_body}); retrying without 'shares'.")
        return query_once(fallback_metrics), False


def fetch_channel_videos(channel_label: str, conf_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Fetch channel metadata, all uploads via playlistItems + videos.list, and Analytics metrics."""
    set_channel_conf(conf_dir)
    ch_resp, _ = y.call("GET", f"{y.API}/channels", {"part": "snippet,statistics,contentDetails", "mine": "true"})
    ch_item = ch_resp["items"][0]
    channel_id = ch_item["id"]
    channel_title = ch_item["snippet"]["title"]
    uploads_pid = ch_item["contentDetails"]["relatedPlaylists"]["uploads"]

    video_ids: list[str] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {
            "part": "contentDetails",
            "playlistId": uploads_pid,
            "maxResults": 50,
        }
        if page_token:
            params["pageToken"] = page_token
        pl_resp, _ = y.call("GET", f"{y.API}/playlistItems", params)
        for item in pl_resp.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                video_ids.append(vid)
        page_token = pl_resp.get("nextPageToken")
        if not page_token:
            break

    raw_videos: list[dict[str, Any]] = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        v_resp, _ = y.call(
            "GET",
            f"{y.API}/videos",
            {"part": "snippet,statistics,contentDetails,status", "id": ",".join(batch)},
        )
        raw_videos.extend(v_resp.get("items", []))

    analytics_by_vid, shares_supported = fetch_analytics_reports(channel_label)
    ch_meta = {
        "channel_label": channel_label,
        "channel_id": channel_id,
        "channel_title": channel_title,
        "uploads_playlist_id": uploads_pid,
        "playlist_video_count": len(video_ids),
        "shares_supported_in_analytics": shares_supported,
    }
    return ch_meta, [{"raw": rv, "analytics": analytics_by_vid.get(rv["id"], {})} for rv in raw_videos], shares_supported


def main() -> None:
    by_vid_local, by_title_local = build_local_script_index()
    print(f"Indexed {len(by_vid_local)} local video-id scripts and {len(by_title_local)} local title scripts.")

    TMP_SUBS.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    channel_summaries: list[dict[str, Any]] = []

    try:
        pending_caption_indices: list[int] = []

        for ch_label, conf_dir in CHANNELS:
            ch_meta, items, _ = fetch_channel_videos(ch_label, conf_dir)
            ch_records: list[dict[str, Any]] = []

            for entry in items:
                rv = entry["raw"]
                an = entry["analytics"]
                vid = rv["id"]
                snip = rv.get("snippet", {})
                stats = rv.get("statistics", {})
                cdet = rv.get("contentDetails", {})
                status = rv.get("status", {})

                title = snip.get("title", "")
                privacy = status.get("privacyStatus", "")
                duration_sec = parse_iso8601_duration(cdet.get("duration"))

                views_api = int(stats.get("viewCount", 0) or 0)
                views_an = int(an.get("views", 0) or 0)
                views = max(views_api, views_an)

                likes_api = int(stats.get("likeCount", 0) or 0)
                likes_an = int(an.get("likes", 0) or 0)
                likes = max(likes_api, likes_an)

                comments_api = int(stats.get("commentCount", 0) or 0)
                comments_an = int(an.get("comments", 0) or 0)
                comments = max(comments_api, comments_an)

                shares = int(an.get("shares", 0) or 0)
                subs_gained = int(an.get("subscribersGained", 0) or 0)
                est_min_watched = float(an.get("estimatedMinutesWatched", 0.0) or 0.0)
                avg_view_dur = float(an.get("averageViewDuration", 0.0) or 0.0)
                avg_view_pct = an.get("averageViewPercentage")
                avg_view_pct_val = float(avg_view_pct) if avg_view_pct is not None else None

                # Match local draft script
                script_text = ""
                script_source = "missing"
                local_path = None
                if vid in by_vid_local:
                    script_text, local_path = by_vid_local[vid]
                    script_source = "local_draft"
                else:
                    nt = norm_title(title)
                    if nt in by_title_local:
                        script_text, local_path = by_title_local[nt]
                        script_source = "local_draft"

                rec = {
                    "video_id": vid,
                    "channel_label": ch_label,
                    "channel_id": ch_meta["channel_id"],
                    "channel_title": ch_meta["channel_title"],
                    "title": title,
                    "published_at": snip.get("publishedAt", ""),
                    "privacy_status": privacy,
                    "publish_at": status.get("publishAt"),
                    "duration_sec": duration_sec,
                    "is_short_duration": 0 < duration_sec <= 180,
                    "views": views,
                    "views_data_api": views_api,
                    "views_analytics": views_an,
                    "estimatedMinutesWatched": est_min_watched,
                    "averageViewDuration": avg_view_dur,
                    "averageViewPercentage": avg_view_pct_val,
                    "likes": likes,
                    "comments": comments,
                    "shares": shares,
                    "subscribersGained": subs_gained,
                    "comment_rate": (comments / views) if views > 0 else 0.0,
                    "share_rate": (shares / views) if views > 0 else 0.0,
                    "like_rate": (likes / views) if views > 0 else 0.0,
                    "transcript": script_text,
                    "script_source": script_source,
                    "local_script_path": local_path,
                    "word_count": len(script_text.split()) if script_text else 0,
                }
                ch_records.append(rec)

            # Channel median views over public videos with valid duration (> 0s)
            pub_views = [r["views"] for r in ch_records if r["privacy_status"] == "public" and r["duration_sec"] > 0]
            if not pub_views:
                pub_views = [r["views"] for r in ch_records if r["views"] > 0] or [0]
            ch_median = float(statistics.median(pub_views))
            ch_meta["channel_median_views"] = ch_median
            ch_meta["total_exported"] = len(ch_records)
            ch_meta["public_count"] = sum(1 for r in ch_records if r["privacy_status"] == "public")
            ch_meta["private_count"] = sum(1 for r in ch_records if r["privacy_status"] == "private")
            ch_meta["unlisted_count"] = sum(1 for r in ch_records if r["privacy_status"] == "unlisted")

            for r in ch_records:
                r["channel_median_views"] = ch_median
                r["channel_outlier_x"] = (r["views"] / ch_median) if ch_median > 0 else 0.0

            base_idx = len(all_records)
            all_records.extend(ch_records)
            for offset, r in enumerate(ch_records):
                if r["script_source"] == "missing" and r["privacy_status"] in ("public", "unlisted") and r["duration_sec"] > 0:
                    pending_caption_indices.append(base_idx + offset)

            channel_summaries.append(ch_meta)

        print(f"Fetching yt-dlp captions for {len(pending_caption_indices)} public/unlisted videos without local drafts...")
        if pending_caption_indices:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                fut_to_idx = {
                    pool.submit(fetch_yt_captions, all_records[idx]["video_id"]): idx
                    for idx in pending_caption_indices
                }
                for fut in concurrent.futures.as_completed(fut_to_idx):
                    idx = fut_to_idx[fut]
                    cap = fut.result()
                    if cap:
                        all_records[idx]["transcript"] = cap
                        all_records[idx]["script_source"] = "yt_captions"
                        all_records[idx]["word_count"] = len(cap.split())

    finally:
        if TMP_SUBS.exists():
            shutil.rmtree(TMP_SUBS, ignore_errors=True)

    # Summary stats
    src_counts: dict[str, int] = {}
    for r in all_records:
        src_counts[r["script_source"]] = src_counts.get(r["script_source"], 0) + 1

    payload = {
        "exported_at": date.today().isoformat(),
        "total_videos": len(all_records),
        "script_source_counts": src_counts,
        "with_avg_view_pct": sum(1 for r in all_records if r["averageViewPercentage"] is not None),
        "channels": channel_summaries,
        "videos": all_records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")
    print("Total videos:", len(all_records))
    print("Script sources:", src_counts)
    print("With averageViewPercentage:", payload["with_avg_view_pct"])
    for cs in channel_summaries:
        print("Channel:", cs)


if __name__ == "__main__":
    main()
