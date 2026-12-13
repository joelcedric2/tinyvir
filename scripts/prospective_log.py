#!/usr/bin/env python3
"""Live Prospective Validation Log & CLI for System-1 Viral Script A/B Scorer.

Subcommands:
  freeze       Hash draft script (SHA-256), score via System 1 ensemble, freeze immutable prediction.
  log-outcome  Attach real post-publish outcome metrics to a frozen prediction & compute live Brier/ECE/Spearman.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_CSV = _ROOT_DIR / "experiments" / "prospective_log.csv"

CSV_COLUMNS = [
    "prediction_id",
    "frozen_at_utc",
    "status",
    "channel",
    "batch_id",
    "title",
    "script_sha256",
    "word_count",
    "est_duration_sec",
    "pred_comment",
    "pred_share",
    "pred_save",
    "pred_like",
    "pred_reach",
    "pred_composite",
    "calibrated_win_prob_vs_median",
    "video_id",
    "outcome_logged_at_utc",
    "actual_views",
    "actual_avg_view_pct",
    "actual_comments",
    "actual_likes",
    "actual_comment_rate",
    "actual_like_rate",
    "actual_outlier_x",
]


def _sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _load_calibration_params(cal_json: Path) -> tuple[float, float]:
    if cal_json.exists():
        data = json.loads(cal_json.read_text(encoding="utf-8"))
        ens_cal = data.get("ensemble_calibration", data)
        return float(ens_cal.get("temp_scale_a", 11.0)), float(ens_cal.get("val_median_composite", 0.50))
    return 11.0, 0.50


def _score_script_via_ab(script_text: str, title: str, remote: str | None) -> dict[str, Any]:
    ab_script = _ROOT_DIR / "scripts" / "ab_score.py"
    payload_in = json.dumps([{"id": title[:40] or "draft", "text": script_text}])
    if remote:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            remote,
            "/home/cedricjoel2/virality-s1/.venv/bin/python",
            "/home/cedricjoel2/virality-s1/scripts/ab_score.py",
            "--stdin",
            "--json_only",
            "--model",
            "ensemble",
        ]
    else:
        cmd = [
            sys.executable,
            str(ab_script),
            "--stdin",
            "--json_only",
            "--model",
            "ensemble",
        ]
    proc = subprocess.run(cmd, input=payload_in, text=True, capture_output=True, check=True)
    res = json.loads(proc.stdout)
    return res["rankings"][0]


def ensure_log_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()


def _jsonl_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".jsonl")


def cmd_freeze(args: argparse.Namespace) -> None:
    script_path = Path(args.file)
    if not script_path.exists():
        raise SystemExit(f"Script file not found: {script_path}")
    text = script_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("Script file is empty.")

    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pred_id = f"P{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d%H%M%S')}_{sha256[:8]}"

    remote = None if args.local else args.remote
    ranking = _score_script_via_ab(text, args.title, remote=remote)
    temp_a, val_med = _load_calibration_params(_ROOT_DIR / "experiments" / "calibration_reliability.json")
    comp = float(ranking["composite"])
    win_prob = _sigmoid(temp_a * (comp - val_med))

    row = {
        "prediction_id": pred_id,
        "frozen_at_utc": now_utc,
        "status": "FROZEN",
        "channel": args.channel,
        "batch_id": args.batch_id or "",
        "title": args.title,
        "script_sha256": sha256,
        "word_count": int(ranking["word_count"]),
        "est_duration_sec": float(ranking["est_duration_sec"]),
        "pred_comment": float(ranking["heads"]["comment"]),
        "pred_share": float(ranking["heads"]["share"]),
        "pred_save": float(ranking["heads"]["save"]),
        "pred_like": float(ranking["heads"]["like"]),
        "pred_reach": float(ranking["heads"]["reach"]),
        "pred_composite": round(comp, 4),
        "calibrated_win_prob_vs_median": round(win_prob, 4),
        "video_id": "",
        "outcome_logged_at_utc": "",
        "actual_views": "",
        "actual_avg_view_pct": "",
        "actual_comments": "",
        "actual_likes": "",
        "actual_comment_rate": "",
        "actual_like_rate": "",
        "actual_outlier_x": "",
    }

    csv_path = Path(args.log_csv)
    ensure_log_header(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerow(row)

    jsonl_path = _jsonl_path(csv_path)
    jsonl_record = {**row, "script_text": text}
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsonl_record) + "\n")

    print(f"FROZEN {pred_id} | sha256={sha256[:12]} | comp={comp:.4f} | P(win vs median)={win_prob:.3f}")


def _fetch_yt_public_stats(video_id: str) -> dict[str, Any]:
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "YOUTUBE_API_KEY env var not set. Pass --views/--comments/--likes manually or export YOUTUBE_API_KEY."
        )
    url = (
        f"https://www.googleapis.com/youtube/v3/videos"
        f"?part=statistics&id={video_id}&key={api_key}"
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("items", [])
    if not items:
        raise RuntimeError(f"Video ID {video_id} not found via YouTube Data API.")
    stats = items[0].get("statistics", {})
    views = int(stats.get("viewCount", 0))
    comments = int(stats.get("commentCount", 0))
    likes = int(stats.get("likeCount", 0))
    return {
        "views": views,
        "comments": comments,
        "likes": likes,
        "comment_rate": comments / max(1, views),
        "like_rate": likes / max(1, views),
    }


def _spearman_list(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    rx = sorted(range(n), key=lambda i: x[i])
    ry = sorted(range(n), key=lambda i: y[i])
    rank_x = [0.0] * n
    rank_y = [0.0] * n
    for r, idx in enumerate(rx):
        rank_x[idx] = float(r)
    for r, idx in enumerate(ry):
        rank_y[idx] = float(r)
    mx = sum(rank_x) / n
    my = sum(rank_y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rank_x, rank_y))
    den = math.sqrt(sum((a - mx) ** 2 for a in rank_x) * sum((b - my) ** 2 for b in rank_y))
    return (num / den) if den > 1e-12 else 0.0


def cmd_log_outcome(args: argparse.Namespace) -> None:
    csv_path = Path(args.log_csv)
    if not csv_path.exists():
        raise SystemExit(f"Log file does not exist: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    target_row = None
    for r in rows:
        if r["prediction_id"] == args.prediction_id:
            target_row = r
            break
    if target_row is None:
        raise SystemExit(f"prediction_id '{args.prediction_id}' not found in {csv_path}")

    views = args.views
    comments = args.comments
    likes = args.likes
    comment_rate = args.comment_rate
    like_rate = args.like_rate

    if args.fetch_yt:
        fetched = _fetch_yt_public_stats(args.video_id)
        views = fetched["views"] if views is None else views
        comments = fetched["comments"] if comments is None else comments
        likes = fetched["likes"] if likes is None else likes
        comment_rate = fetched["comment_rate"] if comment_rate is None else comment_rate
        like_rate = fetched["like_rate"] if like_rate is None else like_rate

    if views is not None and views > 0:
        if comment_rate is None and comments is not None:
            comment_rate = comments / views
        if like_rate is None and likes is not None:
            like_rate = likes / views

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    target_row["status"] = "OUTCOME_LOGGED"
    target_row["video_id"] = args.video_id
    target_row["outcome_logged_at_utc"] = now_utc
    if views is not None:
        target_row["actual_views"] = str(views)
    if args.avg_view_pct is not None:
        target_row["actual_avg_view_pct"] = str(args.avg_view_pct)
    if comments is not None:
        target_row["actual_comments"] = str(comments)
    if likes is not None:
        target_row["actual_likes"] = str(likes)
    if comment_rate is not None:
        target_row["actual_comment_rate"] = f"{comment_rate:.6f}"
    if like_rate is not None:
        target_row["actual_like_rate"] = f"{like_rate:.6f}"
    if args.outlier_x is not None:
        target_row["actual_outlier_x"] = f"{args.outlier_x:.4f}"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = _jsonl_path(csv_path)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "outcome_logged", **target_row}) + "\n")

    # Compute live prospective Brier / ECE / Spearman across OUTCOME_LOGGED rows
    logged = [r for r in rows if r["status"] == "OUTCOME_LOGGED" and r["actual_outlier_x"]]
    print(f"Updated {args.prediction_id} -> video_id={args.video_id} (total logged with outlier_x: {len(logged)})")
    if logged:
        probs = [float(r["calibrated_win_prob_vs_median"]) for r in logged]
        outs = [float(r["actual_outlier_x"]) for r in logged]
        comps = [float(r["pred_composite"]) for r in logged]
        labels = [1.0 if o >= 1.0 else 0.0 for o in outs]
        brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(logged)
        ece = abs(sum(probs) / len(logged) - sum(labels) / len(logged))
        rho = _spearman_list(comps, outs)
        rho_str = f"{rho:.4f}" if rho is not None else "N/A (need >=3 logged)"
        print(f"Live Prospective Metrics (N={len(logged)}): Brier={brier:.4f} | 1-bin CalGap={ece:.4f} | Spearman(comp, outlier_x)={rho_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Prospective Validation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_f = sub.add_parser("freeze", help="Hash & score a draft script before publishing.")
    p_f.add_argument("--title", required=True)
    p_f.add_argument("--file", required=True)
    p_f.add_argument("--channel", default="cedric-joel")
    p_f.add_argument("--batch-id", default="")
    p_f.add_argument("--remote", default="dell")
    p_f.add_argument("--local", action="store_true", help="Score locally without SSH.")
    p_f.add_argument("--log-csv", default=str(_DEFAULT_LOG_CSV))
    p_f.set_defaults(func=cmd_freeze)

    p_o = sub.add_parser("log-outcome", help="Record post-publish outcome and compute live metrics.")
    p_o.add_argument("--prediction-id", required=True)
    p_o.add_argument("--video-id", required=True)
    p_o.add_argument("--views", type=int, default=None)
    p_o.add_argument("--avg-view-pct", type=float, default=None)
    p_o.add_argument("--comments", type=int, default=None)
    p_o.add_argument("--likes", type=int, default=None)
    p_o.add_argument("--comment-rate", type=float, default=None)
    p_o.add_argument("--like-rate", type=float, default=None)
    p_o.add_argument("--outlier-x", type=float, default=None)
    p_o.add_argument("--fetch-yt", action="store_true")
    p_o.add_argument("--log-csv", default=str(_DEFAULT_LOG_CSV))
    p_o.set_defaults(func=cmd_log_outcome)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
