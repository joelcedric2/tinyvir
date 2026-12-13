#!/usr/bin/env python3
"""Interactive Blind Human Evaluation CLI for the 100-pair unseen test kit.

Reads `experiments/human_blind_test_100pairs.csv` (strictly blind, no labels)
and grades human choices against `experiments/human_blind_test_key.json` (plus System 1).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_CSV = _ROOT_DIR / "experiments" / "human_blind_test_100pairs.csv"
_DEFAULT_KEY = _ROOT_DIR / "experiments" / "human_blind_test_key.json"
_DEFAULT_OUT = _ROOT_DIR / "experiments" / "human_blind_responses.csv"


def grade_responses(responses: dict[str, str], key_path: Path) -> None:
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    key_map = {p["pair_id"]: p for p in key_data["pairs"]}

    answered = [(pid, ans) for pid, ans in responses.items() if pid in key_map and ans in ("A", "B")]
    if not answered:
        print("No answered pairs to grade yet.")
        return

    h_correct = 0
    s1_correct = 0
    agree = 0
    by_domain: dict[str, list[tuple[bool, bool, bool]]] = {}

    for pid, h_ans in answered:
        k = key_map[pid]
        act = k["actual_winner"]
        s1 = k["s1_pred_winner"]
        hc = h_ans == act
        sc = s1 == act
        ag = h_ans == s1
        h_correct += int(hc)
        s1_correct += int(sc)
        agree += int(ag)
        by_domain.setdefault(k["domain"], []).append((hc, sc, ag))

    n = len(answered)
    print("\n" + "=" * 64)
    print(f"Blind Human Evaluation Summary (N={n} pairs)")
    print("=" * 64)
    print(f"Human Accuracy:            {h_correct / n:.4f} ({h_correct}/{n})")
    print(f"System-1 Accuracy:         {s1_correct / n:.4f} ({s1_correct}/{n})")
    print(f"Human-System1 Agreement:   {agree / n:.4f} ({agree}/{n})")
    print("-" * 64)
    for dom, items in sorted(by_domain.items()):
        m = len(items)
        print(
            f"  {dom:<22} N={m:3d} | Human={sum(x[0] for x in items)/m:.4f} | "
            f"S1={sum(x[1] for x in items)/m:.4f} | Agree={sum(x[2] for x in items)/m:.4f}"
        )
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind Human A/B Evaluation CLI")
    parser.add_argument("--csv", type=Path, default=_DEFAULT_CSV)
    parser.add_argument("--key", type=Path, default=_DEFAULT_KEY)
    parser.add_argument("--responses", type=Path, default=_DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=100, help="Max pairs for this session.")
    parser.add_argument("--grade-only", action="store_true", help="Grade existing responses CSV without prompting.")
    args = parser.parse_args()

    existing: dict[str, str] = {}
    if args.responses.exists():
        with args.responses.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("human_choice") in ("A", "B"):
                    existing[r["pair_id"]] = r["human_choice"]

    if args.grade_only:
        grade_responses(existing, args.key)
        return

    with args.csv.open("r", newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    asked = 0
    for row in pairs:
        pid = row["pair_id"]
        if pid in existing:
            continue
        if asked >= args.limit:
            break
        print("\n" + "-" * 72)
        print(f"[{pid}] Domain: {row['domain']} | Context: {row['topic_or_niche']}")
        print(f"\n--- SCRIPT A ---\n{row['script_a'][:1200]}")
        print(f"\n--- SCRIPT B ---\n{row['script_b'][:1200]}")
        while True:
            ans = input("\nWhich wins on organic engagement rate? [A / B / S(skip) / Q(quit)]: ").strip().upper()
            if ans in ("A", "B", "S", "Q"):
                break
        if ans == "Q":
            break
        if ans in ("A", "B"):
            existing[pid] = ans
            asked += 1

    args.responses.parent.mkdir(parents=True, exist_ok=True)
    with args.responses.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "human_choice"])
        w.writeheader()
        for pid in sorted(existing):
            w.writerow({"pair_id": pid, "human_choice": existing[pid]})

    grade_responses(existing, args.key)


if __name__ == "__main__":
    main()
