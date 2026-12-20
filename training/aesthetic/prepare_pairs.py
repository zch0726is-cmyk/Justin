#!/usr/bin/env python3
"""Turn raw human preference annotations into training pairs.

Input JSONL, one judgement per line (from an annotation tool, or opt-in in-app
signals such as "kept frame A of a burst and deleted B"):
    {"a": "img/1.jpg", "b": "img/2.jpg", "choice": "a", "annotator": "u17", "group": "burst_3"}
Output JSONL rows for train_aesthetic.py:
    {"winner": ..., "loser": ..., "votes_for": 4, "votes": 5, "group": ...}

Annotators who disagree with the majority far more than average are
down-weighted (their votes count 0.5) to reduce noise.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from luma_train.data import read_jsonl


def aggregate(rows, min_votes: int = 1, unreliable: set[str] = frozenset()):
    votes = defaultdict(lambda: [0.0, 0.0, None])     # (x, y) sorted -> [votes x, votes y, group]
    for r in rows:
        a, b = r["a"], r["b"]
        if a == b or r.get("choice") not in ("a", "b"):
            continue
        key = tuple(sorted((a, b)))
        w = 0.5 if r.get("annotator") in unreliable else 1.0
        winner = a if r["choice"] == "a" else b
        votes[key][0 if winner == key[0] else 1] += w
        votes[key][2] = votes[key][2] or r.get("group")
    out = []
    for (x, y), (vx, vy, group) in votes.items():
        total = vx + vy
        if total < min_votes or vx == vy:
            continue
        win, lose, vf = (x, y, vx) if vx > vy else (y, x, vy)
        out.append({"winner": win, "loser": lose, "votes_for": round(vf), "votes": round(total),
                    "group": group or win})
    return out


def unreliable_annotators(rows, threshold: float = 1.6):
    rows = list(rows)
    majority = {(p["winner"], p["loser"]) for p in aggregate(rows)}
    agree, seen = defaultdict(int), defaultdict(int)
    for r in rows:
        if r.get("choice") not in ("a", "b"):
            continue
        win, lose = (r["a"], r["b"]) if r["choice"] == "a" else (r["b"], r["a"])
        if (win, lose) in majority or (lose, win) in majority:
            seen[r.get("annotator")] += 1
            agree[r.get("annotator")] += (win, lose) in majority
    if not seen:
        return set()
    overall = 1 - sum(agree.values()) / sum(seen.values())
    return {a for a in seen if seen[a] >= 20 and (1 - agree[a] / seen[a]) > threshold * max(overall, 0.05)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-votes", type=int, default=1)
    a = ap.parse_args()
    rows = list(read_jsonl(a.raw))
    bad = unreliable_annotators(rows)
    pairs = aggregate(rows, a.min_votes, bad)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs, {len(bad)} down-weighted annotators")


if __name__ == "__main__":
    main()
