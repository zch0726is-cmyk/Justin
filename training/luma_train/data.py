"""Manifest-based datasets.

A manifest is JSON Lines. Scene rows:
    {"path": "img/123.jpg", "labels": {"portrait": 0.7, "coast": 0.3}, "source": "places365", "weight": 1.0}
Aesthetic rows (distribution from ratings, any number of bins resampled to 10):
    {"path": "img/9.jpg", "dist": [..10 floats..], "source": "expert_panel"}
Preference rows (human A/B choices):
    {"winner": "img/a.jpg", "loser": "img/b.jpg", "votes_for": 4, "votes": 5, "group": "burst_771"}

Splits are assigned by a hash of a grouping key (burst / scene id when present,
otherwise the file path) so near-duplicates never leak between train and val.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .taxonomy import soft_target


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: {e}") from e


def split_of(key: str, val_fraction: float = 0.1, test_fraction: float = 0.05) -> str:
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_fraction:
        return "test"
    if h < test_fraction + val_fraction:
        return "val"
    return "train"


def resample_dist(dist: list[float], bins: int = 10) -> list[float]:
    """Resample a rating histogram with any number of bins to `bins` bins by
    linear interpolation of the CDF, then normalise."""
    total = float(sum(dist))
    if total <= 0:
        raise ValueError("empty distribution")
    src = [d / total for d in dist]
    if len(src) == bins:
        return src
    cdf = [0.0]
    for v in src:
        cdf.append(cdf[-1] + v)

    def cdf_at(x: float) -> float:                 # x in [0, 1]
        pos = x * len(src)
        i = min(int(pos), len(src) - 1)
        frac = pos - i
        return cdf[i] + frac * (cdf[i + 1] - cdf[i])

    out = [cdf_at((k + 1) / bins) - cdf_at(k / bins) for k in range(bins)]
    s = sum(out)
    return [v / s for v in out]


@dataclass
class SceneItem:
    path: str
    target: list[float]
    weight: float
    split: str


def load_scene_manifest(path: str | Path, smoothing: float = 0.05) -> list[SceneItem]:
    items = []
    for row in read_jsonl(path):
        key = row.get("group") or row["path"]
        items.append(SceneItem(path=row["path"], target=soft_target(row["labels"], smoothing),
                               weight=float(row.get("weight", 1.0)), split=row.get("split") or split_of(key)))
    return items


def class_balance_weights(items: Iterable[SceneItem], power: float = 0.5) -> list[float]:
    """Per-class loss weights ∝ (frequency)^-power, normalised to mean 1."""
    items = list(items)
    if not items:
        return []
    n = len(items[0].target)
    freq = [0.0] * n
    for it in items:
        for i, v in enumerate(it.target):
            freq[i] += v
    w = [(f + 1.0) ** -power for f in freq]
    mean = sum(w) / n
    return [x / mean for x in w]
