#!/usr/bin/env python3
"""Build the scene manifest (JSONL) from:
  * Places365 (train_standard list + images), mapped with taxonomy.PLACES365_MAP;
  * in-house folders laid out as <root>/<scene>/<image> (viewfinder captures,
    licensed professional work), optionally with <image>.json side-cars holding
    soft labels such as {"portrait": 0.7, "coast": 0.3} and a "group" id.

  python -m scene.prepare_manifest --places-list places365_train_standard.txt \
      --places-root places365/ --custom-root inhouse/ --out data/scene.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from luma_train.taxonomy import CLASS_INDEX, map_places365

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def places_rows(list_file: Path, categories_file: Path | None, root_prefix: str, cap: int):
    names = None
    if categories_file:
        names = {}
        for line in categories_file.read_text().splitlines():
            cat, idx = line.rsplit(" ", 1)
            names[int(idx)] = cat
    per_class = Counter()
    for line in list_file.read_text().splitlines():
        rel, *rest = line.split()
        cat = names[int(rest[0])] if names and rest else "/" + "/".join(rel.split("/")[:-1])
        scene = map_places365(cat)
        if scene is None or per_class[scene] >= cap:
            continue
        per_class[scene] += 1
        yield {"path": f"{root_prefix}{rel.lstrip('/')}", "labels": {scene: 1.0},
               "source": "places365", "weight": 0.7}


def custom_rows(root: Path, prefix: str):
    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if scene_dir.name not in CLASS_INDEX:
            raise SystemExit(f"unknown scene folder: {scene_dir.name}")
        for img in sorted(scene_dir.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXT:
                continue
            row = {"path": f"{prefix}{img.relative_to(root)}", "labels": {scene_dir.name: 1.0},
                   "source": "inhouse", "weight": 1.5}   # in-domain data counts more
            side = img.with_suffix(img.suffix + ".json")
            if side.exists():
                meta = json.loads(side.read_text())
                row["labels"] = meta.get("labels", row["labels"])
                if "group" in meta:
                    row["group"] = meta["group"]
            yield row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--places-list", type=Path)
    ap.add_argument("--places-categories", type=Path)
    ap.add_argument("--places-prefix", default="places365/")
    ap.add_argument("--places-cap", type=int, default=6000, help="max images per Luma class from Places365")
    ap.add_argument("--custom-root", type=Path)
    ap.add_argument("--custom-prefix", default="inhouse/")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    counts = Counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8") as f:
        sources = []
        if a.places_list:
            sources.append(places_rows(a.places_list, a.places_categories, a.places_prefix, a.places_cap))
        if a.custom_root:
            sources.append(custom_rows(a.custom_root, a.custom_prefix))
        for src in sources:
            for row in src:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[max(row["labels"], key=row["labels"].get)] += 1
    for k in CLASS_INDEX:
        print(f"{k:16s} {counts[k]}")
    missing = [k for k in CLASS_INDEX if counts[k] == 0]
    if missing:
        print("WARNING: no data for", missing)


if __name__ == "__main__":
    main()
