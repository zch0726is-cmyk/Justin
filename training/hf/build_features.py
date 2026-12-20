#!/usr/bin/env python3
"""Frozen-backbone features from the Hugging Face downloads (CPU path).

    python -m hf.build_features scene     --data /data/luma-hf --out feats/scene.npz
    python -m hf.build_features aesthetic --data /data/luma-hf --out feats/aesthetic.npz

Scene targets come from: Places365 (taxonomy.PLACES365_MAP; dark city frames
-> nightCity), Food-101 (food), Oxford-IIIT Pets (pet), COCO person boxes
(portrait: one or two people, the largest >= 12 % of the frame; group: >= 3
people covering >= 15 %), RVL-CDIP (document). sunset/sky/flower etc. get only
what Places provides; classes with no data are reported, not invented.

Aesthetic rows come from the AVA 10 % subset: 10-bin vote counts per image.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from luma_train.data import split_of  # noqa: E402
from luma_train.taxonomy import CLASS_INDEX, SCENE_CLASSES, map_places365, soft_target  # noqa: E402

SCENE_BACKBONE = "convnext_nano.in12k_ft_in1k"
AESTHETIC_BACKBONE = "vit_base_patch32_clip_224.openai"
SIZE = 224
PER_SCENE_CAP = 2000
NIGHT_LUMA = 0.22
CITY = {"architecture", "street"}


def _pq():
    import pyarrow.parquet as pq
    return pq


def _open(b: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(b)).convert("RGB")


# ---------------------------------------------------------------- candidates

def scene_candidates(data: Path) -> list[tuple[str, str, object]]:
    """(scene, key, loader) with cheap metadata only; images decoded later."""
    pq = _pq()
    out: list[tuple[str, str, object]] = []

    names = json.loads((data / "places" / "labels.json").read_text())
    for f in sorted((data / "places").glob("subset-*.parquet")):
        if f.stat().st_size == 0:
            continue
        labels = pq.read_table(f, columns=["label"]).column("label").to_pylist()
        for row, lab in enumerate(labels):
            scene = map_places365(names[lab].replace(" ", "_"))
            if scene:
                out.append((scene, f"places/{f.stem}/{row}", ("parquet", f, row, "image")))

    for f in sorted((data / "food").rglob("*.parquet")):
        n = pq.ParquetFile(f).metadata.num_rows
        out += [("food", f"food/{f.stem}/{r}", ("parquet", f, r, "image")) for r in range(n)]

    for f in sorted((data / "pets").rglob("*.parquet")):
        n = pq.ParquetFile(f).metadata.num_rows
        out += [("pet", f"pets/{f.stem}/{r}", ("parquet", f, r, "img")) for r in range(n)]

    for f in sorted((data / "coco").rglob("*.parquet")):
        t = pq.read_table(f, columns=["image_id", "width", "height", "objects"]).to_pylist()
        for row, r in enumerate(t):
            w, h = r["width"], r["height"]
            areas = sorted(
                ((b[2] - b[0]) * (b[3] - b[1]) / (w * h)  # COCO here is x1, y1, x2, y2
                 for c, b in zip(r["objects"]["category"], r["objects"]["bbox"]) if c == 0),
                reverse=True)
            big = [a for a in areas if a >= 0.02]
            if 1 <= len(big) <= 2 and areas[0] >= 0.12:
                scene = "portrait"
            elif len([a for a in areas if a >= 0.01]) >= 3 and sum(areas) >= 0.15:
                scene = "group"
            else:
                continue
            out.append((scene, f"coco/{r['image_id']}", ("parquet", f, row, "image")))

    for p in sorted((data / "docs").rglob("*")):
        if p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
            out.append(("document", f"docs/{p.parent.name}/{p.name}", ("file", p)))
    return out


class RowReader:
    """Caches one decoded parquet column at a time (rows are read in order)."""

    def __init__(self):
        self.key = None
        self.col = None

    def get(self, f: Path, row: int, column: str) -> bytes:
        if self.key != (f, column):
            self.col = _pq().read_table(f, columns=[column]).column(column).to_pylist()
            self.key = (f, column)
        v = self.col[row]
        return v["bytes"] if isinstance(v, dict) else v


def load(loader, rows: RowReader):
    if loader[0] == "file":
        return _open(loader[1].read_bytes())
    _, f, row, column = loader
    return _open(rows.get(f, row, column))


# ---------------------------------------------------------------- transforms

def center_crop_tensor(img, mean, std):
    import torch
    w, h = img.size
    s = SIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), resample=3)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    a = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(((a - mean) / std).transpose(2, 0, 1).copy())


def letterbox_tensor(img, mean, std):
    """Whole frame, black bars: composition is what the aesthetic model judges.
    Matches Vision's .scaleFit in AestheticModelRunner."""
    import torch
    from PIL import Image
    w, h = img.size
    s = SIZE / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), resample=3)
    canvas = Image.new("RGB", (SIZE, SIZE))
    canvas.paste(img, ((SIZE - img.size[0]) // 2, (SIZE - img.size[1]) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(((a - mean) / std).transpose(2, 0, 1).copy())


def backbone(name: str):
    import timm
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    m = timm.create_model(name, pretrained=True, num_classes=0).eval()
    cfg = m.pretrained_cfg
    mean = np.array(cfg["mean"], dtype=np.float32)
    std = np.array(cfg["std"], dtype=np.float32)
    return m, mean, std


def run_batches(model, tensors, batch=64):
    import torch
    feats = []
    with torch.inference_mode():
        for i in range(0, len(tensors), batch):
            feats.append(model(torch.stack(tensors[i:i + batch])).float().numpy())
    return np.concatenate(feats) if feats else np.zeros((0, model.num_features), np.float32)


# ---------------------------------------------------------------- builders

def build_scene(data: Path, out: Path, cap: int, seed: int) -> dict:
    cands = scene_candidates(data)
    rng = random.Random(seed)
    by_scene: dict[str, list] = defaultdict(list)
    for c in cands:
        by_scene[c[0]].append(c)
    chosen = []
    for scene, items in by_scene.items():
        rng.shuffle(items)
        chosen += items[:cap]
    chosen.sort(key=lambda c: (str(c[2][1]), c[2][2] if c[2][0] == "parquet" else 0))
    print("candidates:", {k: len(v) for k, v in sorted(by_scene.items())}, flush=True)

    model, mean, std = backbone(SCENE_BACKBONE)
    rows = RowReader()
    feats, targets, keys, scenes = [], [], [], []
    pending, meta = [], []
    t0 = time.time()

    def flush():
        if pending:
            feats.append(run_batches(model, pending))
            for scene, key in meta:
                targets.append(soft_target({scene: 1.0}))
                keys.append(key)
                scenes.append(scene)
            pending.clear()
            meta.clear()

    for n, (scene, key, loader) in enumerate(chosen, 1):
        try:
            img = load(loader, rows)
        except Exception as e:  # corrupt image: skip, but say so
            print(f"skip {key}: {e}", flush=True)
            continue
        if scene in CITY:
            gray = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            if gray.mean() < NIGHT_LUMA:
                scene = "nightCity"
        pending.append(center_crop_tensor(img, mean, std))
        meta.append((scene, key))
        if len(pending) == 256:
            flush()
        if n % 2000 == 0:
            print(f"  {n}/{len(chosen)} images, {n / (time.time() - t0):.1f} img/s", flush=True)
    flush()

    feats_arr = np.concatenate(feats).astype(np.float16)
    counts = Counter(scenes)
    np.savez_compressed(out, feats=feats_arr, targets=np.array(targets, np.float32),
                        keys=np.array(keys), scenes=np.array(scenes),
                        splits=np.array([split_of(k) for k in keys]), backbone=SCENE_BACKBONE)
    missing = [c for c in SCENE_CLASSES if counts[c] == 0]
    return {"images": len(keys), "per_class": dict(sorted(counts.items())), "no_data": missing,
            "seconds": round(time.time() - t0)}


def build_aesthetic(data: Path, out: Path, limit: int | None) -> dict:
    pq = _pq()
    model, mean, std = backbone(AESTHETIC_BACKBONE)
    feats, dists, keys, splits = [], [], [], []
    t0 = time.time()
    seen = 0
    for f in sorted((data / "ava").rglob("*.parquet")):
        split = "train" if f.name.startswith("train") else "val"
        t = pq.read_table(f, columns=["image_id", "image", "rating_counts"])
        ids = t.column("image_id").to_pylist()
        counts = t.column("rating_counts").to_pylist()
        images = t.column("image")
        pending = []
        for i in range(t.num_rows):
            if limit and seen >= limit:
                break
            try:
                img = _open(images[i].as_py()["bytes"])
            except Exception as e:
                print(f"skip ava {ids[i]}: {e}", flush=True)
                continue
            c = np.array(counts[i], dtype=np.float32)
            if c.sum() <= 0:
                continue
            pending.append(letterbox_tensor(img, mean, std))
            dists.append(c / c.sum())
            keys.append(str(ids[i]))
            splits.append(split)
            seen += 1
            if len(pending) == 256:
                feats.append(run_batches(model, pending))
                pending = []
                print(f"  {seen} images, {seen / (time.time() - t0):.1f} img/s", flush=True)
        if pending:
            feats.append(run_batches(model, pending))
        del t, images
        if limit and seen >= limit:
            break
    np.savez_compressed(out, feats=np.concatenate(feats).astype(np.float16),
                        dists=np.array(dists, np.float32), keys=np.array(keys),
                        splits=np.array(splits), backbone=AESTHETIC_BACKBONE)
    return {"images": len(keys), "train": splits.count("train"), "val": splits.count("val"),
            "seconds": round(time.time() - t0)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["scene", "aesthetic"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=PER_SCENE_CAP)
    ap.add_argument("--limit", type=int, help="aesthetic: stop after N images")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "scene":
        info = build_scene(args.data, args.out, args.cap, args.seed)
    else:
        info = build_aesthetic(args.data, args.out, args.limit)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    args.out.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
