#!/usr/bin/env python3
"""Shared-backbone features for the LumaVision heads (CPU path).

    python -m hf.vision_feats SOURCE --data /data/luma-hf --out feats/clip_SOURCE.npz

All heads of LumaVision sit on one frozen CLIP ViT-B/32 image tower
(vit_base_patch32_clip_224.openai, 768-d pooled features) with the whole
frame letterboxed to 224 x 224, which is what Vision's .scaleFit feeds the
model on the phone. One backbone pass then serves scene, aesthetic,
composition, lighting and portrait.

Sources (labels are the datasets' own human annotations unless noted):
  scene  Places365 / Food-101 / Pets / COCO / RVL-CDIP, as build_features scene
  aadb   AADB: overall score + 11 attributes (rule of thirds, balancing
         elements, symmetry, repetition, object emphasis, depth of field,
         colour harmony, vivid colour, content, light, motion blur), [-1, 1]
  gaic   GAIC cropping: up to 24 scored crops per image (composition of the
         crop, 1-5); grouped by source image for ranking
  koniq  KonIQ-10k: technical quality MOS (0-100)
  spaq   SPAQ smartphone photos: MOS + brightness, colourfulness, contrast,
         noisiness, sharpness (0-100) and the "night scene" tag
  tad    TAD66K theme subsets: portrait / people / family scores (portrait
         aesthetics) and lighting themes (night, moon, sunset, sun, clouds,
         light) against everyday daylight themes (park, green, house)
  eyes   Open / closed eyes (AI-generated faces, ODC-BY): square crop around
         the eyes, like the face crop the app runs
AVA features from build_features aesthetic use the same backbone and
letterbox, so they are reused as they are.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.build_features import (AESTHETIC_BACKBONE, CITY, NIGHT_LUMA, RowReader, backbone,  # noqa: E402
                               letterbox_tensor, load, scene_candidates)
from luma_train.data import split_of  # noqa: E402
from luma_train.taxonomy import soft_target  # noqa: E402

BACKBONE = AESTHETIC_BACKBONE
AADB_ATTRS = ["score", "RuleOfThirds", "BalacingElements", "Symmetry", "Repetition", "Object", "DoF",
              "ColorHarmony", "VividColor", "Content", "Light", "MotionBlur"]
SPAQ_ATTRS = ["MOS", "Brightness", "Colorfulness", "Contrast", "Noisiness", "Sharpness"]
TAD_PORTRAIT = ["portrait", "people", "family"]
TAD_LIGHT = {"night": "night", "moon": "night", "sunset": "golden", "sun": "sunny", "clouds": "overcast",
             "light": "artificial", "park": "daylight", "green": "daylight", "house": "daylight"}
LIGHT_CLASSES = ["night", "golden", "sunny", "overcast", "artificial", "daylight"]
GAIC_PER_IMAGE = 24


def _open(b: bytes):
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (896, 896))
    return im.convert("RGB")


class Extractor:
    """Batches letterboxed tensors through the backbone; decoding runs in threads."""

    def __init__(self):
        import torch
        self.torch = torch
        self.model, self.mean, self.std = backbone(BACKBONE)
        self.pool = ThreadPoolExecutor(3)
        self.feats: list[np.ndarray] = []
        self.rows: list[dict] = []
        self.t0 = time.time()

    def run(self, jobs, batch=192):
        """jobs: iterable of (row_dict, fn -> PIL image or None)."""
        chunk = []
        for job in jobs:
            chunk.append(job)
            if len(chunk) == batch:
                self._flush(chunk)
                chunk = []
        if chunk:
            self._flush(chunk)

    def _prep(self, job):
        row, fn = job
        try:
            img = fn()
        except Exception as e:  # corrupt or missing image: skip, but say so
            print(f"skip {row.get('key')}: {e}", flush=True)
            return None
        if img is None:
            return None
        return row, letterbox_tensor(img, self.mean, self.std)

    def _flush(self, chunk):
        done = [r for r in self.pool.map(self._prep, chunk) if r is not None]
        if not done:
            return
        with self.torch.inference_mode():
            f = self.model(self.torch.stack([t for _, t in done])).float().numpy()
        self.feats.append(f.astype(np.float16))
        self.rows += [r for r, _ in done]
        n = len(self.rows)
        print(f"  {n} images, {n / (time.time() - self.t0):.1f} img/s", flush=True)

    def save(self, out: Path, **extra) -> dict:
        keys = sorted({k for r in self.rows for k in r})
        arrays = {}
        for k in keys:
            vals = [r.get(k) for r in self.rows]
            if all(isinstance(v, str) or v is None for v in vals):
                arrays[k] = np.array(["" if v is None else v for v in vals])
            else:
                arrays[k] = np.array([np.nan if v is None else v for v in vals], dtype=np.float32)
        np.savez_compressed(out, feats=np.concatenate(self.feats), backbone=BACKBONE, **arrays, **extra)
        return {"images": len(self.rows), "seconds": round(time.time() - self.t0)}


# ------------------------------------------------------------------ sources

def jobs_scene(data: Path, cap=2000, seed=0):
    cands = scene_candidates(data)
    rng = random.Random(seed)
    by = defaultdict(list)
    for c in cands:
        by[c[0]].append(c)
    chosen = []
    for items in by.values():
        rng.shuffle(items)
        chosen += items[:cap]
    chosen.sort(key=lambda c: (str(c[2][1]), c[2][2] if c[2][0] == "parquet" else 0))
    rows = RowReader()
    for scene, key, loader in chosen:
        # RowReader is not thread safe: read the bytes here, decode in the pool.
        if loader[0] == "file":
            b = loader[1].read_bytes()
        else:
            _, f, r, col = loader
            b = rows.get(f, r, col)

        def fn(b=b, scene=scene, row=None):
            return _open(b)
        row = {"key": key, "scene": scene, "split": split_of(key)}
        if scene in CITY:
            img = _open(b)
            gray = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
            if gray.mean() < NIGHT_LUMA:
                row["scene"] = "nightCity"
            yield row, (lambda img=img: img)
        else:
            yield row, fn


def jobs_aadb(data: Path):
    z = zipfile.ZipFile(data / "aadb" / "AADB.zip")
    names = z.namelist()
    labels: dict[str, dict] = defaultdict(dict)
    for n in names:
        if "imgListFiles_label/" not in n or not n.endswith(".txt"):
            continue
        base = n.rsplit("/", 1)[1][:-4]  # imgListTrainRegression_score
        if "Regression_" not in base:
            continue
        part, attr = base.split("Regression_")
        split = "train" if "Train" in part else "val" if "Validation" in part else "test"
        for line in z.read(n).decode().split("\n"):
            t = line.split()
            if len(t) == 2:
                labels[t[0]][attr] = float(t[1])
                labels[t[0]]["split"] = split
    where = {n.rsplit("/", 1)[1]: n for n in names
             if ("originalSize/" in n) and n.lower().endswith((".jpg", ".jpeg", ".png"))}
    print(f"aadb: {len(labels)} labelled, {len(where)} images", flush=True)
    for img, lab in sorted(labels.items()):
        if img not in where:
            continue
        row = {"key": f"aadb/{img}", "split": lab["split"], **{a: lab.get(a) for a in AADB_ATTRS}}
        b = z.read(where[img])
        yield row, (lambda b=b: _open(b))


def jobs_gaic(data: Path, per_image=GAIC_PER_IMAGE, seed=0):
    z = zipfile.ZipFile(data / "gaic" / "GAIC.zip")
    rng = random.Random(seed)
    images = {n.rsplit("/", 1)[1][:-4]: (n.split("/")[2], n) for n in z.namelist()
              if "/images/" in n and n.endswith(".jpg")}
    for stem, (split, path) in sorted(images.items()):
        try:
            ann = z.read(f"GAIC/annotations/{stem}.txt").decode().split("\n")
        except KeyError:
            continue
        crops = []
        for line in ann:
            t = line.split()
            if len(t) == 5 and float(t[4]) > 0:  # -2 marks an invalid crop
                y1, x1, y2, x2 = map(int, t[:4])
                crops.append((x1, y1, x2, y2, float(t[4])))
        if len(crops) < 4:
            continue
        crops.sort(key=lambda c: c[4])
        keep = {0, len(crops) - 1}
        rest = list(set(range(len(crops))) - keep)
        rng.shuffle(rest)
        keep |= set(rest[:max(0, per_image - 2)])
        if split == "train" and split_of(f"gaic/{stem}", 0.12, 0.0) == "val":
            split = "val"
        holder = {"b": z.read(path)}  # one decode per source image, shared by its crops

        for i in sorted(keep):
            x1, y1, x2, y2, s = crops[i]

            def fn(holder=holder, box=(x1, y1, x2, y2)):
                if "img" not in holder:
                    from PIL import Image
                    holder["img"] = Image.open(io.BytesIO(holder["b"])).convert("RGB")
                return holder["img"].crop(box)  # annotations are in the stored image's pixels
            yield {"key": f"gaic/{stem}/{i}", "group": stem, "split": split, "crop_score": s}, fn


def jobs_koniq(data: Path):
    meta = {r["img_name"]: r for r in csv.DictReader(open(data / "iqa_meta" / "meta_info_KonIQ10kDataset.csv"))}
    z = zipfile.ZipFile(next((data / "koniq").glob("*.zip")))
    for n in sorted(z.namelist()):
        name = n.rsplit("/", 1)[-1]
        if name not in meta:
            continue
        r = meta[name]
        b = z.read(n)
        yield ({"key": f"koniq/{name}", "split": r["official_split"], "koniq_mos": float(r["mos"])},
               (lambda b=b: _open(b)))


def jobs_spaq(data: Path):
    rows = list(csv.DictReader(open(data / "iqa_meta" / "meta_info_SPAQDataset.csv")))
    img_dir = data / "spaq" / "img"
    for r in rows:
        stem = Path(r["Image name"]).stem
        p = img_dir / f"{stem}.jpg"
        if not p.exists():
            continue
        row = {"key": f"spaq/{stem}", "split": r.get("ratio802_seed123_split_01") or split_of(stem),
               "night": float(r["Night scene"])}
        for a in SPAQ_ATTRS:
            row[f"spaq_{a}"] = float(r[a])
        yield row, (lambda p=p: _open(p.read_bytes()))


def jobs_tad(data: Path):
    root = data / "tad66k"
    info: dict[str, dict] = defaultdict(lambda: {"themes": set(), "portrait": []})
    for split in ("train", "test"):
        for theme in TAD_PORTRAIT + list(TAD_LIGHT):
            f = root / "labels" / "unmerge" / split / f"{theme}.csv"
            for r in csv.DictReader(open(f)):
                d = info[r["image"]]
                d["themes"].add(theme)
                d["split"] = "test" if split == "test" else split_of(f"tad/{r['image']}", 0.12, 0.0)
                if theme in TAD_PORTRAIT:
                    d["portrait"].append(float(r["score"]))
    for name, d in sorted(info.items()):
        p = root / "images" / name
        if not p.exists():
            continue
        light = sorted({TAD_LIGHT[t] for t in d["themes"] if t in TAD_LIGHT})
        row = {"key": f"tad/{name}", "split": d["split"],
               "portrait_score": float(np.mean(d["portrait"])) if d["portrait"] else None,
               "light_class": light[0] if len(light) == 1 else ("" if not light else "mixed"),
               "themes": ",".join(sorted(d["themes"]))}
        yield row, (lambda p=p: _open(p.read_bytes()))


def eye_crop(img, left, right):
    """Square around both eyes, sized like a padded Vision face box."""
    lx, ly = left[0] + left[2] / 2, left[1] + left[3] / 2
    rx, ry = right[0] + right[2] / 2, right[1] + right[3] / 2
    iod = max(8.0, float(np.hypot(lx - rx, ly - ry)))
    cx, cy = (lx + rx) / 2, (ly + ry) / 2 + 0.7 * iod
    side = 3.8 * iod
    return img.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))


def jobs_eyes(data: Path):
    import pyarrow.parquet as pq
    for f in sorted((data / "eyes" / "data").glob("*.parquet")):
        t = pq.read_table(f).to_pylist()
        for r in t:
            b = r["Image_data"]["file"]
            key = f"eyes/{r['Image_id']}-{f.stem}"
            row = {"key": key, "split": split_of(key), "eyes_open": 1.0 if r["Label"] == "open_eyes" else 0.0}
            yield row, (lambda b=b, l=r["Left_eye_react"], rr=r["Right_eye_react"]: eye_crop(_open(b), l, rr))


SOURCES = {"scene": jobs_scene, "aadb": jobs_aadb, "gaic": jobs_gaic, "koniq": jobs_koniq,
           "spaq": jobs_spaq, "tad": jobs_tad, "eyes": jobs_eyes}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ex = Extractor()
    jobs = SOURCES[args.source](args.data)
    if args.limit:
        import itertools
        jobs = itertools.islice(jobs, args.limit)
    ex.run(jobs)
    info = ex.save(args.out)
    if args.source == "scene":
        d = np.load(args.out)
        d = dict(d)
        d["targets"] = np.array([soft_target({s: 1.0}) for s in d["scene"]], np.float32)
        np.savez_compressed(args.out, **d)
    info["source"] = args.source
    print(json.dumps(info, indent=1))
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
