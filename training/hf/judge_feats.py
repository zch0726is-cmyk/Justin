#!/usr/bin/env python3
"""Multi-level CLIP tokens for the LumaJudge heads (aesthetic, composition,
lighting, portrait, scene trained together).

    python -m hf.judge_feats SOURCE --data /data/luma --out /data/luma/judge

Same frozen backbone and letterbox as hf/vision_feats.py, but instead of the
final class token alone each image keeps 20 tokens (n x 20 x 768, float16):

  0      final class token (after the last LayerNorm: what the old heads used)
  1-9    the 7 x 7 patch tokens after the last LayerNorm, averaged into 3 x 3
         overlapping cells (rows/cols 0-2, 2-4, 4-6), as hf/framing_feats.py
  10-19  for blocks 4, 6, 8, 10, 12: the class token and the mean patch token
         of the residual stream (no LayerNorm; the head normalises)

Earlier blocks carry low-level evidence (sharpness, noise, colour, texture)
that the last class token has mostly abstracted away, and aesthetics depends
on it; the cells say where things are. All of it comes out of the same single
pass the app already makes, so the phone pays nothing extra for the backbone.

Sources: the vision_feats ones (scene, aadb, koniq, spaq, tad, eyes), plus
  ava10  the 10 % AVA subset already used (its own train/val split)
  ava    the full AVA (trojblue/AVA-Huggingface, 255k photos, 61 shards of
         0.5 GB), streamed one shard at a time and deleted after use; one
         output file per shard
  tadall all 66k TAD66K photos (47 themes) with their aesthetic score
(PARA would add 31k photos with attribute scores, but its archive is
password-protected behind a licence agreement, so it is not used.)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf import vision_feats as vf  # noqa: E402
from luma_train.data import split_of  # noqa: E402

LEVELS = (4, 6, 8, 10, 12)
CELLS = [(0, 3), (2, 5), (4, 7)]
N_TOKENS = 1 + 9 + 2 * len(LEVELS)
AVA_REPO = "trojblue/AVA-Huggingface"
AVA_SHARDS = [f"data/train-{i:05d}-of-00061.parquet" for i in range(61)] + \
             [f"data/test-{i:05d}-of-00007.parquet" for i in range(7)]


def multilevel(model):
    """Wraps the timm CLIP ViT: forward(x) -> B x N_TOKENS x 768 (see the docstring)."""
    import torch
    import torch.nn as nn

    class MultiLevel(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, x):
            m = self.m
            x = m.patch_embed(x)
            x = m._pos_embed(x)
            x = m.norm_pre(x)
            levels = []
            for i, blk in enumerate(m.blocks):
                x = blk(x)
                if i + 1 in LEVELS:
                    levels += [x[:, 0], x[:, 1:].mean(1)]
            t = m.norm(x)
            g = t[:, 1:].reshape(t.shape[0], 7, 7, t.shape[-1])
            cells = [g[:, r0:r1, c0:c1].mean((1, 2)) for r0, r1 in CELLS for c0, c1 in CELLS]
            return torch.stack([t[:, 0]] + cells + levels, 1)

    return MultiLevel().eval()


class Extractor(vf.Extractor):
    def __init__(self):
        super().__init__()
        import torch
        self.model = multilevel(self.model)
        with torch.inference_mode():  # token 0 must be the feature the old heads were trained on
            x = torch.randn(2, 3, 224, 224)
            assert torch.allclose(self.model(x)[:, 0], self.model.m(x), atol=1e-4)

    def save(self, out: Path, **extra) -> dict:
        keys = sorted({k for r in self.rows for k in r})
        arrays = {}
        for k in keys:
            vals = [r.get(k) for r in self.rows]
            if all(isinstance(v, str) or v is None for v in vals):
                arrays[k] = np.array(["" if v is None else v for v in vals])
            elif any(isinstance(v, (list, tuple, np.ndarray)) for v in vals):
                arrays[k] = np.stack([np.asarray(v, np.float32) for v in vals])
            else:
                arrays[k] = np.array([np.nan if v is None else v for v in vals], dtype=np.float32)
        out.parent.mkdir(parents=True, exist_ok=True)
        # tokens in their own .npy, so training can memory-map them (full AVA is ~8 GB)
        np.save(out.with_suffix(".feats.npy"),
                np.concatenate(self.feats) if self.feats else np.zeros((0, N_TOKENS, 768), np.float16))
        np.savez(out, backbone=vf.BACKBONE, **arrays, **extra)
        return {"images": len(self.rows), "seconds": round(time.time() - self.t0)}


# ------------------------------------------------------------------ AVA

def _ava_rows(table, split_fn):
    ids = table.column("image_id").to_pylist()
    counts = table.column("rating_counts").to_pylist()
    images = table.column("image")
    for i in range(table.num_rows):
        c = np.asarray(counts[i], np.float32)
        if c.sum() <= 0 or len(c) != 10:
            continue
        b = images[i].as_py()["bytes"]
        key = str(ids[i])
        yield {"key": key, "split": split_fn(key), "dist": (c / c.sum()).tolist(), "votes": float(c.sum())}, \
            (lambda b=b: vf._open(b))


def ava10_split(data: Path) -> dict:
    """image_id -> train / val of the 10 % subset the old aesthetic head used."""
    import pyarrow.parquet as pq
    out = {}
    for f in sorted((data / "ava").rglob("*.parquet")):
        s = "train" if f.name.startswith("train") else "val"
        for k in pq.read_table(f, columns=["image_id"]).column("image_id").to_pylist():
            out[str(k)] = s
    return out


def jobs_ava10(data: Path):
    import pyarrow.parquet as pq
    for f in sorted((data / "ava").rglob("*.parquet")):
        s = "train" if f.name.startswith("train") else "val"
        yield from _ava_rows(pq.read_table(f, columns=["image_id", "image", "rating_counts"]), lambda k, s=s: s)


def full_ava_split(old: dict):
    """The old subset keeps its assignment (its val becomes test, so the old head
    is never scored on photos it trained on); the rest: 10 % test, 5 % val by hash."""
    def fn(key):
        if key in old:
            return "train" if old[key] == "train" else "test"
        return split_of(f"ava/{key}", 0.05, 0.10)
    return fn


def run_ava_full(data: Path, out: Path, tmp: Path, shards=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    split_fn = full_ava_split(ava10_split(data))
    done = []
    for name in shards or AVA_SHARDS:
        dst = out / f"judge_ava_{Path(name).stem}.npz"
        if dst.exists():
            continue
        for attempt in range(4):
            try:
                p = Path(hf_hub_download(AVA_REPO, name, repo_type="dataset", local_dir=str(tmp)))
                break
            except Exception as e:  # a missing shard name (the test split count) or a network hiccup
                print(f"download {name}: {e}", flush=True)
                p = None
                if "404" in str(e) or "EntryNotFound" in type(e).__name__:
                    break
                time.sleep(10 * (attempt + 1))
        if p is None:
            continue
        ex = Extractor()
        ex.run(_ava_rows(pq.read_table(p, columns=["image_id", "image", "rating_counts"]), split_fn))
        info = ex.save(dst)
        p.unlink()
        done.append({"shard": name, **info})
        print(json.dumps(done[-1]), flush=True)
    return done


# ------------------------------------------------------------------ TAD66K (all themes)

TAD_REPO = "Shuai1995/TAD66K_for_Image_Aesthetics_Assessment"


def jobs_tadall(data: Path):
    """All 66k TAD66K photos with their aesthetic score (labels/merge); photos not
    already on disk are read from the remote zip in its own order (sequential reads,
    on this thread: the zip handle is not thread safe)."""
    import csv
    import os
    import zipfile
    from collections import defaultdict
    from huggingface_hub import HfFileSystem
    root = data / "tad66k"
    themes = defaultdict(set)
    portrait = defaultdict(list)
    for split in ("train", "test"):
        for f in sorted((root / "labels" / "unmerge" / split).glob("*.csv")):
            for r in csv.DictReader(open(f)):
                themes[r["image"]].add(f.stem)
                if f.stem in vf.TAD_PORTRAIT:
                    portrait[r["image"]].append(float(r["score"]))
    labels = {}
    for split in ("train", "test"):
        for r in csv.DictReader(open(root / "labels" / "merge" / f"{split}.csv")):
            sp = "test" if split == "test" else split_of(f"tad/{r['image']}", 0.12, 0.0)
            labels[r["image"]] = (sp, float(r["score"]))

    def row_for(name):
        sp, score = labels[name]
        th = themes.get(name, set())
        light = sorted({vf.TAD_LIGHT[t] for t in th if t in vf.TAD_LIGHT})
        return {"key": f"tad/{name}", "split": sp, "tad_score": score,
                "portrait_score": float(np.mean(portrait[name])) if portrait.get(name) else None,
                "light_class": light[0] if len(light) == 1 else ("" if not light else "mixed"),
                "themes": ",".join(sorted(th))}

    local = {p.name for p in (root / "images").glob("*")}
    for name in sorted(set(labels) & local):
        p = root / "images" / name
        yield row_for(name), (lambda p=p: vf._open(p.read_bytes()))
    fs = HfFileSystem()
    with fs.open(f"datasets/{TAD_REPO}/TAD66K.zip", "rb", block_size=8 << 20) as fh:
        z = zipfile.ZipFile(fh)
        infos = [i for i in z.infolist() if not i.is_dir() and os.path.basename(i.filename) in labels
                 and os.path.basename(i.filename) not in local]
        infos.sort(key=lambda i: i.header_offset)
        print(f"tadall: {len(local & set(labels))} on disk, {len(infos)} from the remote zip", flush=True)
        for info in infos:
            try:
                b = z.read(info)
            except Exception as e:
                print(f"skip {info.filename}: {e}", flush=True)
                continue
            yield row_for(os.path.basename(info.filename)), (lambda b=b: vf._open(b))


SOURCES = {**{k: v for k, v in vf.SOURCES.items() if k != "gaic"}, "ava10": jobs_ava10, "tadall": jobs_tadall}


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=sorted(SOURCES) + ["ava"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--tmp", type=Path, help="ava: where one shard at a time is downloaded")
    ap.add_argument("--shards", nargs="*", help="ava: only these shard paths")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=8000, help="photos per saved part")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source == "ava":
        print(json.dumps(run_ava_full(args.data, args.out, args.tmp or args.out / "tmp", args.shards), indent=1))
        return 0
    import itertools
    jobs = SOURCES[args.source](args.data)
    if args.limit:
        jobs = itertools.islice(jobs, args.limit)
    # Chunks of --chunk photos, each saved as it completes (judge_<source>_partNNN), so an
    # interrupted run resumes after the last saved chunk. The job order is deterministic.
    total, k = 0, 0
    while True:
        part = args.out / f"judge_{args.source}_part{k:03d}.npz"
        chunk = itertools.islice(jobs, args.chunk)
        if part.exists():
            n = sum(1 for _ in chunk)  # skip the photos of a saved chunk
            if n == 0:
                break
            total += len(np.load(part)["key"])
            k += 1
            continue
        ex = Extractor()
        ex.run(chunk)
        if not ex.rows:
            break
        ex.save(part)
        total += len(ex.rows)
        print(f"saved {part.name}: {len(ex.rows)} photos", flush=True)
        k += 1
    info = {"images": total, "parts": k, "source": args.source}
    (args.out / f"judge_{args.source}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
