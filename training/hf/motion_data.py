#!/usr/bin/env python3
"""Object trajectories for LumaMotion (box tracks only, no images kept).

    python -m hf.motion_data --out /data/luma/motion [--only lasot dancetrack]

  lasot       l-lt/LaSOT: 1,400 videos of 70 classes (people, animals, vehicles,
              sports, ...), one target box per frame at 30 fps, with full-
              occlusion and out-of-view flags. Official train / test split.
              Only groundtruth.txt, the flags and the first frame (for the
              image size) are read out of each class zip, by range requests.
  dancetrack  noahcao/dancetrack: dancers (fast, erratic, many crossings), 20 fps,
              MOT gt.txt per sequence (train / val zips).
  got10k      jinyoungkim/GoT-10k: 9,335 training videos of 480+ object classes at
              10 fps, plus 180 validation videos whose classes are not in training
              (used as test). One zip split in two parts (70 GB): read as one
              stream, only groundtruth / absence / cover / meta_info per video.

Output: motion_<source>.npz with one entry per track:
  boxes   concatenated (n, 4) cx, cy, w, h in units of the image HEIGHT
          (so x and y are in the same units), NaN where the target is
          hidden or out of view
  start   offsets of each track in `boxes`; fps, aspect (w / h of the image),
  split, name, cls

Licences: LaSOT and DanceTrack are research datasets.
"""
from __future__ import annotations

import argparse
import configparser
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

LASOT = "l-lt/LaSOT"
GOT = "jinyoungkim/GoT-10k"
GOT_PARTS = ["full_data.zip.partaa", "full_data.zip.partab"]
DANCE = "noahcao/dancetrack"


def remote_zip(repo, path):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    return zipfile.ZipFile(fs.open(f"datasets/{repo}/{path}", "rb", block_size=1 << 20))


def image_size(b: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(b)).size


def lasot(out: Path):
    from huggingface_hub import hf_hub_download
    train = set(Path(hf_hub_download(LASOT, "training_set.txt", repo_type="dataset")).read_text().split())
    test = set(Path(hf_hub_download(LASOT, "testing_set.txt", repo_type="dataset")).read_text().split())
    from huggingface_hub import HfApi
    classes = sorted(f[:-4] for f in HfApi().list_repo_files(LASOT, repo_type="dataset") if f.endswith(".zip"))
    tracks = []
    for c in classes:
        z = remote_zip(LASOT, f"{c}.zip")
        names = z.namelist()
        seqs = sorted({n.split("/")[0] for n in names if n.endswith("groundtruth.txt")})
        for s in seqs:
            gt = np.loadtxt(io.StringIO(z.read(f"{s}/groundtruth.txt").decode()), delimiter=",", ndmin=2)
            hidden = np.zeros(len(gt), bool)
            for flag in ("full_occlusion.txt", "out_of_view.txt"):
                try:
                    v = np.array([int(x) for x in z.read(f"{s}/{flag}").decode().replace("\n", ",").split(",") if x.strip()])
                    hidden[:len(v)] |= v[:len(gt)] > 0
                except KeyError:
                    pass
            first = sorted(n for n in names if n.startswith(f"{s}/img/") and n.endswith(".jpg"))[0]
            W, H = image_size(z.read(first))
            x, y, w, h = gt.T
            box = np.stack([(x + w / 2) / H, (y + h / 2) / H, w / H, h / H], 1).astype(np.float32)
            box[hidden | (w <= 1) | (h <= 1)] = np.nan
            split = "test" if s in test else "train"
            tracks.append({"name": f"lasot/{s}", "cls": c, "fps": 30.0, "aspect": W / H, "split": split, "boxes": box})
        print(f"lasot {c}: {len(seqs)} videos ({len(tracks)} so far)", flush=True)
    return tracks


def dancetrack(out: Path):
    tracks = []
    for part, split in (("train1.zip", "train"), ("train2.zip", "train"), ("val.zip", "test")):
        try:
            z = remote_zip(DANCE, part)
        except Exception as e:
            print(f"dancetrack {part}: {e}", flush=True)
            continue
        names = z.namelist()
        for g in sorted(n for n in names if n.endswith("gt/gt.txt")):
            seq = g.split("/")[-3]
            root = g[: -len("gt/gt.txt")]
            ini = configparser.ConfigParser()
            ini.read_string(z.read(root + "seqinfo.ini").decode())
            W, H = int(ini["Sequence"]["imWidth"]), int(ini["Sequence"]["imHeight"])
            fps = float(ini["Sequence"].get("frameRate", 20))
            n = int(ini["Sequence"]["seqLength"])
            a = np.loadtxt(io.StringIO(z.read(g).decode()), delimiter=",", ndmin=2)
            for tid in np.unique(a[:, 1]):
                r = a[a[:, 1] == tid]
                box = np.full((n, 4), np.nan, np.float32)
                f = r[:, 0].astype(int) - 1
                x, y, w, h = r[:, 2], r[:, 3], r[:, 4], r[:, 5]
                box[f] = np.stack([(x + w / 2) / H, (y + h / 2) / H, w / H, h / H], 1)
                if np.isfinite(box[:, 0]).sum() > 60:
                    tracks.append({"name": f"dance/{seq}/{int(tid)}", "cls": "person", "fps": fps, "aspect": W / H,
                                   "split": split, "boxes": box})
            print(f"dancetrack {seq}: {len(tracks)} tracks so far", flush=True)
    return tracks


class _Concat(io.RawIOBase):
    """Several remote files read as one seekable stream (a zip split with `split`)."""

    def __init__(self, repo, parts):
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        paths = [f"datasets/{repo}/{p}" for p in parts]
        self.f = [fs.open(p, "rb", block_size=1 << 18) for p in paths]
        self.sizes = [fs.size(p) for p in paths]
        self.total = sum(self.sizes)
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos

    def readinto(self, b):
        n, out = len(b), 0
        while n > 0 and self.pos < self.total:
            i, base = 0, 0
            while self.pos >= base + self.sizes[i]:
                base += self.sizes[i]
                i += 1
            self.f[i].seek(self.pos - base)
            chunk = self.f[i].read(min(n, base + self.sizes[i] - self.pos))
            if not chunk:
                break
            b[out:out + len(chunk)] = chunk
            out += len(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return out


def got10k(out: Path, workers=8):
    import re
    from concurrent.futures import ThreadPoolExecutor
    import threading
    local = threading.local()

    def zf():
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(io.BufferedReader(_Concat(GOT, GOT_PARTS), buffer_size=1 << 16))
        return local.z

    seqs = sorted(n[:-len("groundtruth.txt")] for n in zf().namelist()
                  if n.endswith("groundtruth.txt") and not n.startswith("test/"))

    def one(root):
        z = zf()
        try:
            gt = np.loadtxt(io.StringIO(z.read(root + "groundtruth.txt").decode()), delimiter=",", ndmin=2)
            meta = z.read(root + "meta_info.ini").decode(errors="replace")
            m = re.search(r"resolution:\s*\((\d+),\s*(\d+)\)", meta)
            W, H = (int(m.group(1)), int(m.group(2))) if m else (1280, 720)
            cls = (re.search(r"object_class:\s*(.*)", meta) or [None, "?"])[1].strip()
            hidden = np.zeros(len(gt), bool)
            for lab, bad in (("absence.label", lambda v: v > 0), ("cover.label", lambda v: v == 0)):
                try:
                    v = np.array([int(x) for x in z.read(root + lab).decode().split()])[:len(gt)]
                    hidden[:len(v)] |= bad(v)
                except (KeyError, ValueError):
                    pass
        except Exception as e:
            print(f"skip {root}: {e}", flush=True)
            return None
        x, y, w, h = gt.T
        box = np.stack([(x + w / 2) / H, (y + h / 2) / H, w / H, h / H], 1).astype(np.float32)
        box[hidden | (w <= 1) | (h <= 1)] = np.nan
        split = "test" if root.startswith("val/") else "train"
        return {"name": "got10k/" + root.strip("/"), "cls": cls, "fps": 10.0, "aspect": W / H, "split": split,
                "boxes": box}

    tracks = []
    with ThreadPoolExecutor(workers) as pool:
        for i, t in enumerate(pool.map(one, seqs)):
            if t is not None:
                tracks.append(t)
            if i % 500 == 0:
                print(f"got10k {i}/{len(seqs)}", flush=True)
    return tracks


def save(tracks, path: Path):
    lens = [len(t["boxes"]) for t in tracks]
    np.savez_compressed(path, boxes=np.concatenate([t["boxes"] for t in tracks]),
                        start=np.cumsum([0] + lens)[:-1], length=np.array(lens),
                        fps=np.array([t["fps"] for t in tracks], np.float32),
                        aspect=np.array([t["aspect"] for t in tracks], np.float32),
                        split=np.array([t["split"] for t in tracks]), name=np.array([t["name"] for t in tracks]),
                        cls=np.array([t["cls"] for t in tracks]))
    return {"tracks": len(tracks), "frames": int(sum(lens)),
            "splits": {s: sum(t["split"] == s for t in tracks) for s in ("train", "test")}}


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=["lasot", "dancetrack", "got10k"])
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("lasot", lasot), ("dancetrack", dancetrack), ("got10k", got10k)):
        if name in args.only and not (args.out / f"motion_{name}.npz").exists():
            info = save(fn(args.out), args.out / f"motion_{name}.npz")
            print(name, json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
