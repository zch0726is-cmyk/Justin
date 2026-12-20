#!/usr/bin/env python3
"""Views of photos with human crop labels -> CLIP features for the framing heads.

    python -m hf.framing_feats --data /data --out /data/feats --source cpc

The framing heads answer two questions about the frame the camera shows now:

  view score   how good is this framing? (ranked against other framings of the
               same scene by people: CPC 24 views x 6 raters, GAIC ~86 crops
               with mean opinion scores)
  zoom         how much tighter (+) or wider (-) should the frame be?
               log of the linear scale between this view and the framing
               people chose (CPC best views, GAIC best crops, FCDB expert
               crops, CUHK three photographers' crops)

Views are boxes in the source photo. Besides the labelled boxes, each photo
gets the whole image and synthetic camera-shaped views (4:3, 3:2, 16:9, 1:1
in the photo's orientation) around the chosen framing, from twice as tight to
2.5x as wide, so the zoom head sees both "too wide" and "cut off" frames. A
view must keep >= MIN_SIDE pixels on its long side, so tight views are not
blurrier than wide ones (the head must not learn zoom from blur).

Each view is letterboxed to 224 (as Vision's .scaleFit does) and run through
the frozen LumaVision backbone. Saved per view: the class token (the pooled
feature every LumaVision head uses) and the 7 x 7 patch tokens averaged into
3 x 3 overlapping cells (rows/cols 0-2, 2-4, 4-6), so a head can see where
things sit in the frame: feats is n x 10 x 768 float16, token 0 = class.

Licences: CPC, GAIC, FCDB and the MSR/CUHK cropping set are research-only;
the features and the heads trained on them inherit that.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.build_features import AESTHETIC_BACKBONE, backbone, letterbox_tensor  # noqa: E402
from luma_train.data import split_of  # noqa: E402

BACKBONE = AESTHETIC_BACKBONE
MIN_SIDE = 200
CELLS = [(0, 3), (2, 5), (4, 7)]
ASPECTS_LAND = [4 / 3, 3 / 2, 16 / 9, 1.0]


# ------------------------------------------------------------------ geometry

def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def fit_view(cx, cy, w, h, W, H):
    """Box of size w x h centred near (cx, cy), shrunk (aspect kept) and
    shifted to lie inside the W x H image."""
    s = min(1.0, W / w, H / h)
    w, h = w * s, h * s
    x1 = min(max(cx - w / 2, 0.0), W - w)
    y1 = min(max(cy - h / 2, 0.0), H - h)
    return (x1, y1, x1 + w, y1 + h)


def targets(view, best):
    """zoom: + = frame should be tighter; dx/dy: where the chosen framing's
    centre is, in view widths/heights from the view's centre; cover: share of
    the chosen framing inside the view (mean over the best set)."""
    la = 0.5 * math.log(area(view))
    zoom = float(np.mean([la - 0.5 * math.log(area(b)) for b in best]))
    vw, vh = view[2] - view[0], view[3] - view[1]
    vcx, vcy = (view[0] + view[2]) / 2, (view[1] + view[3]) / 2
    dx = float(np.mean([((b[0] + b[2]) / 2 - vcx) / vw for b in best]))
    dy = float(np.mean([((b[1] + b[3]) / 2 - vcy) / vh for b in best]))
    cover = float(np.mean([inter(view, b) / area(b) for b in best]))
    return zoom, dx, dy, cover


def synthetic_views(best, W, H, n, rng):
    """n camera-shaped views around the best set: linear scale 0.5 .. 2.5 of
    the chosen framing (log-uniform), centre jittered, kept inside the photo."""
    out = []
    land = W >= H
    for _ in range(n * 3):
        if len(out) == n:
            break
        b = best[rng.randrange(len(best))]
        bw, bh = b[2] - b[0], b[3] - b[1]
        a = rng.choice(ASPECTS_LAND)
        a = a if land else 1 / a
        r = math.exp(rng.uniform(math.log(0.5), math.log(2.5)))
        side = math.sqrt(bw * bh) * r  # sqrt(area) of the view before fitting
        w, h = side * math.sqrt(a), side / math.sqrt(a)
        cx = (b[0] + b[2]) / 2 + rng.gauss(0, 0.12) * bw
        cy = (b[1] + b[3]) / 2 + rng.gauss(0, 0.12) * bh
        v = fit_view(cx, cy, w, h, W, H)
        if max(v[2] - v[0], v[3] - v[1]) >= MIN_SIDE:
            out.append(v)
    return out


# ------------------------------------------------------------------ sources
# Each source yields (group, split, open_fn, labelled, best, n_synth):
#   labelled: list of (box, score or None)  boxes in the decoded image's pixels
#   best:     list of boxes (the framing people chose)

def src_cpc(data: Path, seed=0, per_image=8):
    # one pass over the gzip tarball (random access into it would be slow)
    blobs, anns, imgs = {}, {}, {}
    with tarfile.open(data / "cpc" / "CPCDataset.tar.gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if "/CollectedAnnotationsRaw/" in m.name and m.name.endswith(".txt"):
                anns[Path(m.name).name[:-4]] = m.name
            elif "/images/" in m.name and m.name.endswith(".jpg"):
                imgs[Path(m.name).name] = m.name
            else:
                continue
            blobs[m.name] = tf.extractfile(m).read()
    rng = random.Random(seed)
    for name in sorted(anns):
        if name not in imgs:
            continue
        raw = blobs[anns[name]].decode()
        d = json.loads(json.loads(raw)) if raw.lstrip().startswith('"') else json.loads(raw)
        scores = np.asarray(d["scores"], dtype=np.float64).mean(0)
        boxes = [tuple(map(float, b)) for b in d["bboxes"]]
        if len(boxes) != len(scores) or len(boxes) < 4:
            continue
        order = np.argsort(-scores)
        best = [boxes[i] for i in order[:3] if scores[i] >= 0.9 * scores[order[0]]]
        keep = {int(order[0]), int(order[-1])}
        rest = [i for i in range(len(boxes)) if i not in keep]
        rng.shuffle(rest)
        keep |= set(rest[:per_image - 2])
        z = (scores - scores.mean()) / (scores.std() + 1e-6)
        labelled = [(boxes[i], float(z[i])) for i in sorted(keep)]
        b = blobs[imgs[name]]
        yield f"cpc/{name}", split_of(f"cpc/{name}", 0.1, 0.1), (lambda b=b: b), labelled, best, 3


def src_gaic(data: Path, seed=0, per_image=12):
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
            if len(t) == 5 and float(t[4]) > 0:
                y1, x1, y2, x2 = map(float, t[:4])
                crops.append(((x1, y1, x2, y2), float(t[4])))
        if len(crops) < 4:
            continue
        crops.sort(key=lambda c: -c[1])
        best = [c[0] for c in crops[:3]]
        s = np.array([c[1] for c in crops])
        keep = {0, len(crops) - 1}
        rest = list(range(1, len(crops) - 1))
        rng.shuffle(rest)
        keep |= set(rest[:per_image - 2])
        labelled = [(crops[i][0], float((s[i] - s.mean()) / (s.std() + 1e-6))) for i in sorted(keep)]
        if split == "train" and split_of(f"gaic/{stem}", 0.12, 0.0) == "val":
            split = "val"
        yield f"gaic/{stem}", split, (lambda path=path: z.read(path)), labelled, best, 6


def src_fcdb(data: Path):
    import pyarrow.parquet as pq
    for split in ("train", "test"):
        t = pq.read_table(data / "fcdb" / "data" / f"{split}-00000-of-00001.parquet").to_pylist()
        for row in t:
            pid = str(row.get("photo_id") or row["image"].get("path"))
            sp = split
            if split == "train" and split_of(f"fcdb/{pid}", 0.12, 0.0) == "val":
                sp = "val"
            b = row["image"]["bytes"]
            crop = row["crop_normalized"]
            # normalised [x1, y1, x2, y2]; scaled to pixels once the image is open
            yield f"fcdb/{pid}", sp, (lambda b=b: b), [], [("norm", tuple(map(float, crop)))], 7


def src_cuhk(data: Path):
    z = zipfile.ZipFile(data / "cuhk" / "cuhk_cropping.zip")
    inner = zipfile.ZipFile(io.BytesIO(z.read("All_Images.zip")))
    names = {Path(n).name: n for n in inner.namelist() if n.lower().endswith(".jpg")}
    params = [l.strip() for l in z.read("Cropping parameters.txt").decode("latin-1").splitlines() if l.strip()]
    i = 0
    while i + 3 < len(params):
        fname = params[i].replace("\\", "/").split("/")[-1]
        rows = []
        for l in params[i + 1:i + 4]:
            t = l.split()
            if len(t) >= 4:
                y1, y2, x1, x2 = map(float, t[:4])  # MATLAB I(y1:y2, x1:x2), 1-based
                rows.append((x1 - 1, y1 - 1, x2, y2))
        i += 4
        if fname not in names or not rows:
            continue
        n = names[fname]
        yield (f"cuhk/{fname}", split_of(f"cuhk/{fname}", 0.1, 0.15), (lambda n=n: inner.read(n)),
               [], rows, 7)


SOURCES = {"cpc": src_cpc, "gaic": src_gaic, "fcdb": src_fcdb, "cuhk": src_cuhk}


# ------------------------------------------------------------------ extraction

def open_rgb(b: bytes):
    """No EXIF rotation: the crop labels are in the stored pixels' frame."""
    from PIL import Image
    return Image.open(io.BytesIO(b)).convert("RGB")


def prepare(item, mean, std, seed):
    """One photo -> list of (row, tensor) for all its views."""
    group, split, fn, labelled, best, n_synth = item
    try:
        img = open_rgb(fn())
    except Exception as e:
        print(f"skip {group}: {e}", flush=True)
        return []
    W, H = img.size
    best = [(b[1][0] * W, b[1][1] * H, b[1][2] * W, b[1][3] * H) if b[0] == "norm" else b for b in best]
    best = [(max(0.0, b[0]), max(0.0, b[1]), min(float(W), b[2]), min(float(H), b[3])) for b in best]
    best = [b for b in best if area(b) > 0.02 * W * H]
    if not best:
        return []
    rng = random.Random(f"{seed}/{group}")
    views = [("full", (0.0, 0.0, float(W), float(H)), None)]
    views += [("label", tuple(b), s) for b, s in labelled]
    views += [("synth", v, None) for v in synthetic_views(best, W, H, n_synth, rng)]
    out = []
    for k, (kind, v, s) in enumerate(views):
        v = (max(0.0, v[0]), max(0.0, v[1]), min(float(W), v[2]), min(float(H), v[3]))
        if area(v) <= 0 or (kind != "full" and max(v[2] - v[0], v[3] - v[1]) < MIN_SIDE * 0.8):
            continue
        zoom, dx, dy, cover = targets(v, best)
        crop = img.crop(tuple(int(round(c)) for c in v))
        row = {"key": f"{group}/{k}", "group": group, "split": split, "kind": kind,
               "score": np.nan if s is None else s, "zoom": zoom, "dx": dx, "dy": dy, "cover": cover,
               "vx1": v[0] / W, "vy1": v[1] / H, "vx2": v[2] / W, "vy2": v[3] / H}
        out.append((row, letterbox_tensor(crop, mean, std)))
    return out


def tokens(model, x):
    """class token + 3 x 3 overlapping means of the 7 x 7 patch tokens."""
    t = model.forward_features(x)  # B x 50 x 768, final norm applied
    cls = t[:, :1]
    g = t[:, 1:].reshape(t.shape[0], 7, 7, t.shape[-1])
    cells = [g[:, r0:r1, c0:c1].mean((1, 2)) for r0, r1 in CELLS for c0, c1 in CELLS]
    return np.concatenate([cls.float().numpy()] + [c[:, None].float().numpy() for c in cells], 1)


def run(source: str, data: Path, out: Path, limit: int = 0, batch: int = 128, seed: int = 0) -> dict:
    import torch
    torch.set_num_threads(4)
    model, mean, std = backbone(BACKBONE)
    with torch.inference_mode():  # the pooled feature LumaVision uses must be token 0
        x = torch.randn(2, 3, 224, 224)
        assert torch.allclose(model(x), model.forward_features(x)[:, 0], atol=1e-4)
    pool = ThreadPoolExecutor(3)
    feats, rows, pend = [], [], []
    t0 = time.time()

    def flush(force=False):
        nonlocal pend
        while len(pend) >= batch or (force and pend):
            chunk, pend = pend[:batch], pend[batch:]
            with torch.inference_mode():
                f = tokens(model, torch.stack([t for _, t in chunk]))
            feats.append(f.astype(np.float16))
            rows.extend(r for r, _ in chunk)
            print(f"  {source}: {len(rows)} views, {len(rows) / (time.time() - t0):.1f}/s", flush=True)

    items = SOURCES[source](data)
    window = []
    for n, item in enumerate(items):
        if limit and n >= limit:
            break
        window.append(item)
        if len(window) == 12:
            for res in pool.map(lambda it: prepare(it, mean, std, seed), window):
                pend.extend(res)
            window = []
            flush()
    for res in pool.map(lambda it: prepare(it, mean, std, seed), window):
        pend.extend(res)
    flush(force=True)

    keys = sorted({k for r in rows for k in r})
    arrays = {}
    for k in keys:
        vals = [r[k] for r in rows]
        arrays[k] = (np.array(vals) if isinstance(vals[0], str) else np.array(vals, dtype=np.float32))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"frame_{source}.npz", feats=np.concatenate(feats), backbone=BACKBONE, **arrays)
    split = arrays["split"]
    summary = {"source": source, "views": len(rows), "photos": len(set(arrays["group"])),
               "splits": {s: int((split == s).sum()) for s in ("train", "val", "test")},
               "seconds": round(time.time() - t0)}
    (out / f"frame_{source}.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--limit", type=int, default=0, help="photos (smoke test)")
    args = ap.parse_args(argv)
    print(json.dumps(run(args.source, args.data, args.out, args.limit), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
