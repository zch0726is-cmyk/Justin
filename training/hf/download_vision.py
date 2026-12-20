"""Download the data for the LumaVision heads and the depth model.

    python -m hf.download_vision --out /data/luma            # everything
    python -m hf.download_vision --out /data/luma --only aadb gaic

Layout written under --out (what hf.vision_feats expects):

    aadb/        Iceclear/AADB (AADB.zip: images + 12 attribute scores)
    gaic/        chitradrishti/GAIC (GAIC.zip: images + scored crops)
    tad66k/      Shuai1995/TAD66K labels + only the images of the themes used
                 (portrait, people, family and the lighting themes), read out
                 of the 9 GB remote zip with HTTP range requests
    koniq/       xyliu6/koniq10k-1024x768
    spaq/img/    SPAQ (chaofengc/IQA-PyTorch-Datasets spaq.tgz, ~35 GB) streamed
                 and resized to 768 px on the fly, so the archive never lands on disk
    iqa_meta/    chaofengc/IQA-PyTorch-Datasets-metainfo: KonIQ / SPAQ scores
                 and splits (the image archives carry no labels)
    eyes/        MichalMlodawski/closed-open-eyes: files 1-60 are closed eyes,
                 1201-1260 open eyes (the files are sorted by label)
    depth_small/ depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0)
    cpc/         chitradrishti/CPCDataset (Comparative Photo Composition, 10.8k photos)
    cuhk/        chitradrishti/cuhk-cropping (CUHK/MSR image cropping, 950 photos; MSR research licence)
    fcdb/        davanstrien/CropAdvisor-FCDB (Flickr Cropping Database, 1.5k photos)

Licences: AADB, GAIC, TAD66K, SPAQ, CPC, CUHK/MSR cropping and FCDB are research datasets; KonIQ-10k is
CC BY 4.0; closed-open-eyes is ODC-BY (synthetic faces); Depth Anything V2
Small is Apache-2.0. Check each before any commercial use.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

TAD_THEMES = ["portrait", "people", "family", "night", "sunset", "sun", "clouds", "moon", "light", "park",
              "green", "house"]
EYES_FILES = [f"data/dataset_{i:03d}.parquet" for i in range(1, 61)] + \
             [f"data/dataset_{i}.parquet" for i in range(1201, 1261)]
SNAPSHOTS = {
    "aadb": ("Iceclear/AADB", "dataset", None),
    "gaic": ("chitradrishti/GAIC", "dataset", None),
    "koniq": ("xyliu6/koniq10k-1024x768", "dataset", None),
    "iqa_meta": ("chaofengc/IQA-PyTorch-Datasets-metainfo", "dataset",
                 ["meta_info_KonIQ10kDataset.csv", "meta_info_SPAQDataset.csv"]),
    "eyes": ("MichalMlodawski/closed-open-eyes", "dataset", ["README.md"] + EYES_FILES),
    "depth_small": ("depth-anything/Depth-Anything-V2-Small-hf", "model", ["*.json", "*.safetensors", "*.md"]),
    # framing (hf/framing_feats.py): CPC 24 views x 6 raters, CUHK 3 photographers' crops, FCDB expert crops
    "cpc": ("chitradrishti/CPCDataset", "dataset", ["CPCDataset.tar.gz"]),
    "cuhk": ("chitradrishti/cuhk-cropping", "dataset", ["cuhk_cropping.zip"]),
    "fcdb": ("davanstrien/CropAdvisor-FCDB", "dataset", ["README.md", "data/*.parquet"]),
}
TAD_REPO = "Shuai1995/TAD66K_for_Image_Aesthetics_Assessment"


def snapshot(name: str, out: Path) -> None:
    from huggingface_hub import snapshot_download
    repo, kind, patterns = SNAPSHOTS[name]
    snapshot_download(repo_id=repo, repo_type=kind, allow_patterns=patterns, local_dir=str(out / name),
                      max_workers=4)


def fetch_tad(out: Path) -> None:
    from huggingface_hub import HfFileSystem, snapshot_download
    root = out / "tad66k"
    snapshot_download(repo_id=TAD_REPO, repo_type="dataset", allow_patterns=["labels.zip", "README.md"],
                      local_dir=str(root))
    if not (root / "labels").exists():
        zipfile.ZipFile(root / "labels.zip").extractall(root)
    want = set()
    for split in ("train", "test"):
        for t in TAD_THEMES:
            with open(root / "labels" / "unmerge" / split / f"{t}.csv") as fh:
                want.update(r["image"] for r in csv.DictReader(fh))
    (root / "images").mkdir(exist_ok=True)
    fs = HfFileSystem()
    with fs.open(f"datasets/{TAD_REPO}/TAD66K.zip", "rb", block_size=1 << 20) as fh:
        z = zipfile.ZipFile(fh)
        names = {os.path.basename(n): n for n in z.namelist() if not n.endswith("/")}
        todo = sorted(want & set(names))
        print(f"tad66k: {len(todo)} images ({len(want - set(names))} listed but not in the zip)", flush=True)
        for i, b in enumerate(todo):
            dst = root / "images" / b
            if dst.exists():
                continue
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(z.read(names[b]))
            os.replace(tmp, dst)
            if i % 1000 == 0:
                print(f"tad66k {i}/{len(todo)}", flush=True)


def fetch_spaq(out: Path, side: int = 768) -> None:
    from huggingface_hub import HfFileSystem
    from PIL import Image
    dest = out / "spaq" / "img"
    dest.mkdir(parents=True, exist_ok=True)
    fs, n, t0 = HfFileSystem(), 0, time.time()
    with fs.open("datasets/chaofengc/IQA-PyTorch-Datasets/spaq.tgz", "rb", block_size=16 << 20) as fh, \
            tarfile.open(fileobj=fh, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = os.path.basename(m.name)
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            dst = dest / (os.path.splitext(name)[0] + ".jpg")
            if dst.exists():
                continue
            try:
                im = Image.open(io.BytesIO(tf.extractfile(m).read()))
                im.draft("RGB", (side + side // 3, side + side // 3))
                im = im.convert("RGB")
                im.thumbnail((side, side), Image.BICUBIC)
                tmp = dst.with_suffix(".tmp")
                im.save(tmp, "JPEG", quality=93)
                os.replace(tmp, dst)
            except Exception as e:  # noqa: BLE001 - one broken file must not stop a 35 GB stream
                print("skip", name, e, flush=True)
            n += 1
            if n % 1000 == 0:
                print(f"spaq {n} ({time.time() - t0:.0f}s)", flush=True)


SOURCES = list(SNAPSHOTS) + ["tad66k", "spaq"]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=SOURCES)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or SOURCES:
        print("==>", name, flush=True)
        if name == "tad66k":
            fetch_tad(args.out)
        elif name == "spaq":
            fetch_spaq(args.out)
        else:
            snapshot(name, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
