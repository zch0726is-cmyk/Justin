#!/usr/bin/env python3
"""Download the Hugging Face datasets used by the CPU training path.

    python -m hf.download_hf --out /data/luma-hf [--only places ava ...]

Only a sample of the large datasets is fetched (see SOURCES). Files are
cached by huggingface_hub, so re-running resumes. Licences differ per source
(see training/README.md): Places365, AVA, Food-101, Oxford-IIIT Pets, COCO
and RVL-CDIP are research datasets; check the terms before any commercial use.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# name -> (repo id, files or glob patterns, purpose)
SOURCES: dict[str, tuple[str, list[str], str]] = {
    # 39 shards x ~46k images (256 px), sorted by class, 100-row row groups.
    # Only the row groups of the classes in taxonomy.PLACES365_MAP are read
    # (see fetch_places), PLACES_PER_CLASS images each.
    "places": ("ljnlonoljpiljm/places365-256px", [], "scene classes (mapped with luma_train.taxonomy)"),
    # AVA 10 % subset, >= 50 votes, with the 10-bin vote counts.
    "ava": ("trojblue/AVA-aesthetics-10pct-min50-10bins", ["data/*.parquet"],
            "aesthetic score distributions + derived preference pairs"),
    "food": ("ethz/food101", ["data/train-00000-of-00008.parquet"], "food class"),
    "pets": ("cvdl/oxford-pets", ["data/train-00000-of-00002.parquet"], "pet class"),
    # COCO with person boxes: portrait (one large person) / group (>= 3 people).
    "coco": ("detection-datasets/coco",
             ["data/train-00000-of-00040-67e35002d152155c.parquet",
              "data/train-00001-of-00040-2c2b33b9504aa843.parquet"],
             "portrait / group classes"),
    "docs": ("hadasBublil/rvl_cdip-small-200",
             ["train/letter/*", "train/form/*", "train/invoice/*", "train/memo/*",
              "train/news_article/*", "train/scientific_publication/*"],
             "document class"),
}


PLACES_PER_CLASS = 600


def fetch_places(out: Path, per_class: int = PLACES_PER_CLASS) -> Path:
    """Reads only the needed row groups of every Places365 shard over HTTP
    range requests and writes them to out/places/subset-XX.parquet."""
    import json

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from luma_train.taxonomy import map_places365

    repo = SOURCES["places"][0]
    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{repo}/data/train-*.parquet"))
    target = out / "places"
    target.mkdir(parents=True, exist_ok=True)
    names = None
    taken: dict[int, int] = {}
    for n, shard in enumerate(shards):
        dest = target / f"subset-{n:02d}.parquet"
        if dest.exists():
            continue
        with fs.open(shard, "rb", block_size=4 << 20) as fh:
            pf = pq.ParquetFile(fh)
            if names is None:
                meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
                names = meta["info"]["features"]["label"]["names"]
            rg0 = pf.metadata.row_group(0)
            label_col = next(j for j in range(rg0.num_columns) if rg0.column(j).path_in_schema == "label")
            groups = []
            for g in range(pf.metadata.num_row_groups):
                stats = pf.metadata.row_group(g).column(label_col).statistics
                if stats is None or stats.min != stats.max:
                    continue
                label = stats.min
                if map_places365(names[label].replace(" ", "_")) is None:
                    continue
                if taken.get(label, 0) >= per_class:
                    continue
                taken[label] = taken.get(label, 0) + pf.metadata.row_group(g).num_rows
                groups.append(g)
            if groups:
                pq.write_table(pf.read_row_groups(groups, columns=["image", "label"]), dest)
            else:
                dest.touch()
        print(f"  places shard {n + 1}/{len(shards)}: {len(groups)} row groups", flush=True)
    (target / "labels.json").write_text(json.dumps(names))
    return target


def download(name: str, out: Path) -> Path:
    from huggingface_hub import snapshot_download

    if name == "places":
        return fetch_places(out)
    repo, patterns, _ = SOURCES[name]
    target = out / name
    snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=patterns,
                      local_dir=target, max_workers=4)
    return target


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=sorted(SOURCES))
    args = ap.parse_args(argv)
    for name in args.only or SOURCES:
        repo, _, purpose = SOURCES[name]
        print(f"[{name}] {repo}: {purpose}", flush=True)
        path = download(name, args.out)
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"[{name}] done: {size / 1e9:.2f} GB in {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
