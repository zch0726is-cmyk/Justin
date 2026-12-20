#!/usr/bin/env python3
"""Check exported Core ML models against PyTorch on fixed synthetic images.

    # Linux/macOS with torch: write reference outputs from the trained heads
    python -m hf.coreml_check reference --scene-head runs/scene_head/head.pt \
        --aesthetic-head runs/aesthetic_head/head.pt --out models/reference.json
    # macOS with coremltools (CI): run the .mlpackage files and compare
    python training/hf/coreml_check.py verify --models training/models

Core ML prediction only runs on macOS, so conversion problems (op support,
FP16, palettization) surface in the luma-macos workflow, not on Linux.
The images are generated from a formula, so no dataset files are needed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SIZE = 224
N_IMAGES = 8
SCENE_TOP1_MIN_AGREEMENT = 7  # of 8
SCENE_PROB_TOL = 0.08
SCORE_TOL = 0.35


def images():
    """Deterministic, photo-like-enough test inputs (smooth fields + shapes)."""
    from PIL import Image
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    out = []
    for k in range(N_IMAGES):
        r = 0.5 + 0.5 * np.sin(2 * np.pi * (x * (k + 1) * 0.7 + 0.13 * k))
        g = 0.5 + 0.5 * np.cos(2 * np.pi * (y * (k % 3 + 1) * 0.9 + 0.29 * k))
        b = np.clip(1.0 - y * (0.4 + 0.07 * k) + 0.2 * np.sin(6 * x + k), 0, 1)
        img = np.stack([r, g, b], -1)
        cx, cy, rad = 0.3 + 0.05 * k, 0.6 - 0.04 * k, 0.12 + 0.01 * k
        disk = (x - cx) ** 2 + (y - cy) ** 2 < rad ** 2
        img[disk] = [0.9 - 0.1 * (k % 4), 0.3 + 0.08 * k, 0.2]
        out.append(Image.fromarray((img * 255).astype(np.uint8), "RGB"))
    return out


def reference(scene_head: Path, aesthetic_head: Path, out: Path) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hf.export_models import build
    from luma_train.taxonomy import SCENE_CLASSES

    x = torch.stack([torch.from_numpy(np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0)
                     for im in images()])
    ref = {}
    model = build("scene", scene_head)[0]
    with torch.no_grad():
        probs = model(x).numpy()
    ref["scene"] = {"classes": list(SCENE_CLASSES), "probs": probs.round(6).tolist()}
    model = build("aesthetic", aesthetic_head)[0]
    with torch.no_grad():
        score, pref, dist = (t.numpy() for t in model(x))
    ref["aesthetic"] = {"score": score[:, 0].round(5).tolist(), "preference": pref[:, 0].round(5).tolist(),
                        "distribution": dist.round(6).tolist()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, indent=1))
    print(f"wrote {out}")


def verify(models: Path, reference_path: Path | None = None) -> int:
    import coremltools as ct

    ref = json.loads((reference_path or models / "reference.json").read_text())
    ims = images()
    failures = []

    scene = ct.models.MLModel(str(models / "LumaScene.mlpackage"))
    classes = ref["scene"]["classes"]
    agree, worst = 0, 0.0
    for im, want in zip(ims, ref["scene"]["probs"]):
        got = scene.predict({"image": im})["classLabel_probs"]
        got_vec = np.array([got.get(c, 0.0) for c in classes])
        want_vec = np.array(want)
        agree += int(got_vec.argmax() == want_vec.argmax())
        worst = max(worst, float(np.abs(got_vec - want_vec).max()))
        print(f"  scene: coreml {classes[got_vec.argmax()]} {got_vec.max():.3f} | "
              f"torch {classes[want_vec.argmax()]} {want_vec.max():.3f}")
    print(f"LumaScene: top-1 agreement {agree}/{len(ims)}, max prob diff {worst:.3f}")
    if agree < SCENE_TOP1_MIN_AGREEMENT or worst > SCENE_PROB_TOL:
        failures.append("LumaScene differs from PyTorch")

    aes = ct.models.MLModel(str(models / "LumaAesthetic.mlpackage"))
    worst_s, worst_p = 0.0, 0.0
    for im, s, p in zip(ims, ref["aesthetic"]["score"], ref["aesthetic"]["preference"]):
        out = aes.predict({"image": im})
        print(f"  aesthetic: coreml {float(np.ravel(out['score'])[0]):.3f} | torch {s:.3f}")
        worst_s = max(worst_s, abs(float(np.ravel(out["score"])[0]) - s))
        worst_p = max(worst_p, abs(float(np.ravel(out["preference"])[0]) - p))
    print(f"LumaAesthetic: max score diff {worst_s:.3f}, max preference diff {worst_p:.3f}")
    if worst_s > SCORE_TOL:
        failures.append("LumaAesthetic score differs from PyTorch")

    for f in failures:
        print(f"error: {f}")
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--scene-head", type=Path, required=True)
    r.add_argument("--aesthetic-head", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--models", type=Path, required=True)
    v.add_argument("--reference", type=Path, help="default: <models>/reference.json")
    args = ap.parse_args(argv)
    if args.cmd == "reference":
        reference(args.scene_head, args.aesthetic_head, args.out)
        return 0
    return verify(args.models, args.reference)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
