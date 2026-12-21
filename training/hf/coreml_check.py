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


def _tensor(ims):
    import torch
    return torch.stack([torch.from_numpy(np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0) for im in ims])


def reference(scene_head: Path | None, aesthetic_head: Path | None, out: Path,
              vision_heads: Path | None = None, depth: str | None = None, framing: Path | None = None,
              view_as_crop: bool = False, judge: list[Path] | None = None,
              blend: Path | None = None, motion: Path | None = None) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from luma_train.taxonomy import SCENE_CLASSES

    x = _tensor(images())
    ref = json.loads(out.read_text()) if out.exists() else {}
    if vision_heads:
        from hf.export_vision import OUTPUTS, build as build_vision
        model = build_vision(vision_heads, framing, view_as_crop, judge, blend)[0]
        with torch.no_grad():
            outs = [t.numpy() for t in model(x)]
        names = OUTPUTS + (["framing"] if framing else [])
        ref["vision"] = {o: v.round(5).tolist() for o, v in zip(names, outs)}
        ref["vision"]["scene_classes"] = list(SCENE_CLASSES)
    if depth:
        from hf.export_depth import H, W, build as build_depth
        model = build_depth(depth)
        dims = [im.resize((W, H)) for im in images()[:4]]
        with torch.no_grad():
            d = model(_tensor(dims)).numpy()
        # 1/4 resolution keeps the JSON small; compare at the same resolution.
        import transformers
        ref["depth"] = {"disparity_q": d[:, ::4, ::4].round(4).tolist(), "transformers": transformers.__version__}
    if motion:
        from hf.train_motion import N_IN, build_model
        m = build_model()
        m.load_state_dict(torch.load(motion, map_location="cpu", weights_only=False)["state"])
        m.eval()
        rng = np.random.default_rng(0)
        xin = (rng.normal(size=(8, N_IN)) * 0.5).astype(np.float32)
        with torch.no_grad():
            y = m(torch.from_numpy(xin)).numpy()
        ref["motion"] = {"inputs": xin.round(5).tolist(), "outputs": y.round(5).tolist()}
    if not (scene_head and aesthetic_head):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(ref))
        print(f"wrote {out}")
        return
    from hf.export_models import build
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

    if (models / "LumaVision.mlpackage").exists() and "vision" in ref:
        failures += verify_vision(ct, models / "LumaVision.mlpackage", ref["vision"], ims)
    if (models / "LumaDepth.mlpackage").exists() and "depth" in ref:
        failures += verify_depth(ct, models / "LumaDepth.mlpackage", ref["depth"], ims)
    if (models / "LumaMotion.mlpackage").exists() and "motion" in ref:
        mm = ct.models.MLModel(str(models / "LumaMotion.mlpackage"))
        worst = 0.0
        for x, want in zip(ref["motion"]["inputs"], ref["motion"]["outputs"]):
            got = np.ravel(mm.predict({"history": np.array([x], np.float32)})["motion"])
            worst = max(worst, float(np.abs(got - np.array(want)).max()))
        print(f"LumaMotion: max abs diff {worst:.4f}")
        if worst > 0.05:
            failures.append("LumaMotion differs from PyTorch")
    if not (models / "LumaScene.mlpackage").exists() or "scene" not in ref:
        for f in failures:
            print(f"error: {f}")
        return 1 if failures else 0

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


VISION_Z_TOL = 0.45      # z-score outputs (crop, AADB, SPAQ, ...)
VISION_PROB_TOL = 0.10   # probabilities (scene, lighting class, eyes)
DEPTH_MEAN_TOL = 0.03
DEPTH_CORR_MIN = 0.98


def verify_vision(ct, path: Path, ref: dict, ims) -> list[str]:
    m = ct.models.MLModel(str(path))
    classes = ref["scene_classes"]
    worst: dict[str, float] = {}
    agree = 0
    framing = []
    for i, im in enumerate(ims):
        out = m.predict({"image": im})
        if "framing" in out:
            framing.append(np.ravel(out["framing"]).astype(np.float64)[:4])
        for name in ("scene", "aesthetic", "composition", "lighting", "portrait", "framing"):
            if name not in ref:
                continue
            if name not in out:
                worst[name] = float("inf")
                continue
            got, want = np.ravel(out[name]).astype(np.float64), np.array(ref[name][i], np.float64)
            worst[name] = max(worst.get(name, 0.0), float(np.abs(got - want).max()))
            if name == "scene":
                agree += int(got.argmax() == want.argmax())
                print(f"  vision scene: coreml {classes[got.argmax()]} {got.max():.3f} | "
                      f"torch {classes[want.argmax()]} {want.max():.3f}")
            if name == "aesthetic":
                print(f"  vision aesthetic: coreml {got[0]:.3f} | torch {want[0]:.3f}")
    print("LumaVision: scene top-1 agreement %d/%d; max abs diff %s" % (
        agree, len(ims), ", ".join(f"{k} {v:.3f}" for k, v in worst.items())))
    fails = []
    if agree < SCENE_TOP1_MIN_AGREEMENT or worst["scene"] > VISION_PROB_TOL:
        fails.append("LumaVision scene differs from PyTorch")
    if worst["aesthetic"] > SCORE_TOL + 0.25:  # includes the z-score column
        fails.append("LumaVision aesthetic differs from PyTorch")
    for name in ("composition", "lighting", "portrait"):
        if worst[name] > VISION_Z_TOL:
            fails.append(f"LumaVision {name} differs from PyTorch")
    if "framing" in ref:
        # view z shares the z tolerance, zoom (log scale) is tighter, the two probabilities the prob one
        fw = list(np.max(np.abs(np.array(framing) - np.array(ref["framing"])), 0)) if framing else [np.inf] * 4
        print("LumaVision framing: max abs diff view %.3f zoom %.3f wider %.3f tighter %.3f" % tuple(fw))
        if fw[0] > VISION_Z_TOL or fw[1] > 0.25 or max(fw[2], fw[3]) > VISION_PROB_TOL:
            fails.append("LumaVision framing differs from PyTorch")
    return fails


def verify_depth(ct, path: Path, ref: dict, ims) -> list[str]:
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hf.export_depth import H, W
    m = ct.models.MLModel(str(path))
    # Bokeh.still only uses disparity ratios ((s - d) / (0.45 s)), so a global
    # scale is harmless: fit it first, then compare what is left.
    means, corrs, scales = [], [], []
    for im, want in zip(ims[:4], ref["disparity_q"]):
        got = np.asarray(m.predict({"image": im.resize((W, H))})["disparity"], np.float64).reshape(H, W)[::4, ::4]
        want = np.array(want, np.float64)
        a = float((got * want).sum() / max((want * want).sum(), 1e-9))
        scales.append(a)
        means.append(float(np.abs(got - a * want).mean()))
        corrs.append(float(np.corrcoef(got.ravel(), want.ravel())[0, 1]))
    print(f"LumaDepth: scale {min(scales):.3f}..{max(scales):.3f}, mean abs diff after scale max {max(means):.4f}, "
          f"min correlation {min(corrs):.4f} (reference made with transformers {ref.get('transformers', '?')})")
    if max(means) > DEPTH_MEAN_TOL or min(corrs) < DEPTH_CORR_MIN or not 0.8 <= min(scales) <= max(scales) <= 1.25:
        return ["LumaDepth differs from PyTorch"]
    return []

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--scene-head", type=Path)
    r.add_argument("--aesthetic-head", type=Path)
    r.add_argument("--vision-heads", type=Path)
    r.add_argument("--depth", help="Depth Anything V2 Small weights (HF id or directory)")
    r.add_argument("--framing", type=Path, help="framing_head.pt (hf/train_framing.py)")
    r.add_argument("--view-as-crop", action="store_true")
    r.add_argument("--judge", type=Path, nargs="*", help="judge_head.pt files (hf/train_judge.py)")
    r.add_argument("--blend", type=Path, help="per-head weights (hf/blend_judge.py)")
    r.add_argument("--motion", type=Path, help="motion.pt (hf/train_motion.py)")
    r.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--models", type=Path, required=True)
    v.add_argument("--reference", type=Path, help="default: <models>/reference.json")
    args = ap.parse_args(argv)
    if args.cmd == "reference":
        reference(args.scene_head, args.aesthetic_head, args.out, args.vision_heads, args.depth, args.framing,
                  args.view_as_crop, args.judge, args.blend, args.motion)
        return 0
    return verify(args.models, args.reference)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
