#!/usr/bin/env python3
"""Backbone + trained head -> Core ML packages the app loads.

    python -m hf.export_models scene     --head runs/scene_head/head.pt     --out LumaScene.mlpackage
    python -m hf.export_models aesthetic --head runs/aesthetic_head/head.pt --out LumaAesthetic.mlpackage

LumaScene: image 224x224 RGB, classifier over SceneKind raw values
(SceneModelRunner, Vision .centerCrop). LumaAesthetic: image 224x224 RGB
letterboxed by Vision (.scaleFit), outputs "score" (1-10), "preference"
(log-odds) and "distribution" (10 bins) for AestheticModelRunner.
Normalisation lives inside the model; the image input only scales by 1/255.

Before converting, the traced model is checked against the training path
(backbone features -> head) on random images, so export cannot silently
diverge from what was evaluated. Conversion runs on Linux; Core ML
prediction itself needs macOS/iOS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.train_heads import AestheticHead, scene_head  # noqa: E402
from luma_train.taxonomy import SCENE_CLASSES  # noqa: E402

SIZE = 224


def build(task: str, head_path: Path):
    import timm
    import torch
    import torch.nn as nn

    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    backbone = timm.create_model(ckpt["backbone"], pretrained=True, num_classes=0).eval()
    cfg = backbone.pretrained_cfg
    if task == "scene":
        head = scene_head(ckpt["dim"])
    else:
        head = AestheticHead.build(ckpt["dim"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.head = backbone, head
            self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))

        def forward(self, x):  # x in [0, 1]
            f = self.backbone((x - self.mean) / self.std)
            if task == "scene":
                return torch.softmax(self.head(f), -1)
            dist, pref = self.head(f)
            score = (dist * torch.arange(1, 11, dtype=dist.dtype)).sum(-1, keepdim=True)
            return score, pref.unsqueeze(-1), dist

    return Wrapped().eval(), backbone, head, cfg, ckpt


def check_consistency(task, model, backbone, head, cfg) -> float:
    import torch
    x = torch.rand(4, 3, SIZE, SIZE)
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    with torch.no_grad():
        f = backbone((x - mean) / std)
        if task == "scene":
            ref = torch.softmax(head(f), -1)
            got = model(x)
        else:
            ref = head(f)[0]
            got = model(x)[2]
    return float((ref - got).abs().max())


def compress(mlmodel, mode: str):
    """Weight compression. "pal6" per-tensor k-means (small, lossy on these
    backbones), "pal6g" 6-bit per grouped channel (group 16), "pal8" 8-bit,
    "int8" linear per-channel symmetric. CI compares each against PyTorch."""
    import coremltools.optimize.coreml as cto
    if mode == "int8":
        return cto.linear_quantize_weights(mlmodel, cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=4096)))
    if mode == "pal6g":
        cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_grouped_channel",
                                     group_size=16, weight_threshold=4096)
    else:
        cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=int(mode[3:]), weight_threshold=4096)
    return cto.palettize_weights(mlmodel, cto.OptimizationConfig(global_config=cfg))


def export(task: str, head_path: Path, out: Path, mode: str) -> dict:
    import coremltools as ct
    import torch

    model, backbone, head, cfg, ckpt = build(task, head_path)
    diff = check_consistency(task, model, backbone, head, cfg)
    if diff > 1e-4:
        raise SystemExit(f"export wrapper differs from training path by {diff}")
    example = torch.rand(1, 3, SIZE, SIZE)
    if hasattr(torch.jit, "trace"):
        traced = torch.jit.trace(model, example)
    else:  # TorchScript was removed from recent PyTorch: use torch.export
        traced = torch.export.export(model, (example,)).run_decompositions({})
    image = ct.ImageType(name="image", shape=(1, 3, SIZE, SIZE), scale=1 / 255.0,
                         color_layout=ct.colorlayout.RGB)
    common = dict(inputs=[image], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                  compute_precision=ct.precision.FLOAT16)
    if task == "scene":
        mlmodel = ct.convert(traced, classifier_config=ct.ClassifierConfig(list(SCENE_CLASSES)), **common)
        mlmodel.short_description = "Luma scene classifier (SceneKind raw values)"
    else:
        mlmodel = ct.convert(traced, outputs=[ct.TensorType(name="score"), ct.TensorType(name="preference"),
                                              ct.TensorType(name="distribution")], **common)
        mlmodel.short_description = "Luma aesthetic model: score 1-10, preference log-odds, 10-bin distribution"
    if mode != "fp16":
        mlmodel = compress(mlmodel, mode)
    mlmodel.author = "Luma training/hf (frozen backbone + trained head)"
    mlmodel.user_defined_metadata["backbone"] = ckpt["backbone"]
    mlmodel.user_defined_metadata["input"] = "224x224 RGB; scene: center crop, aesthetic: letterbox"
    mlmodel.save(str(out))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    spec = mlmodel.get_spec()
    return {"out": str(out), "megabytes": round(size / 1e6, 1), "wrapper_max_diff": diff,
            "inputs": [i.name for i in spec.description.input],
            "outputs": [o.name for o in spec.description.output], "compression": mode}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["scene", "aesthetic"])
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compress", choices=["fp16", "int8", "pal8", "pal6g", "pal6"],
                    help="weight compression; default: scene int8, aesthetic pal8 (the most accurate "
                         "modes in the macOS Core ML check; 6-bit modes drift too far)")
    args = ap.parse_args(argv)
    mode = args.compress or ("int8" if args.task == "scene" else "pal8")
    info = export(args.task, args.head, args.out, mode)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
