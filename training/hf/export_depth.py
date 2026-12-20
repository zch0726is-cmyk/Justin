#!/usr/bin/env python3
"""Depth Anything V2 Small -> LumaDepth.mlpackage (relative disparity).

    python -m hf.export_depth --out LumaDepth.mlpackage [--weights DIR] [--compress fp16|int8]

The network is the pretrained Depth Anything V2 Small (Apache-2.0,
depth-anything/Depth-Anything-V2-Small-hf); it is not retrained here: a CPU
run on a few GB of data could only make it worse. What this script adds is
the shape the app needs:

  input  "image": 518 x 392 RGB (landscape 4:3; the dylib rotates portrait
         frames), scaled 1/255, ImageNet normalisation inside the model;
  output "disparity": 1 x 392 x 518, relative inverse depth normalised so the
         nearest 1 % of pixels is 1.0 and the far end goes to 0.

Bokeh.still in Luma 0.12 only uses disparity ratios to the subject
((s - d) / (0.45 s)), so a relative map with the far end at 0 is what it
expects from the camera's disparity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

H, W = 392, 518
REPO = "depth-anything/Depth-Anything-V2-Small-hf"


def build(weights: str):
    import torch
    import torch.nn as nn
    from transformers import AutoModelForDepthEstimation

    net = AutoModelForDepthEstimation.from_pretrained(weights).eval()
    # The DINOv2 backbone resizes its position embeddings with bicubic
    # interpolation on every call, which Core ML cannot convert. The input size
    # is fixed, so compute them once and return the constant.
    emb = net.backbone.embeddings
    with torch.no_grad():
        ps = getattr(emb, "patch_size", None) or net.config.backbone_config.patch_size
        n_tokens = (H // ps) * (W // ps) + 1
        fixed = emb.interpolate_pos_encoding(torch.zeros(1, n_tokens, emb.position_embeddings.shape[-1]), H, W)
    emb.register_buffer("fixed_pos", fixed.clone())
    emb.interpolate_pos_encoding = lambda embeddings, height, width: emb.fixed_pos

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):  # x in [0, 1], 1x3xHxW
            d = self.net(pixel_values=(x - self.mean) / self.std).predicted_depth  # 1xHxW, >= 0
            d = torch.relu(d)
            # Robust "near" level: mean of the top 1 % (a sort is not ANE friendly; topk is).
            k = max(1, (H * W) // 100)
            near = torch.topk(d.reshape(1, -1), k, dim=1).values.mean(dim=1).view(1, 1, 1)
            return torch.clamp(d / (near + 1e-6), 0.0, 1.0)

    return Wrapped().eval()


def export(out: Path, weights: str, mode: str) -> dict:
    import coremltools as ct
    import numpy as np
    import torch

    model = build(weights)
    example = torch.rand(1, 3, H, W)
    with torch.no_grad():
        ref = model(example).numpy()
    prog = torch.export.export(model, (example,)).run_decompositions({})
    image = ct.ImageType(name="image", shape=(1, 3, H, W), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)
    mlmodel = ct.convert(prog, inputs=[image], outputs=[ct.TensorType(name="disparity")],
                         convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                         compute_precision=ct.precision.FLOAT16)
    if mode == "int8":
        import coremltools.optimize.coreml as cto
        mlmodel = cto.linear_quantize_weights(mlmodel, cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=4096)))
    mlmodel.short_description = ("Luma depth: Depth Anything V2 Small, relative disparity "
                                 "(1 = nearest, 0 = far), 518x392 landscape input")
    mlmodel.author = "Depth Anything V2 (Apache-2.0); export: Luma training/hf"
    mlmodel.user_defined_metadata["source"] = REPO
    mlmodel.user_defined_metadata["licence"] = "Apache-2.0"
    mlmodel.save(str(out))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"out": str(out), "megabytes": round(size / 1e6, 1), "compression": mode,
            "torch_output_range": [float(ref.min()), float(ref.max())], "shape": list(ref.shape)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", default=REPO, help="HF repo id or local directory")
    ap.add_argument("--compress", choices=["fp16", "int8"], default="fp16")
    args = ap.parse_args(argv)
    print(json.dumps(export(args.out, args.weights, args.compress), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
