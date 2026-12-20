#!/usr/bin/env python3
"""Export the aesthetic model to Core ML (LumaAesthetic.mlpackage).
Outputs `score` (1...10) and `preference` (logit), names expected by
LumaApple/SceneModelRunner.swift (AestheticModelRunner)."""
from __future__ import annotations

import argparse

import coremltools as ct
import torch
import torch.nn as nn

from aesthetic.train_aesthetic import IMAGE_SIZE, AestheticNet


class ExportHead(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        _, score, pref = self.m(x)
        return score, pref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="LumaAesthetic.mlpackage")
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    net = AestheticNet(ckpt["backbone"], pretrained=False)
    net.load_state_dict(ckpt["model"])
    model = ExportHead(net).eval()
    example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    traced = torch.jit.trace(model, example)
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="score"), ct.TensorType(name="preference")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )
    ml.short_description = "Luma aesthetic model (score distribution + human preference)"
    for k, v in ckpt["metrics"].items():
        ml.user_defined_metadata[k] = f"{v:.4f}"
    ml.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
