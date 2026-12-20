#!/usr/bin/env python3
"""Export the trained scene classifier to Core ML (LumaScene.mlpackage).

The model takes a 256×256 RGB image, outputs class probabilities with labels
equal to SceneKind raw values, and is weight-palettized to 6 bits (~4 MB for
MobileNetV4-M) so it runs every viewfinder analysis frame on the Neural Engine.
"""
from __future__ import annotations

import argparse

import coremltools as ct
import coremltools.optimize as cto
import torch
import torch.nn as nn

from luma_train.taxonomy import SCENE_CLASSES
from scene.train_scene import IMAGE_SIZE, build_model


class WithSoftmax(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="LumaScene.mlpackage")
    ap.add_argument("--nbits", type=int, default=6)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    assert tuple(ckpt["classes"]) == SCENE_CLASSES, "class list changed since training"
    model = build_model(ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model = WithSoftmax(model).eval()

    example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    traced = torch.jit.trace(model, example)
    # Mean/std normalisation lives inside the model (train_scene.Normalized),
    # so the image input is plain RGB scaled to 0...1, exactly as in training.
    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0,
                             color_layout=ct.colorlayout.RGB)],
        classifier_config=ct.ClassifierConfig(list(SCENE_CLASSES)),
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )
    if args.nbits < 16:
        cfg = cto.coreml.OptimizationConfig(
            global_config=cto.coreml.OpPalettizerConfig(mode="kmeans", nbits=args.nbits))
        mlmodel = cto.coreml.palettize_weights(mlmodel, cfg)
    mlmodel.short_description = "Luma scene classifier"
    mlmodel.user_defined_metadata["classes"] = ",".join(SCENE_CLASSES)
    mlmodel.user_defined_metadata["val_macro_recall"] = f"{ckpt['metrics']['macro_recall']:.4f}"
    mlmodel.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
