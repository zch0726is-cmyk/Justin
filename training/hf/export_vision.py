#!/usr/bin/env python3
"""Backbone + all LumaVision heads -> one Core ML package.

    python -m hf.export_vision --heads models/heads/vision_heads.pt --out LumaVision.mlpackage

Input "image": 224 x 224 RGB, letterboxed by Vision (.scaleFit), scaled 1/255
(ImageNet-CLIP normalisation is inside the model). One prediction returns:

  scene        [18]  probabilities over luma_train.taxonomy.SCENE_CLASSES
  aesthetic    [3]   AVA mean score (1-10), preference log-odds, score z
  composition  [8]   z: crop composition (GAIC), AADB overall, rule of thirds,
                     balancing elements, symmetry, repetition, object
                     emphasis, depth of field
  lighting     [14]  z: AADB light, SPAQ MOS, brightness, colourfulness,
                     contrast, noisiness, sharpness, KonIQ quality; then
                     probabilities: night, golden, sunny, overcast,
                     artificial, daylight
  portrait     [2]   z: portrait aesthetics (TAD66K); probability eyes open
                     (meaningful on a face crop)

"z" = standard score against the head's training labels. LumaFix
(ipa-patch/LumaFix/LumaModels.m) reads these indices; keep them in step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.export_models import compress  # noqa: E402
from hf.train_heads import AestheticHead, scene_head  # noqa: E402
from hf.train_vision import COMPOSITION_ATTRS, mlp  # noqa: E402

SIZE = 224
OUTPUTS = ["scene", "aesthetic", "composition", "lighting", "portrait"]


def build(heads_path: Path):
    import timm
    import torch
    import torch.nn as nn

    ck = torch.load(heads_path, map_location="cpu", weights_only=False)
    dim = ck["dim"]
    backbone = timm.create_model(ck["backbone"], pretrained=True, num_classes=0).eval()
    cfg = backbone.pretrained_cfg
    aadb_attrs = ck["aadb_attrs"]
    n = ck["norms"]

    class LumaVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.scene = scene_head(dim)
            self.aesthetic = AestheticHead.build(dim)
            self.aadb = mlp(dim, len(aadb_attrs))
            self.crop = mlp(dim, 1)
            self.spaq = mlp(dim, len(ck["spaq_attrs"]))
            self.koniq = mlp(dim, 1)
            self.light_class = mlp(dim, len(ck["light_classes"]))
            self.portrait = mlp(dim, 1)
            self.eyes = mlp(dim, 1)
            self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
            self.register_buffer("bins", torch.arange(1, 11, dtype=torch.float32))
            self.ava_mu, self.ava_sd = float(n["ava_mu"]), float(n["ava_sd"])
            self.comp_idx = [aadb_attrs.index("score")] + [aadb_attrs.index(a) for a in COMPOSITION_ATTRS]
            self.light_idx = aadb_attrs.index("Light")

        def forward(self, x):  # x in [0, 1]
            f = self.backbone((x - self.mean) / self.std)
            scene = torch.softmax(self.scene(f), -1)
            dist, pref = self.aesthetic(f)
            score = (dist * self.bins).sum(-1, keepdim=True)
            aesthetic = torch.cat([score, pref.unsqueeze(-1), (score - self.ava_mu) / self.ava_sd], -1)
            a = self.aadb(f)
            composition = torch.cat([self.crop(f), a[:, self.comp_idx]], -1)
            lighting = torch.cat([a[:, self.light_idx:self.light_idx + 1], self.spaq(f), self.koniq(f),
                                  torch.softmax(self.light_class(f), -1)], -1)
            portrait = torch.cat([self.portrait(f), torch.sigmoid(self.eyes(f))], -1)
            return scene, aesthetic, composition, lighting, portrait

    m = LumaVision()
    for name, state in ck["heads"].items():
        getattr(m, name).load_state_dict(state)
    return m.eval(), ck


def export(heads: Path, out: Path, mode: str) -> dict:
    import coremltools as ct
    import torch

    model, ck = build(heads)
    example = torch.rand(1, 3, SIZE, SIZE)
    prog = torch.export.export(model, (example,)).run_decompositions({})
    image = ct.ImageType(name="image", shape=(1, 3, SIZE, SIZE), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)
    mlmodel = ct.convert(prog, inputs=[image], outputs=[ct.TensorType(name=o) for o in OUTPUTS],
                         convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                         compute_precision=ct.precision.FLOAT16)
    if mode != "fp16":
        mlmodel = compress(mlmodel, mode)
    mlmodel.short_description = ("LumaVision: one CLIP ViT-B/32 pass -> scene, aesthetic, composition, "
                                 "lighting, portrait (see training/hf/export_vision.py for the layout)")
    mlmodel.author = "Luma training/hf (frozen backbone + trained heads)"
    meta = mlmodel.user_defined_metadata
    meta["backbone"] = ck["backbone"]
    meta["scene_classes"] = ",".join(ck["scene_classes"])
    meta["light_classes"] = ",".join(ck["light_classes"])
    meta["input"] = "224x224 RGB, letterbox (.scaleFit)"
    mlmodel.save(str(out))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"out": str(out), "megabytes": round(size / 1e6, 1), "compression": mode, "outputs": OUTPUTS}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compress", choices=["fp16", "int8", "pal8", "pal6g", "pal6"], default="pal8")
    args = ap.parse_args(argv)
    print(json.dumps(export(args.heads, args.out, args.compress), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
