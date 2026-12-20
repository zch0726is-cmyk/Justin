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
  framing      [4]   (with --framing) view score z (framings of the same
                     scene ranked by people, CPC + GAIC); zoom = log of the
                     linear scale change to the framing people chose, + =
                     tighter; P(>= 1.25x wider); P(>= 1.25x tighter)
                     (hf/train_framing.py). With --view-as-crop the view
                     score also replaces composition[0].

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
CELLS = [(0, 3), (2, 5), (4, 7)]  # hf/framing_feats.py


def build(heads_path: Path, framing_path: Path | None = None, view_as_crop: bool = False,
          judge_paths: list[Path] | None = None, blend_path: Path | None = None):
    import timm
    import torch
    import torch.nn as nn

    ck = torch.load(heads_path, map_location="cpu", weights_only=False)
    dim = ck["dim"]
    backbone = timm.create_model(ck["backbone"], pretrained=True, num_classes=0).eval()
    cfg = backbone.pretrained_cfg
    aadb_attrs = ck["aadb_attrs"]
    n = ck["norms"]

    fr = torch.load(framing_path, map_location="cpu", weights_only=False) if framing_path else None
    jds = [torch.load(p, map_location="cpu", weights_only=False) for p in (judge_paths or [])]
    jd = jds[0] if jds else None
    # per head: weights over (old heads, judge 1, judge 2, ...) from hf/blend_judge.py;
    # without a blend file, the first judge alone
    weights = json.loads(Path(blend_path).read_text())["weights"] if blend_path else {}
    def w_of(head):
        w = weights.get(head)
        return w if w is not None else [0.0, 1.0] + [0.0] * (len(jds) - 1)

    class LumaVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            if fr is not None:
                from hf.train_framing import build_head
                self.framing = build_head(width=fr["width"], layers=fr["layers"], tokens=fr["tokens"])
                self.framing.load_state_dict(fr["state"])
                self.view_mu, self.view_sd = float(fr["view_mu"]), float(fr["view_sd"])
            self.scene = scene_head(dim)
            self.aesthetic = AestheticHead.build(dim)
            self.aadb = mlp(dim, len(aadb_attrs))
            self.crop = mlp(dim, 1)
            self.spaq = mlp(dim, len(ck["spaq_attrs"]))
            self.koniq = mlp(dim, 1)
            self.light_class = mlp(dim, len(ck["light_classes"]))
            self.portrait = mlp(dim, 1)
            self.eyes = mlp(dim, 1)
            if jd is not None:
                from hf.judge_feats import multilevel
                from hf.train_judge import build_judge
                self.levels = multilevel(backbone)
                self.judges = nn.ModuleList()
                for c in jds:
                    j = build_judge(dim=c["dim"], width=c["width"], layers=c["layers"], tokens=c["tokens"])
                    j.load_state_dict(c["state"])
                    self.judges.append(j.eval())
                self.ava_mu_j, self.ava_sd_j = jd["norms"]["ava"]  # full AVA (the old pair came from a 10 % subset)
            self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
            self.register_buffer("bins", torch.arange(1, 11, dtype=torch.float32))
            self.ava_mu, self.ava_sd = float(n["ava_mu"]), float(n["ava_sd"])
            self.comp_idx = [aadb_attrs.index("score")] + [aadb_attrs.index(a) for a in COMPOSITION_ATTRS]
            self.light_idx = aadb_attrs.index("Light")

        def forward(self, x):  # x in [0, 1]
            xn = (x - self.mean) / self.std
            if jd is not None:  # LumaJudge (hf/train_judge.py), blended with the old heads per head
                tok20 = self.levels(xn)  # B x 20 x 768; token 0 = the class token, 1-9 = cells
                f = tok20[:, 0]
                dist0, pref0 = self.aesthetic(f)
                cands = [{"scene": torch.softmax(self.scene(f), -1), "dist": dist0, "pref": pref0, "aadb": self.aadb(f),
                          "spaq": self.spaq(f), "koniq": self.koniq(f), "portrait": self.portrait(f),
                          "light": torch.softmax(self.light_class(f), -1), "eyes": self.eyes(f)[:, 0]}]
                for j in self.judges:
                    o = j(tok20)
                    cands.append({**o, "scene": torch.softmax(o["scene"], -1), "light": torch.softmax(o["light"], -1)})

                def mix(head):
                    out = None
                    for wi, c in zip(w_of(head), cands):
                        if wi:
                            out = wi * c[head] if out is None else out + wi * c[head]
                    return out

                scene = mix("scene")
                score = (mix("dist") * self.bins).sum(-1, keepdim=True)
                aesthetic = torch.cat([score, mix("pref").unsqueeze(-1), (score - self.ava_mu_j) / self.ava_sd_j], -1)
                a = mix("aadb")
                composition = torch.cat([a[:, :1], a[:, self.comp_idx]], -1)  # [0] is the framing view score
                lighting = torch.cat([a[:, self.light_idx:self.light_idx + 1], mix("spaq"), mix("koniq"), mix("light")], -1)
                portrait = torch.cat([mix("portrait"), torch.sigmoid(mix("eyes")).unsqueeze(-1)], -1)
                tok = tok20[:, :10]
            else:
                t = self.backbone.forward_features(xn)  # B x 50 x 768
                f = t[:, 0]  # the pooled feature (class token) every head was trained on
                scene = torch.softmax(self.scene(f), -1)
                dist, pref = self.aesthetic(f)
                score = (dist * self.bins).sum(-1, keepdim=True)
                aesthetic = torch.cat([score, pref.unsqueeze(-1), (score - self.ava_mu) / self.ava_sd], -1)
                a = self.aadb(f)
                composition = torch.cat([self.crop(f), a[:, self.comp_idx]], -1)
                lighting = torch.cat([a[:, self.light_idx:self.light_idx + 1], self.spaq(f), self.koniq(f),
                                      torch.softmax(self.light_class(f), -1)], -1)
                portrait = torch.cat([self.portrait(f), torch.sigmoid(self.eyes(f))], -1)
                if fr is not None:
                    g = t[:, 1:].reshape(t.shape[0], 7, 7, t.shape[-1])
                    cells = [g[:, r0:r1, c0:c1].mean((1, 2)) for r0, r1 in CELLS for c0, c1 in CELLS]
                    tok = torch.stack([f] + cells, 1)
            if fr is None:
                return scene, aesthetic, composition, lighting, portrait
            view, zoom, logits, _ = self.framing(tok)
            view = (view - self.view_mu) / self.view_sd
            p = torch.softmax(logits, -1)
            framing = torch.stack([view, zoom, p[:, 0], p[:, 2]], -1)
            if view_as_crop:
                composition = torch.cat([view.unsqueeze(-1), composition[:, 1:]], -1)
            return scene, aesthetic, composition, lighting, portrait, framing

    m = LumaVision()
    for name, state in ck["heads"].items():
        getattr(m, name).load_state_dict(state)
    return m.eval(), ck


def export(heads: Path, out: Path, mode: str, framing: Path | None = None, view_as_crop: bool = False,
           judges: list[Path] | None = None, blend: Path | None = None) -> dict:
    import coremltools as ct
    import torch

    model, ck = build(heads, framing, view_as_crop, judges, blend)
    outputs = OUTPUTS + (["framing"] if framing else [])
    example = torch.rand(1, 3, SIZE, SIZE)
    prog = torch.export.export(model, (example,)).run_decompositions({})
    image = ct.ImageType(name="image", shape=(1, 3, SIZE, SIZE), scale=1 / 255.0, color_layout=ct.colorlayout.RGB)
    mlmodel = ct.convert(prog, inputs=[image], outputs=[ct.TensorType(name=o) for o in outputs],
                         convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                         compute_precision=ct.precision.FLOAT16)
    if mode != "fp16":
        mlmodel = compress(mlmodel, mode)
    mlmodel.short_description = ("LumaVision: one CLIP ViT-B/32 pass -> " + ", ".join(outputs) +
                                 " (see training/hf/export_vision.py for the layout)")
    mlmodel.author = "Luma training/hf (frozen backbone + trained heads)"
    meta = mlmodel.user_defined_metadata
    meta["backbone"] = ck["backbone"]
    meta["scene_classes"] = ",".join(ck["scene_classes"])
    meta["light_classes"] = ",".join(ck["light_classes"])
    meta["input"] = "224x224 RGB, letterbox (.scaleFit)"
    if judges:
        meta["heads"] = "LumaJudge: shared trunk on multi-level tokens (blocks 4, 6, 8, 10, 12 + 3x3 cells)"
    if framing:
        meta["framing"] = "view z, zoom log (+ tighter), P(wider), P(tighter)" + ("; composition[0] = view z" if view_as_crop else "")
    mlmodel.save(str(out))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"out": str(out), "megabytes": round(size / 1e6, 1), "compression": mode, "outputs": outputs}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compress", choices=["fp16", "int8", "pal8", "pal6g", "pal6"], default="pal8")
    ap.add_argument("--framing", type=Path, help="framing_head.pt from hf/train_framing.py")
    ap.add_argument("--view-as-crop", action="store_true", help="the framing view score replaces composition[0]")
    ap.add_argument("--judge", type=Path, nargs="*", help="judge_head.pt files from hf/train_judge.py")
    ap.add_argument("--blend", type=Path, help="per-head weights from hf/blend_judge.py (old heads first)")
    args = ap.parse_args(argv)
    print(json.dumps(export(args.heads, args.out, args.compress, args.framing, args.view_as_crop, args.judge, args.blend),
                      indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
