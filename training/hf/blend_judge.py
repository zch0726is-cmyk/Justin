#!/usr/bin/env python3
"""Per-head blend of the old class-token heads and the LumaJudge models.

    python -m hf.blend_judge --judge /data/luma/judge --models runs/judge/judge_head.pt \
        runs/judge_aes/judge_head.pt --out models/heads/judge_blend.json

For every exported head, the blend weights over (old heads, judge 1, judge 2,
...) are chosen on the validation photos from a grid on the simplex (steps of
0.25), then scored once on the test photos next to each model alone. Blending
averages probabilities (scene, lighting condition), vote distributions
(aesthetic), and z-scores / logits (everything else); a weight of 1 on one
model is "pick that model". A head that a judge was not trained for gets
weight 0 there. The JSON is read by hf/export_vision.py --blend.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf import train_judge as J  # noqa: E402
from hf.train_heads import spearman  # noqa: E402
from hf.vision_feats import AADB_ATTRS, SPAQ_ATTRS  # noqa: E402

BINS = np.arange(1, 11, dtype=np.float64)
# head -> (source with its labels, metric on (prediction, labels, rows))
HEADS = ["scene", "dist", "pref", "aadb", "spaq", "koniq", "portrait", "light", "eyes"]


def load_judge(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = J.build_judge(dim=ck["dim"], width=ck["width"], layers=ck["layers"], tokens=ck["tokens"])
    m.load_state_dict(ck["state"])
    m.eval()
    trained = set(ck.get("sources", ["ava", "tadall", "aadb", "koniq", "spaq", "scene", "eyes"]))
    return m, ck, trained


def judge_predictions(m, S, rows_by_src):
    import torch
    out = {}
    with torch.no_grad():
        for n, src in S.items():
            rows = rows_by_src[n]
            res = {}
            for i in range(0, len(rows), 2048):
                t = torch.from_numpy(src.raw_cls_tokens(rows[i:i + 2048]))
                o = m(t)
                for k, v in o.items():
                    res.setdefault(k, []).append(v.numpy())
            out[n] = {k: np.concatenate(v) for k, v in res.items()}
    return out


def to_space(head, p):
    """Values that are averaged: probabilities for scene/light, the distribution for dist."""
    if head in ("scene", "light"):
        e = np.exp(p - p.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return p


def metric(head, pred, lab, rows):
    """Higher is better; None when the source has no labels for the head."""
    if head == "dist" and "dist" in lab:
        return spearman((pred * BINS).sum(1), (lab["dist"][rows] * BINS).sum(1))
    if head == "pref" and "dist" in lab:
        return spearman(pred, (lab["dist"][rows] * BINS).sum(1))
    if head == "scene" and "scene_idx" in lab:
        t = lab["scene_idx"][rows]
        p = pred.argmax(1)
        return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))
    if head == "light" and "light" in lab:
        y = lab["light"][rows]
        m = y >= 0
        return float((pred[m].argmax(1) == y[m]).mean()) if m.any() else None
    if head == "eyes" and "eyes" in lab:
        return float(((pred > 0) == (lab["eyes"][rows] > 0.5)).mean())
    if head in ("aadb", "spaq", "koniq", "portrait") and head in lab:
        Y = lab[head][rows]
        vals = []
        for j in range(Y.shape[1]):
            m = ~np.isnan(Y[:, j])
            if m.sum() > 10:
                vals.append(spearman(pred[m, j] if pred.ndim > 1 else pred[m], Y[m, j]))
        return float(np.mean(vals)) if vals else None
    return None


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--old-heads", type=Path, default=Path(__file__).resolve().parents[1] / "models/heads/vision_heads.pt")
    ap.add_argument("--sources", nargs="+", default=["ava", "tadall", "aadb", "koniq", "spaq", "scene", "eyes"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    S = J.load_sources(args.judge, args.sources)
    L = {n: J.labels(s) for n, s in S.items()}
    rows = {sp: {n: np.flatnonzero(L[n]["split"] == sp) for n in S} for sp in ("val", "test")}
    # raw tokens are needed (each judge has its own projection): keep only val + test in RAM
    need = {n: np.sort(np.concatenate([rows["val"][n], rows["test"][n]])) for n in S}
    for n, src in S.items():
        idx = need[n]
        raw = np.concatenate([src.raw(idx[i:i + 4096]).astype(np.float16) for i in range(0, len(idx), 4096)])
        pos = {r: i for i, r in enumerate(idx)}
        src.raw_cls_tokens = (lambda r, raw=raw, pos=pos: raw[[pos[x] for x in r]].astype(np.float32))
        src.cls = (lambda r, raw=raw, pos=pos: raw[[pos[x] for x in r], 0].astype(np.float32))
        src.n_eval = len(idx)

    models = [load_judge(p) for p in args.models]
    preds = {}  # split -> model index (0 = old) -> source -> head -> array
    for sp in ("val", "test"):
        old_all = {}
        import torch
        from hf.export_vision import build as build_vision
        mv, _ = build_vision(args.old_heads)
        with torch.no_grad():
            for n, src in S.items():
                f = torch.from_numpy(src.cls(rows[sp][n]))
                dist, pref = mv.aesthetic(f)
                old_all[n] = {"scene": mv.scene(f).numpy(), "dist": dist.numpy(), "pref": pref.numpy(),
                              "aadb": mv.aadb(f).numpy(), "spaq": mv.spaq(f).numpy(), "koniq": mv.koniq(f).numpy(),
                              "portrait": mv.portrait(f).numpy(), "light": mv.light_class(f).numpy(),
                              "eyes": mv.eyes(f).numpy()[:, 0]}
        preds[sp] = [old_all] + [judge_predictions(m, S, rows[sp]) for m, _, _ in models]

    names = ["old"] + [str(p) for p in args.models]
    trained = [set(S)] + [t for _, _, t in models]
    blend, report = {}, {}
    for head in HEADS:
        srcs = [n for n in S if metric(head, to_space(head, preds["val"][0][n][head]), L[n], rows["val"][n]) is not None]
        if not srcs:
            continue
        usable = [i for i in range(len(names)) if all(n in trained[i] for n in srcs) or i == 0]

        def score(w, sp):
            vals = []
            for n in srcs:
                p = sum(w[k] * to_space(head, preds[sp][i][n][head]) for k, i in enumerate(usable))
                vals.append(metric(head, p, L[n], rows[sp][n]))
            return float(np.mean(vals))

        grid = [w for w in itertools.product(*[np.arange(0, 1.01, 0.25)] * len(usable)) if abs(sum(w) - 1) < 1e-6]
        best = max(grid, key=lambda w: score(w, "val"))
        weights = [0.0] * len(names)
        for k, i in enumerate(usable):
            weights[i] = float(best[k])
        blend[head] = weights
        report[head] = {"sources": srcs, "weights": dict(zip(names, weights)),
                        "test_blend": round(score(best, "test"), 4),
                        "test_each": {names[i]: round(score([1.0 if j == k else 0.0 for j in range(len(usable))], "test"), 4)
                                      for k, i in enumerate(usable)}}
        print(head, json.dumps(report[head]), flush=True)
    # drop judges no head uses: the app should not carry (or run) them
    used = [i for i in range(1, len(names)) if any(w[i] for w in blend.values())]
    keep = [0] + used
    blend = {h: [w[i] for i in keep] for h, w in blend.items()}
    print("judges used:", [names[i] for i in used], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"models": [str(args.models[i - 1]) for i in used], "weights": blend,
                                    "report": report}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
