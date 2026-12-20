#!/usr/bin/env python3
"""Train the LumaVision framing head on hf/framing_feats.py features (CPU).

    python -m hf.train_framing --feats /data/feats --out runs/framing \
        [--old-heads models/heads/vision_heads.pt]

Input per view: the backbone's class token and 3 x 3 cells of patch tokens
(10 x 768). A small transformer (2 layers, 256 wide) reads where things sit
in the frame, then four outputs:

  view     how good this framing is, ranked against other framings of the same
           scene (pairwise loss on CPC and GAIC; standardised over training
           views, so it reads as a z like the other heads)
  zoom     log of the linear scale change to the framing people chose,
           + = tighter (Huber loss, clipped to +-1.2)
  wider / tighter   P(the chosen framing is >= 1.25x wider / tighter)
                    (3-way softmax with "keep")

plus auxiliary dx, dy (where the chosen framing's centre is) that are not
exported. Selected on validation (mean of view SRCC and zoom SRCC), scored
once on test, against the old GAIC crop head (class token only) on the same
views and against a class-token-only version of this head.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.train_heads import spearman  # noqa: E402

SOURCES = ["cpc", "gaic", "fcdb", "cuhk"]
STEP = math.log(1.25)  # wider / tighter threshold
ZCLIP = 1.2


def load_all(feats: Path, sources=SOURCES):
    parts = []
    for s in sources:
        p = feats / f"frame_{s}.npz"
        if not p.exists():
            print(f"missing {p}", flush=True)
            continue
        d = np.load(p, allow_pickle=False)
        parts.append({k: d[k] for k in d.files if k != "backbone"} | {"source": np.full(len(d["key"]), s)})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def build_head(dim=768, width=256, layers=2, tokens=10, cls_only=False):
    """Plain ops only (no fused attention kernels), so it exports to Core ML as is."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, heads=4, drop=0.2):
            super().__init__()
            self.heads = heads
            self.n1 = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.o = nn.Linear(width, width)
            self.n2 = nn.LayerNorm(width)
            self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            b, n, c = x.shape
            h = self.heads
            q, k, v = self.qkv(self.n1(x)).reshape(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
            a = torch.softmax(q @ k.transpose(-1, -2) * (c // h) ** -0.5, -1)
            y = (a @ v).transpose(1, 2).reshape(b, n, c)
            x = x + self.drop(self.o(y))
            return x + self.drop(self.ff(self.n2(x)))

    class FramingHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_only = cls_only
            self.norm = nn.LayerNorm(dim)
            self.proj = nn.Linear(dim, width)
            self.pos = nn.Parameter(torch.zeros(1, tokens, width))
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.out_norm = nn.LayerNorm(width)
            self.view = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
            self.zoom = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
            self.cls3 = nn.Linear(width, 3)  # wider, keep, tighter
            self.aux = nn.Linear(width, 2)   # dx, dy

        def forward(self, t):  # t: B x 10 x 768
            if self.cls_only:
                x = self.proj(self.norm(t[:, :1])) + self.pos[:, :1]
            else:  # no slice of pos here: a full-range slice exports as aten.alias, which Core ML lacks
                x = self.proj(self.norm(t)) + self.pos
            for blk in self.blocks:
                x = blk(x)
            x = self.out_norm(x[:, 0])
            return self.view(x)[:, 0], self.zoom(x)[:, 0], self.cls3(x), self.aux(x)

    return FramingHead()


def zoom_class(z):
    return np.where(z < -STEP, 0, np.where(z > STEP, 2, 1))


def group_index(groups):
    """group name -> row indices."""
    order = np.argsort(groups, kind="stable")
    g = groups[order]
    cuts = np.flatnonzero(g[1:] != g[:-1]) + 1
    return {g[s]: order[s:e] for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(g)])}


def predict(head, X, batch=1024):
    import torch
    outs = [[], [], [], []]
    head.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            o = head(torch.from_numpy(X[i:i + batch].astype(np.float32)))
            for k in range(4):
                outs[k].append(o[k].numpy())
    view, zoom, logits, aux = (np.concatenate(o) for o in outs)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return view, zoom, e / e.sum(1, keepdims=True), aux


def ranking_metrics(pred, y, groups, rows):
    srcc, top5, ratio = [], [], []
    for g, r in group_index(groups[rows]).items():
        r = rows[r]
        if len(r) < 4:
            continue
        srcc.append(spearman(pred[r], y[r]))
        order = np.argsort(-y[r])
        best = r[np.argmax(pred[r])]
        top5.append(best in set(r[order[:min(3, len(r))]]))
        ratio.append(float(np.searchsorted(np.sort(y[r]), y[best]) / (len(r) - 1)))
    return {"images": len(srcc), "mean_srcc": round(float(np.nanmean(srcc)), 3),
            "pred_best_in_true_top3": round(float(np.mean(top5)), 3),
            "pred_best_percentile": round(float(np.mean(ratio)), 3)}


def zoom_metrics(pz, pc, z, rows):
    z, pz, pc = z[rows], pz[rows], pc[rows]
    cls = zoom_class(z)
    out = {"n": int(len(rows)), "srcc": round(spearman(pz, z), 3),
           "plcc": round(float(np.corrcoef(pz, z)[0, 1]), 3),
           "mae": round(float(np.mean(np.abs(np.clip(z, -ZCLIP, ZCLIP) - pz))), 3)}
    strong = np.abs(z) > STEP
    out["direction_acc_when_needed"] = round(float(np.mean(np.sign(pz[strong]) == np.sign(z[strong]))), 3)
    for name, k in (("wider", 0), ("tighter", 2)):
        pred = pc[:, k] > 0.5
        tp = (pred & (cls == k)).sum()
        out[f"{name}_precision"] = round(float(tp / max(1, pred.sum())), 3)
        out[f"{name}_recall"] = round(float(tp / max(1, (cls == k).sum())), 3)
        out[f"{name}_share"] = round(float((cls == k).mean()), 3)
    return out


def train(D, tr, va, seed=0, epochs=10, cls_only=False, lr=5e-4, log=print):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    X = D["feats"]
    score = D["score"].astype(np.float32)
    zoom = np.clip(D["zoom"], -ZCLIP, ZCLIP).astype(np.float32)
    cls = zoom_class(D["zoom"]).astype(np.int64)
    aux = np.clip(np.stack([D["dx"], D["dy"]], 1), -1, 1).astype(np.float32)
    groups = D["group"]
    gtr = list(group_index(groups[tr]).values())
    gtr = [tr[g] for g in gtr]
    head = build_head(cls_only=cls_only)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.1)
    steps = epochs * math.ceil(len(gtr) / 48)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    # sources with few photos get more weight per view so each source counts
    src = D["source"]
    counts = {s: int((src[tr] == s).sum()) for s in SOURCES}
    largest = max(counts.values())
    w_src = {s: min(3.0, (largest / n) ** 0.5) if n else 1.0 for s, n in counts.items()}
    log(f"  source weights {w_src}")
    # whole photos are 1 view in ~12 but are what a camera frame looks like
    # most: weight them up so the head does not lean towards "wider" on them
    weight = np.array([w_src[s] for s in src], np.float32) * np.where(D["kind"] == "full", 3.0, 1.0).astype(np.float32)
    best, state, history = -9.0, None, []
    t0 = time.time()
    for ep in range(epochs):
        head.train()
        order = rng.permutation(len(gtr))
        tot = 0.0
        for i in range(0, len(order), 48):
            rows = np.concatenate([gtr[j] for j in order[i:i + 48]])
            xb = torch.from_numpy(X[rows].astype(np.float32))
            # feature noise: the camera's frames are not the photos' crops
            xb = xb + 0.05 * torch.randn_like(xb)
            # drop whole cells now and then, so no single region carries the answer
            keep = (torch.rand(xb.shape[0], xb.shape[1], 1) > 0.1).float()
            keep[:, 0] = 1.0
            xb = xb * keep
            v, z, c, a = head(xb)
            wb = torch.from_numpy(weight[rows])
            lz = (F.huber_loss(z, torch.from_numpy(zoom[rows]), reduction="none", delta=0.3) * wb).mean()
            lc = (F.cross_entropy(c, torch.from_numpy(cls[rows]), reduction="none") * wb).mean()
            la = F.huber_loss(a, torch.from_numpy(aux[rows]), delta=0.2)
            # pairwise ranking of labelled views inside each photo
            g = groups[rows]
            sc = score[rows]
            lab = ~np.isnan(sc)
            li = np.flatnonzero(lab)
            if len(li) > 1:
                gi = g[li]
                same = gi[:, None] == gi[None, :]
                ds = sc[li][:, None] - sc[li][None, :]
                mask = same & (ds > 0.25)
                ii, jj = np.nonzero(mask)
                if len(ii):
                    diff = v[li[ii]] - v[li[jj]]
                    wpair = torch.from_numpy(np.minimum(ds[ii, jj], 2.0).astype(np.float32))
                    lr_ = (F.softplus(-3.0 * diff) * wpair).sum() / wpair.sum()
                else:
                    lr_ = v.sum() * 0
            else:
                lr_ = v.sum() * 0
            loss = 1.0 * lr_ + 1.5 * lz + 0.5 * lc + 0.3 * la
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
        pv, pz, pc, _ = predict(head, X[va])
        vrows = np.arange(len(va))
        lab = ~np.isnan(score[va])
        rk = ranking_metrics(pv, score[va], groups[va], vrows[lab])["mean_srcc"] if lab.any() else 0.0
        zs = spearman(pz, D["zoom"][va])
        sel = 0.5 * rk + 0.5 * zs
        history.append({"epoch": ep, "loss": round(tot, 2), "val_view_srcc": round(rk, 3), "val_zoom_srcc": round(zs, 3)})
        log(f"  epoch {ep:2d} loss {tot:8.2f}  val view {rk:.3f} zoom {zs:.3f}  ({time.time() - t0:.0f} s)")
        if sel > best:
            best, state = sel, {k: t.clone() for k, t in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    return head, history


def old_crop_scores(old_heads: Path, X):
    import torch
    from hf.train_vision import mlp
    ck = torch.load(old_heads, map_location="cpu", weights_only=False)
    m = mlp(ck["dim"], 1)
    m.load_state_dict(ck["heads"]["crop"])
    m.eval()
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(X[i:i + 4096, 0].astype(np.float32)))[:, 0].numpy()
                               for i in range(0, len(X), 4096)])


def report(D, head, rows, old=None):
    pv, pz, pc, _ = predict(head, D["feats"][rows])
    full = {k: np.full(len(D["key"]), np.nan, np.float32) for k in ("v", "z")}
    full["v"][rows], full["z"][rows] = pv, pz
    pcf = np.zeros((len(D["key"]), 3), np.float32)
    pcf[rows] = pc
    out = {}
    for s in SOURCES:
        r = rows[D["source"][rows] == s]
        if not len(r):
            continue
        o = {"zoom": zoom_metrics(full["z"], pcf, D["zoom"], r)}
        lab = r[~np.isnan(D["score"][r])]
        if len(lab):
            o["view"] = ranking_metrics(full["v"], D["score"], D["group"], lab)
            if old is not None:
                o["view_old_gaic_head"] = ranking_metrics(old, D["score"], D["group"], lab)
        out[s] = o
    out["all_zoom"] = zoom_metrics(full["z"], pcf, D["zoom"], rows)
    whole = rows[D["kind"][rows] == "full"]
    out["whole_photo_zoom"] = {"mean_true": round(float(D["zoom"][whole].mean()), 3),
                               "mean_pred": round(float(full["z"][whole].mean()), 3),
                               "p_wider_fired": round(float((pcf[whole, 0] > 0.6).mean()), 3)}
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--old-heads", type=Path, default=Path(__file__).resolve().parents[1] / "models/heads/vision_heads.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablation", action="store_true", help="also train a class-token-only head")
    args = ap.parse_args(argv)
    import torch

    D = load_all(args.feats)
    split = D["split"]
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    print(f"views: train {len(tr)} val {len(va)} test {len(te)}", flush=True)
    old = old_crop_scores(args.old_heads, D["feats"]) if args.old_heads.exists() else None

    head, history = train(D, tr, va, seed=args.seed, epochs=args.epochs)
    pv_tr = predict(head, D["feats"][tr])[0]
    view_mu, view_sd = float(pv_tr.mean()), float(pv_tr.std() + 1e-6)
    result = {"views": {"train": len(tr), "val": len(va), "test": len(te)},
              "per_source_views": {s: int((D["source"] == s).sum()) for s in SOURCES},
              "test": report(D, head, te, old), "val": report(D, head, va, old), "history": history,
              "view_norm": [view_mu, view_sd]}
    if args.ablation:
        h2, _ = train(D, tr, va, seed=args.seed, epochs=args.epochs, cls_only=True)
        result["test_cls_only"] = report(D, h2, te)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": head.state_dict(), "view_mu": view_mu, "view_sd": view_sd, "width": 256, "layers": 2,
                "tokens": 10, "cells": [[0, 3], [2, 5], [4, 7]], "zoom_step": STEP}, args.out / "framing_head.pt")
    (args.out / "framing_metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("views", "test")}, indent=1))
    if args.ablation:
        print(json.dumps({"test_cls_only": result["test_cls_only"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
