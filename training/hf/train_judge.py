#!/usr/bin/env python3
"""LumaJudge: every LumaVision head trained together on multi-level tokens (CPU).

    python -m hf.train_judge --judge /data/luma/judge --out runs/judge [--sources ava tadall aadb ...]

Input: the 20 tokens per photo from hf/judge_feats.py. A shared trunk (token
projection, 2 transformer blocks, 256 wide) reads all of them; small heads on
the pooled output give what LumaVision exports:

  scene        18 classes                        (scene photos, soft targets)
  aesthetic    AVA vote distribution (EMD) + preference log-odds (crowd
               preference between photos, Bradley-Terry), as hf/train_heads.py
  aadb         12 AADB attributes and score      (z)
  spaq / koniq technical quality                 (z)
  light        6 lighting conditions             (TAD66K themes + SPAQ night)
  portrait     TAD66K portrait / people / family aesthetics (z)
  tad          TAD66K aesthetic score, all 47 themes (z; trains the trunk)
  eyes         P(eyes open) on face crops

Every photo carries labels for some heads only; losses are masked. Batches mix
the sources (square-root of their size), so the small sets are seen often and
AVA does not drown them. Selection: best mean validation score over the heads;
each head is then scored once on its test split, next to the old heads (one
class-token MLP per head, models/heads/vision_heads.pt) on the same photos.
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
from hf.train_heads import crowd_preference, spearman  # noqa: E402
from hf.vision_feats import AADB_ATTRS, LIGHT_CLASSES, SPAQ_ATTRS  # noqa: E402
from luma_train.taxonomy import CLASS_INDEX, SCENE_CLASSES, soft_target  # noqa: E402

BINS = np.arange(1, 11, dtype=np.float64)


# ------------------------------------------------------------------ data

class Source:
    """One feature file (or the AVA shards): label arrays, and the tokens reduced by
    a Reducer into RAM (float16), plus the raw class token for the old heads."""

    def __init__(self, name, files):
        self.name = name
        feats, cols = [], {}
        for f in files:
            d = np.load(f, allow_pickle=False)
            npy = Path(str(f).replace(".npz", ".feats.npy"))
            feats.append(np.load(npy, mmap_mode="r") if npy.exists() else d["feats"])
            for k in d.files:
                if k in ("feats", "backbone"):
                    continue
                cols.setdefault(k, []).append(d[k])
        self.parts = feats
        self.offsets = np.cumsum([0] + [len(p) for p in feats])
        self.cols = {k: np.concatenate(v) for k, v in cols.items()}
        self.n = int(self.offsets[-1])
        self.red = None

    def raw(self, rows):
        """Raw tokens (n x 20 x 768) from disk, in the order of `rows`."""
        rows = np.asarray(rows)
        out = np.empty((len(rows),) + self.parts[0].shape[1:], np.float32)
        part = np.searchsorted(self.offsets, rows, side="right") - 1
        for p in np.unique(part):
            m = part == p
            local = rows[m] - self.offsets[p]
            order = np.argsort(local)
            got = np.asarray(self.parts[p][local[order]], np.float32)
            tmp = np.empty_like(got)
            tmp[order] = got
            out[m] = tmp
        return out

    def reduce(self, reducer):
        """One sequential pass over the files: reduced tokens and raw class token into RAM."""
        self.red = np.empty((self.n, reducer.n_tokens, reducer.k), np.float16)
        self.cls_raw = np.empty((self.n, self.parts[0].shape[-1]), np.float16)
        for p, part in enumerate(self.parts):
            for i in range(0, len(part), 4096):
                t = np.asarray(part[i:i + 4096], np.float32)
                o = self.offsets[p] + i
                self.red[o:o + len(t)] = reducer(t)
                self.cls_raw[o:o + len(t)] = t[:, 0]
        self.parts = None  # drop the memory maps

    def tokens(self, rows):
        return self.red[np.asarray(rows)].astype(np.float32)

    def cls(self, rows):
        return self.cls_raw[np.asarray(rows)].astype(np.float32)


class Reducer:
    """Per token position: subtract the mean, project on the top-k principal axes
    (fitted on training photos of every source). Halves memory and compute; the
    exported model applies the same fixed projection before the trunk."""

    def __init__(self, mean, W):
        self.mean, self.W = mean.astype(np.float32), W.astype(np.float32)  # (T, D), (T, D, k)
        self.n_tokens, self.k = W.shape[0], W.shape[2]

    def __call__(self, t):
        return np.einsum("btd,tdk->btk", t - self.mean, self.W)

    @staticmethod
    def fit(S, L, k=384, per_source=6000, seed=0):
        rng = np.random.default_rng(seed)
        sample = []
        for n, src in S.items():
            tr = np.flatnonzero(L[n]["split"] == "train")
            pick = np.sort(rng.choice(tr, min(per_source * (3 if n == "ava" else 1), len(tr)), replace=False))
            sample.append(src.raw(pick))
        X = np.concatenate(sample)  # m x T x D
        mean = X.mean(0)
        W, kept = [], []
        for t in range(X.shape[1]):
            Z = X[:, t] - mean[t]
            cov = Z.T @ Z / len(Z)
            val, vec = np.linalg.eigh(cov)
            order = np.argsort(val)[::-1]
            W.append(vec[:, order[:k]])
            kept.append(float(val[order[:k]].sum() / val.sum()))
        return Reducer(mean, np.stack(W)), kept


def load_sources(judge: Path, names):
    out = {}
    for n in names:
        if n == "ava":
            files = sorted(judge.glob("judge_ava_*.npz"))
        else:
            files = ([judge / f"judge_{n}.npz"] if (judge / f"judge_{n}.npz").exists() else []) + \
                sorted(judge.glob(f"judge_{n}_part*.npz"))
        if not files:
            print(f"no features for {n}", flush=True)
            continue
        out[n] = Source(n, files)
        print(f"{n}: {out[n].n} photos", flush=True)
    return out


def num(a):
    """Float column; a chunk where every value was missing was saved as empty strings."""
    if a.dtype.kind in "US":
        return np.array([float(x) if x not in ("", "nan") else np.nan for x in a], np.float32)
    return a.astype(np.float32)


def labels(src: Source):
    """Per-source label arrays (NaN / -1 = absent) and splits."""
    c, n = src.cols, src.n
    L = {"split": c["split"].astype(str)}
    if src.name == "spaq":  # ratio802 has no test part: its val is the test set (as train_vision)
        L["split"] = np.where(L["split"] == "val", "test", L["split"])
        tr = np.flatnonzero(L["split"] == "train")
        L["split"][tr[::10]] = "val"
    if src.name == "scene":
        L["scene"] = np.stack([soft_target({s: 1.0}) for s in c["scene"]]).astype(np.float32)
        L["scene_idx"] = np.array([CLASS_INDEX[s] for s in c["scene"]])
    if "dist" in c:
        L["dist"] = c["dist"].astype(np.float32)
        L["votes"] = c.get("votes", np.full(n, 100.0)).astype(np.float32)
    if src.name == "aadb":
        L["aadb"] = np.stack([c[a] for a in AADB_ATTRS], 1).astype(np.float32)
    if src.name == "spaq":
        L["spaq"] = np.stack([c[f"spaq_{a}"] for a in SPAQ_ATTRS], 1).astype(np.float32)
        light = np.full(n, -1)
        light[c["night"] > 0.5] = LIGHT_CLASSES.index("night")
        L["light"] = light
    if src.name == "koniq":
        L["koniq"] = c["koniq_mos"][:, None].astype(np.float32)
    if src.name in ("tad", "tadall"):
        L["portrait"] = num(c["portrait_score"])[:, None]
        L["light"] = np.array([LIGHT_CLASSES.index(x) if x in LIGHT_CLASSES else -1 for x in c["light_class"]])
        if "tad_score" in c:
            L["tad"] = num(c["tad_score"])[:, None]
    if src.name == "eyes":
        L["eyes"] = c["eyes_open"].astype(np.float32)
    return L


REG = {"aadb": len(AADB_ATTRS), "spaq": len(SPAQ_ATTRS), "koniq": 1, "portrait": 1, "tad": 1}


# ------------------------------------------------------------------ model

def build_judge(dim=384, width=256, layers=2, tokens=20, drop=0.2, raw_dim=768):
    """Plain ops only (exports to Core ML as is; see hf/train_framing.py)."""
    import torch
    import torch.nn as nn
    from hf.train_framing import build_head

    proto = build_head(dim=dim, width=width, layers=layers, tokens=tokens)
    Block = type(proto.blocks[0])

    def mlp(out):
        return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, out))

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            # the fixed per-position projection (Reducer), applied when given raw tokens
            self.register_buffer("r_mean", torch.zeros(tokens, raw_dim))
            self.register_buffer("r_w", torch.zeros(tokens, raw_dim, dim))
            self.norm = nn.LayerNorm(dim)
            self.proj = nn.Linear(dim, width)
            self.pos = nn.Parameter(torch.zeros(1, tokens, width))
            self.blocks = nn.ModuleList([Block(drop=drop) for _ in range(layers)])
            self.out_norm = nn.LayerNorm(width)
            self.scene = mlp(len(SCENE_CLASSES))
            self.dist = mlp(10)
            self.pref = mlp(1)
            self.aadb = mlp(REG["aadb"])
            self.spaq = mlp(REG["spaq"])
            self.koniq = mlp(1)
            self.portrait = mlp(1)
            self.tad = mlp(1)
            self.light = mlp(len(LIGHT_CLASSES))
            self.eyes = mlp(1)

        def forward(self, t):
            if t.shape[-1] != self.norm.normalized_shape[0]:  # raw 768-d tokens (the exported model)
                # per position: (T, B, D) @ (T, D, k), a batched matmul (no broadcast copy of r_w)
                t = torch.matmul((t - self.r_mean).transpose(0, 1), self.r_w).transpose(0, 1)
            x = self.proj(self.norm(t)) + self.pos
            for blk in self.blocks:
                x = blk(x)
            h = self.out_norm(x[:, 0])
            return {"scene": self.scene(h), "dist": torch.softmax(self.dist(h), -1), "pref": self.pref(h)[:, 0],
                    "aadb": self.aadb(h), "spaq": self.spaq(h), "koniq": self.koniq(h), "portrait": self.portrait(h),
                    "tad": self.tad(h), "light": self.light(h), "eyes": self.eyes(h)[:, 0]}

    return Judge()


# ------------------------------------------------------------------ training

def emd(p, q):
    import torch
    return torch.sqrt(torch.mean((torch.cumsum(p, -1) - torch.cumsum(q, -1)) ** 2, -1) + 1e-8)


def predict(model, src, rows, batch=1024):
    import torch
    outs = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            o = model(torch.from_numpy(src.tokens(rows[i:i + batch])))
            for k, v in o.items():
                outs.setdefault(k, []).append(v.numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def evaluate(model, S, L, norms, split, old=None):
    """Per-head metrics on `split` (old: dict source -> predictions of the old heads)."""
    rep = {}
    for name, src in S.items():
        rows = np.flatnonzero(L[name]["split"] == split)
        if not len(rows):
            continue
        P = predict(model, src, rows)
        lab = L[name]
        r = {}
        if "dist" in lab:
            mu = (lab["dist"][rows] * BINS).sum(1)
            score = (P["dist"] * BINS).sum(1)
            r["ava_srcc"] = round(spearman(score, mu), 4)
            r["ava_plcc"] = round(float(np.corrcoef(score, mu)[0, 1]), 4)
            r["ava_binary_acc"] = round(float(((score > 5) == (mu > 5)).mean()), 4)
            rng = np.random.default_rng(0)
            pairs = rng.integers(0, len(rows), (20000, 2))
            pairs = pairs[np.abs(mu[pairs[:, 0]] - mu[pairs[:, 1]]) >= 0.5]
            r["ava_pair_acc_pref"] = round(float(((P["pref"][pairs[:, 0]] > P["pref"][pairs[:, 1]]) ==
                                                  (mu[pairs[:, 0]] > mu[pairs[:, 1]])).mean()), 4)
            if old is not None and name in old:
                o = old[name]
                os_ = (o["dist"][rows] * BINS).sum(1)
                r["old_ava_srcc"] = round(spearman(os_, mu), 4)
                r["old_ava_pair_acc_pref"] = round(float(((o["pref"][rows][pairs[:, 0]] > o["pref"][rows][pairs[:, 1]]) ==
                                                          (mu[pairs[:, 0]] > mu[pairs[:, 1]])).mean()), 4)
        for k, cols in (("aadb", AADB_ATTRS), ("spaq", SPAQ_ATTRS), ("koniq", ["mos"]), ("portrait", ["tad_portrait"]),
                        ("tad", ["tad_score"])):
            if k not in lab:
                continue
            Y = lab[k][rows]
            for j, cname in enumerate(cols):
                m = ~np.isnan(Y[:, j])
                if m.sum() > 10:
                    r[f"{k}_{cname}_srcc"] = round(spearman(P[k][m, j], Y[m, j]), 4)
                    if old is not None and name in old and k in old[name]:
                        r[f"old_{k}_{cname}_srcc"] = round(spearman(old[name][k][rows][m, j], Y[m, j]), 4)
        if "scene_idx" in lab:
            truth = lab["scene_idx"][rows]
            pred = P["scene"].argmax(1)
            present = sorted(set(truth))
            r["scene_acc"] = round(float((pred == truth).mean()), 4)
            r["scene_macro_recall"] = round(float(np.mean([(pred[truth == c] == c).mean() for c in present])), 4)
            if old is not None and name in old:
                op = old[name]["scene"].argmax(1)[rows]
                r["old_scene_acc"] = round(float((op == truth).mean()), 4)
                r["old_scene_macro_recall"] = round(float(np.mean([(op[truth == c] == c).mean() for c in present])), 4)
        if "light" in lab:
            y = lab["light"][rows]
            m = y >= 0
            if m.any():
                r["light_acc"] = round(float((P["light"][m].argmax(1) == y[m]).mean()), 4)
                if old is not None and name in old:
                    r["old_light_acc"] = round(float((old[name]["light"][rows][m].argmax(1) == y[m]).mean()), 4)
        if "eyes" in lab:
            y = lab["eyes"][rows]
            r["eyes_acc"] = round(float(((P["eyes"] > 0) == (y > 0.5)).mean()), 4)
        rep[name] = r
    return rep


def selection_score(rep):
    keys = ["ava_srcc", "aadb_score_srcc", "koniq_mos_srcc", "spaq_MOS_srcc", "portrait_tad_portrait_srcc",
            "scene_macro_recall", "light_acc", "tad_tad_score_srcc"]
    vals = [r[k] for r in rep.values() for k in keys if k in r]
    if any("ava_srcc" in r for r in rep.values()):  # aesthetics is what this is for: count it twice
        vals += [r["ava_srcc"] for r in rep.values() if "ava_srcc" in r]
    return float(np.mean(vals)) if vals else 0.0


def pearson_loss(a, b):
    """1 - Pearson correlation over the batch (pushes the ranking the metrics score)."""
    import torch
    a = a - a.mean()
    b = b - b.mean()
    return 1 - (a * b).sum() / (torch.sqrt((a * a).sum() * (b * b).sum()) + 1e-6)


def train(S, L, reducer, epochs=8, steps_per_epoch=600, batch=384, lr=4e-4, seed=0, log=print, width=256, layers=2,
          ckpt=None, corr=0.0, ema_decay=0.0):
    """corr: weight of the batch correlation losses (AVA score and every z head);
    ema_decay: keep an exponential moving average of the weights and select / return it;
    ckpt: file written after every epoch, and resumed from when it exists."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    # standardise the regression targets on their training rows
    norms = {}
    for k in REG:
        ys = [L[n][k][L[n]["split"] == "train"] for n in S if k in L[n]]
        if ys:
            y = np.concatenate(ys)
            norms[k] = (np.nanmean(y, 0).tolist(), (np.nanstd(y, 0) + 1e-6).tolist())
    train_rows = {n: np.flatnonzero(L[n]["split"] == "train") for n in S}
    ava_mu = [(L[n]["dist"][train_rows[n]] * BINS).sum(1) for n in S if "dist" in L[n]]
    if ava_mu:  # for the exported aesthetic z (score - mu) / sd
        m = np.concatenate(ava_mu)
        norms["ava"] = (float(m.mean()), float(m.std()))
    sizes = np.array([len(train_rows[n]) for n in S], np.float64)
    share = np.sqrt(sizes) / np.sqrt(sizes).sum()
    quota = {n: max(8, int(round(batch * s))) for n, s in zip(S, share)}
    log(f"  batch quotas {quota}")
    light_counts = np.bincount(np.concatenate([L[n]["light"][train_rows[n]] for n in S if "light" in L[n]]
                                              + [np.array([], int)]).clip(0), minlength=len(LIGHT_CLASSES))
    light_w = torch.tensor(1 / np.sqrt(np.maximum(light_counts, 1)), dtype=torch.float32)
    light_w = light_w / light_w.mean()
    model = build_judge(dim=reducer.k, width=width, layers=layers)
    model.r_mean.copy_(torch.from_numpy(reducer.mean))
    model.r_w.copy_(torch.from_numpy(reducer.W))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.08)
    best, state, history = -9.0, None, []
    import copy
    ema = copy.deepcopy(model).eval() if ema_decay else None
    start_ep = 0
    if ckpt is not None and Path(ckpt).exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        if ema is not None:
            ema.load_state_dict(c["ema"])
        rng.bit_generator.state = c["rng"]
        torch.set_rng_state(c["torch_rng"])
        best, state, history, start_ep = c["best"], c["state"], c["history"], c["epoch"] + 1
        log(f"  resumed after epoch {c['epoch']} (best {best:.4f})")
    t0 = time.time()
    for ep in range(start_ep, epochs):
        model.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            loss = 0.0
            picks = {n: rng.choice(train_rows[n], quota[n]) for n in S}
            x = torch.from_numpy(np.concatenate([S[n].tokens(picks[n]) for n in S]))
            x = x + 0.03 * torch.randn_like(x)
            keep = (torch.rand(x.shape[0], x.shape[1], 1) > 0.1).float()
            keep[:, 0] = 1.0
            out = model(x * keep)  # one pass for the whole mixed batch
            start = 0
            for n in S:
                rows = picks[n]
                o = {k: v[start:start + len(rows)] for k, v in out.items()}
                start += len(rows)
                lab = L[n]
                if "scene" in lab:
                    loss = loss + F.cross_entropy(o["scene"], torch.from_numpy(lab["scene"][rows]))
                if "dist" in lab:
                    d = lab["dist"][rows].astype(np.float64)
                    mu = (d * BINS).sum(1)
                    sd = np.sqrt((d * (BINS - mu[:, None]) ** 2).sum(1))
                    nv = lab["votes"][rows]
                    loss = loss + 4.0 * emd(o["dist"], torch.from_numpy(lab["dist"][rows])).mean()
                    j = rng.permutation(len(rows))
                    p = crowd_preference(mu, mu[j], sd, sd[j], nv, nv[j])
                    logit = o["pref"] - o["pref"][torch.from_numpy(j)]
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(logit, torch.from_numpy(p.astype(np.float32)))
                    if corr:
                        score = (o["dist"] * torch.from_numpy(BINS.astype(np.float32))).sum(-1)
                        loss = loss + corr * pearson_loss(score, torch.from_numpy(mu.astype(np.float32)))
                for k in REG:
                    if k in lab:
                        y = (lab[k][rows] - np.array(norms[k][0], np.float32)) / np.array(norms[k][1], np.float32)
                        m = ~np.isnan(y)
                        if m.any():
                            yt = torch.from_numpy(np.nan_to_num(y))
                            mt = torch.from_numpy(m.astype(np.float32))
                            loss = loss + (F.smooth_l1_loss(o[k], yt, reduction="none") * mt).sum() / mt.sum()
                            if corr:
                                for c_ in range(y.shape[1]):
                                    mc = m[:, c_]
                                    if mc.sum() > 8:
                                        sel_ = torch.from_numpy(mc)
                                        loss = loss + 0.3 * corr * pearson_loss(o[k][sel_, c_], yt[sel_, c_])
                if "light" in lab:
                    y = lab["light"][rows]
                    m = y >= 0
                    if m.any():
                        loss = loss + 0.5 * F.cross_entropy(o["light"][torch.from_numpy(m)], torch.from_numpy(y[m]),
                                                            weight=light_w, label_smoothing=0.05)
                if "eyes" in lab:
                    loss = loss + F.binary_cross_entropy_with_logits(o["eyes"], torch.from_numpy(lab["eyes"][rows]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(ema_decay).add_(pm.detach(), alpha=1 - ema_decay)
            tot += float(loss.detach())
        judged = ema if ema is not None else model
        rep = evaluate(judged, S, L, norms, "val")
        sel = selection_score(rep)
        flat = {f"{n}.{k}": v for n, r in rep.items() for k, v in r.items() if not k.startswith("old_")}
        history.append({"epoch": ep, "loss": round(tot / steps_per_epoch, 4), "val_selection": round(sel, 4), **flat})
        log(f"  epoch {ep} loss {tot / steps_per_epoch:.3f} val {sel:.4f} {json.dumps(flat)} ({time.time() - t0:.0f} s)")
        if sel > best:
            best, state = sel, {k: v.clone() for k, v in judged.state_dict().items()}
        if ckpt is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "ema": ema.state_dict() if ema is not None else None, "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "best": best, "state": state, "history": history,
                        "epoch": ep}, str(ckpt) + ".tmp")
            Path(str(ckpt) + ".tmp").replace(ckpt)
    model.load_state_dict(state)
    model.eval()
    return model, norms, history


# ------------------------------------------------------------------ the old heads, for comparison

def old_predictions(heads: Path, S):
    import torch
    from hf.export_vision import build as build_vision
    m, ck = build_vision(heads)
    out = {}
    with torch.no_grad():
        for n, src in S.items():
            res = {k: [] for k in ("scene", "dist", "pref", "aadb", "spaq", "koniq", "portrait", "light")}
            for i in range(0, src.n, 2048):
                f = torch.from_numpy(src.cls(np.arange(i, min(src.n, i + 2048))))
                res["scene"].append(m.scene(f).numpy())
                dist, pref = m.aesthetic(f)
                res["dist"].append(dist.numpy())
                res["pref"].append(pref.numpy())
                res["aadb"].append(m.aadb(f).numpy())
                res["spaq"].append(m.spaq(f).numpy())
                res["koniq"].append(m.koniq(f).numpy())
                res["portrait"].append(m.portrait(f).numpy())
                res["light"].append(m.light_class(f).numpy())
            out[n] = {k: np.concatenate(v) for k, v in res.items()}
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", default=["ava", "tadall", "aadb", "koniq", "spaq", "scene", "eyes"])
    ap.add_argument("--old-heads", type=Path, default=Path(__file__).resolve().parents[1] / "models/heads/vision_heads.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca", type=int, default=384, help="dimensions kept per token")
    ap.add_argument("--corr", type=float, default=0.0, help="weight of the batch correlation losses")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args(argv)
    import torch
    S = load_sources(args.judge, args.sources)
    L = {n: labels(s) for n, s in S.items()}
    t0 = time.time()
    reducer, kept = Reducer.fit(S, L, k=args.pca)
    print(f"PCA {args.pca}: variance kept per token {np.round(kept, 3).tolist()} ({time.time() - t0:.0f} s)", flush=True)
    for s_ in S.values():
        s_.reduce(reducer)
    print(f"tokens in RAM ({time.time() - t0:.0f} s)", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model, norms, history = train(S, L, reducer, args.epochs, args.steps, seed=args.seed, width=args.width,
                                  layers=args.layers, ckpt=args.out / "resume.pt", corr=args.corr,
                                  ema_decay=args.ema, lr=args.lr)
    old = old_predictions(args.old_heads, S) if args.old_heads.exists() else None
    rep = {"test": evaluate(model, S, L, norms, "test", old), "val": evaluate(model, S, L, norms, "val", old),
           "photos": {n: {s: int((L[n]["split"] == s).sum()) for s in ("train", "val", "test")} for n in S},
           "history": history}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "norms": norms, "width": args.width, "layers": args.layers, "tokens": 20,
                "dim": reducer.k, "sources": list(S),
                "pca_variance_kept": kept,
                "levels": [4, 6, 8, 10, 12], "scene_classes": SCENE_CLASSES, "light_classes": LIGHT_CLASSES,
                "aadb_attrs": AADB_ATTRS, "spaq_attrs": SPAQ_ATTRS}, args.out / "judge_head.pt")
    (args.out / "judge_metrics.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["test"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
