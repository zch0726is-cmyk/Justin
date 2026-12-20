#!/usr/bin/env python3
"""Train the LumaVision heads on shared CLIP features (CPU, minutes).

    python -m hf.train_vision --feats /data/feats --out runs/vision \
        [--aesthetic runs/aesthetic_head/head.pt]

One frozen backbone (vit_base_patch32_clip_224.openai, letterboxed 224 x 224)
feeds six small heads; every head is trained on its own human-labelled data
(see hf/vision_feats.py) and selected on its validation split, then scored
once on the test split:

  scene        LayerNorm + linear, 18 Luma scene classes (Places365 etc. as
               before, plus TAD66K "sunset" for the class that had no data)
  aesthetic    the AVA distribution + preference head (hf/train_heads.py),
               reused: it was trained on exactly these features
  composition  AADB composition attributes and overall score (regression) and
               a GAIC crop head (pairwise ranking of crops of the same photo)
  lighting     AADB "light", SPAQ MOS / brightness / colourfulness / contrast /
               noisiness / sharpness, KonIQ technical quality (regression) and
               six lighting conditions from TAD66K themes + SPAQ night tags
  portrait     TAD66K portrait / people / family aesthetics (regression) and
               open / closed eyes on face crops (classification)

Regression targets are standardised with the training split's mean and std,
so the heads output z-scores; the app fuses z-scores (LumaFix).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf.train_heads import scene_head, scene_metrics, spearman  # noqa: E402
from hf.vision_feats import AADB_ATTRS, LIGHT_CLASSES, SPAQ_ATTRS  # noqa: E402
from luma_train.taxonomy import CLASS_INDEX, SCENE_CLASSES, soft_target  # noqa: E402

COMPOSITION_ATTRS = ["RuleOfThirds", "BalacingElements", "Symmetry", "Repetition", "Object", "DoF"]


def torch_setup(seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    return torch


def mlp(dim, out, hidden=256, drop=0.2):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, out))


def load(feats: Path, name: str) -> dict:
    d = np.load(feats / f"clip_{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def idx(split, *names):
    return [np.where(np.isin(split, n if isinstance(n, (list, tuple)) else [n]))[0] for n in names]


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ generic regression

def fit_regression(X, Y, mask, tr, va, epochs=80, lr=1e-3, wd=1e-2, seed=0, extra_loss=None):
    """Y: n x k standardised targets, mask: n x k (1 = label present).
    Returns the best head by mean validation SRCC over outputs."""
    torch = torch_setup(seed)
    Xt = torch.from_numpy(X.astype(np.float32))
    Yt = torch.from_numpy(np.nan_to_num(Y).astype(np.float32))
    Mt = torch.from_numpy(mask.astype(np.float32))
    head = mlp(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    best, state = -9.0, None
    for _ in range(epochs):
        head.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            p = head(Xt[b])
            loss = ((p - Yt[b]) ** 2 * Mt[b]).sum() / Mt[b].sum().clamp(min=1)
            if extra_loss is not None:
                loss = loss + extra_loss(head, perm[i:i + 256], p)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xt[va]).numpy()
        s = np.mean([spearman(pv[mask[va, k] > 0, k], Y[va][mask[va, k] > 0, k])
                     for k in range(Y.shape[1]) if (mask[va, k] > 0).sum() > 10])
        if s > best:
            best, state = s, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    return head


def predict(head, X):
    import torch
    with torch.no_grad():
        return head(torch.from_numpy(X.astype(np.float32))).numpy()


def standardise(Y, tr):
    mu = np.nanmean(Y[tr], 0)
    sd = np.nanstd(Y[tr], 0) + 1e-6
    return (Y - mu) / sd, mu, sd


def srcc_table(pred, Y, rows, names):
    out = {}
    for k, n in enumerate(names):
        m = ~np.isnan(Y[rows, k])
        if m.sum() > 10:
            out[n] = {"srcc": round(spearman(pred[rows][m, k], Y[rows][m, k]), 3),
                      "plcc": round(pearson(pred[rows][m, k], Y[rows][m, k]), 3), "n": int(m.sum())}
    return out


# ------------------------------------------------------------------ heads

def train_scene(feats: Path, seed: int):
    torch = torch_setup(seed)
    s = load(feats, "scene")
    t = load(feats, "tad")
    keep = np.array(["sunset" in th.split(",") and not ({"portrait", "people", "family"} & set(th.split(",")))
                     for th in t["themes"]])
    X = np.concatenate([s["feats"], t["feats"][keep]]).astype(np.float32)
    scenes = np.concatenate([s["scene"], np.array(["sunset"] * int(keep.sum()))])
    split = np.concatenate([s["split"], t["split"][keep]])
    Y = np.array([soft_target({c: 1.0}) for c in scenes], np.float32)
    truth = Y.argmax(1)
    tr, va, te = idx(split, "train", "val", "test")
    present = sorted(set(truth.tolist()))
    counts = np.bincount(truth[tr], minlength=len(SCENE_CLASSES)).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    w = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    head = scene_head(X.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-3)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    best, state = -1, None
    for _ in range(epochs):
        head.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            logp = torch.log_softmax(head(Xt[b]), 1)
            sw = (Yt[b] * w).sum(1)
            loss = (-(Yt[b] * logp).sum(1) * sw).sum() / sw.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            m = scene_metrics(torch.softmax(head(Xt[va]), 1).numpy(), truth[va], present)
        if m["macro_recall"] > best:
            best, state = m["macro_recall"], {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        val = scene_metrics(torch.softmax(head(Xt[va]), 1).numpy(), truth[va], present)
        test = scene_metrics(torch.softmax(head(Xt[te]), 1).numpy(), truth[te], present)
    return head, {"n_train": len(tr), "n_val": len(va), "n_test": len(te),
                  "classes_without_data": [c for i, c in enumerate(SCENE_CLASSES) if i not in present],
                  "val": val, "test": test}


def train_composition(feats: Path, seed: int):
    torch = torch_setup(seed)
    a = load(feats, "aadb")
    Ya = np.stack([a[k] for k in AADB_ATTRS], 1).astype(np.float64)
    tr, va, te = idx(a["split"], "train", "val", "test")
    Z, mu, sd = standardise(Ya, tr)
    aadb = fit_regression(a["feats"], Z, ~np.isnan(Z), tr, va, seed=seed)
    pa = predict(aadb, a["feats"])
    report = {"aadb_test": srcc_table(pa, Ya, te, AADB_ATTRS), "aadb_n": [len(tr), len(va), len(te)]}

    g = load(feats, "gaic")
    gt, gv, ge = idx(g["split"], "train", "val", "test")
    ys = g["crop_score"].astype(np.float64)
    Zg, gmu, gsd = standardise(ys[:, None], gt)
    groups = g["group"]
    # Pairwise ranking inside each source photo: the head must order crops of
    # the same picture, which is what the app asks (crop vs. full frame).
    # Group ranges: rows of one photo are contiguous in the feature file.
    starts = np.zeros(len(groups), np.int64)
    ends = np.zeros(len(groups), np.int64)
    i = 0
    while i < len(groups):
        j = i
        while j < len(groups) and groups[j] == groups[i]:
            j += 1
        starts[i:j], ends[i:j] = i, j
        i = j
    rng = np.random.default_rng(seed)
    Yt = torch.from_numpy(Zg[:, 0].astype(np.float32))
    Xg = torch.from_numpy(g["feats"].astype(np.float32))

    def rank_loss(head, rows, p):
        partners = starts[rows] + (rng.random(len(rows)) * (ends[rows] - starts[rows])).astype(np.int64)
        pj = head(Xg[partners])[:, 0]
        diff = Yt[rows] - Yt[partners]
        target = (diff > 0).float()
        weight = (diff.abs() > 0.15).float()
        return 2.0 * torch.nn.functional.binary_cross_entropy_with_logits(
            (p[:, 0] - pj) * 3.0, target, weight=weight)

    crop = fit_regression(g["feats"], Zg, np.ones_like(Zg), gt, gv, seed=seed, extra_loss=rank_loss)
    pc = predict(crop, g["feats"])[:, 0]
    report["gaic_test"] = gaic_metrics(pc, ys, groups, ge)
    report["gaic_val"] = gaic_metrics(pc, ys, groups, gv)
    report["gaic_n"] = [len(gt), len(gv), len(ge)]
    norms = {"aadb_mu": mu.tolist(), "aadb_sd": sd.tolist(), "crop_mu": float(gmu[0]), "crop_sd": float(gsd[0])}
    return aadb, crop, report, norms


def gaic_metrics(pred, y, groups, rows):
    srcc, top5, top1_ratio = [], [], []
    for k in sorted(set(groups[rows])):
        r = rows[groups[rows] == k]
        if len(r) < 4:
            continue
        srcc.append(spearman(pred[r], y[r]))
        order = np.argsort(-y[r])
        best = r[np.argmax(pred[r])]
        top5.append(best in set(r[order[:5]]))
        top1_ratio.append(y[best] / y[r].max())
    return {"images": len(srcc), "mean_srcc": round(float(np.mean(srcc)), 3),
            "pred_best_in_true_top5": round(float(np.mean(top5)), 3),
            "pred_best_score_ratio": round(float(np.mean(top1_ratio)), 3)}


def train_lighting(feats: Path, seed: int):
    torch = torch_setup(seed)
    report, norms = {}, {}
    s = dict(load(feats, "spaq"))
    # SPAQ's ratio802 split is train/val (80/20) with no test part: its 20 % is
    # scored as the test set, and 10 % of train is held out for selection.
    s["split"] = np.where(s["split"] == "val", "test", s["split"])
    Ys = np.stack([s[f"spaq_{k}"] for k in SPAQ_ATTRS], 1).astype(np.float64)
    tr, va, te = idx(s["split"], "train", "val", "test")
    if len(va) == 0:
        va = tr[::10]
        tr = np.setdiff1d(tr, va)
    Z, mu, sd = standardise(Ys, tr)
    spaq = fit_regression(s["feats"], Z, ~np.isnan(Z), tr, va, seed=seed)
    report["spaq_test"] = srcc_table(predict(spaq, s["feats"]), Ys, te, SPAQ_ATTRS)
    report["spaq_n"] = [len(tr), len(va), len(te)]
    norms.update(spaq_mu=mu.tolist(), spaq_sd=sd.tolist())

    k = load(feats, "koniq")
    Yk = k["koniq_mos"][:, None].astype(np.float64)
    tr, va, te = idx(k["split"], "train", "val", "test")
    Z, mu, sd = standardise(Yk, tr)
    koniq = fit_regression(k["feats"], Z, np.ones_like(Z), tr, va, seed=seed)
    report["koniq_test"] = srcc_table(predict(koniq, k["feats"]), Yk, te, ["mos"])
    report["koniq_n"] = [len(tr), len(va), len(te)]
    norms.update(koniq_mu=float(mu[0]), koniq_sd=float(sd[0]))

    # Lighting condition: TAD66K themes (one theme per image) + SPAQ night tags.
    t = load(feats, "tad")
    lab = np.array([LIGHT_CLASSES.index(c) if c in LIGHT_CLASSES else -1 for c in t["light_class"]])
    Xc = [t["feats"][lab >= 0]]
    yc = [lab[lab >= 0]]
    sc = [t["split"][lab >= 0]]
    night = s["night"] > 0.5
    Xc.append(s["feats"][night])
    yc.append(np.full(int(night.sum()), LIGHT_CLASSES.index("night")))
    sc.append(s["split"][night])
    Xc, yc, sc = np.concatenate(Xc).astype(np.float32), np.concatenate(yc), np.concatenate(sc)
    tr, va, te = idx(sc, "train", "val", "test")
    if len(va) == 0:
        va = tr[::10]
        tr = np.setdiff1d(tr, va)
    head = mlp(Xc.shape[1], len(LIGHT_CLASSES))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    counts = np.bincount(yc[tr], minlength=len(LIGHT_CLASSES))
    w = torch.tensor((1 / np.sqrt(np.maximum(counts, 1))) / np.mean(1 / np.sqrt(np.maximum(counts, 1))),
                     dtype=torch.float32)
    Xt, Yt = torch.from_numpy(Xc), torch.from_numpy(yc)
    rng = np.random.default_rng(seed)
    best, state = -1, None
    for _ in range(60):
        head.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            loss = torch.nn.functional.cross_entropy(head(Xt[b]), Yt[b], weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            pv = head(Xt[va]).argmax(1).numpy()
        rec = np.mean([(pv[yc[va] == c] == c).mean() for c in range(len(LIGHT_CLASSES)) if (yc[va] == c).any()])
        if rec > best:
            best, state = rec, {k2: v.clone() for k2, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        pt = head(Xt[te]).argmax(1).numpy()
    report["light_class_test"] = {
        "accuracy": round(float((pt == yc[te]).mean()), 3),
        "recall": {c: round(float((pt[yc[te] == i] == i).mean()), 3)
                   for i, c in enumerate(LIGHT_CLASSES) if (yc[te] == i).any()},
        "n": [len(tr), len(va), len(te)]}
    return spaq, koniq, head, report, norms


def train_portrait(feats: Path, seed: int):
    torch = torch_setup(seed)
    t = load(feats, "tad")
    has = ~np.isnan(t["portrait_score"])
    Xp, yp, sp = t["feats"][has], t["portrait_score"][has][:, None].astype(np.float64), t["split"][has]
    tr, va, te = idx(sp, "train", "val", "test")
    Z, mu, sd = standardise(yp, tr)
    port = fit_regression(Xp, Z, np.ones_like(Z), tr, va, seed=seed)
    report = {"portrait_test": srcc_table(predict(port, Xp), yp, te, ["tad_portrait"]),
              "portrait_n": [len(tr), len(va), len(te)]}

    e = load(feats, "eyes")
    X, y = e["feats"].astype(np.float32), e["eyes_open"].astype(np.float32)
    tr, va, te = idx(e["split"], "train", "val", "test")
    head = mlp(X.shape[1], 1)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    best, state = -1, None
    for _ in range(40):
        head.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Xt[b])[:, 0], Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = float(((head(Xt[va])[:, 0] > 0).float() == Yt[va]).float().mean())
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    with torch.no_grad():
        pt = (head(Xt[te])[:, 0] > 0).float().numpy()
    report["eyes_test"] = {"accuracy": round(float((pt == y[te]).mean()), 4), "n": [len(tr), len(va), len(te)],
                           "note": "AI-generated faces (closed-open-eyes); real photos are harder"}
    return port, head, report, {"portrait_mu": float(mu[0]), "portrait_sd": float(sd[0])}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aesthetic", type=Path, required=True, help="AVA head from hf.train_heads aesthetic")
    ap.add_argument("--only", nargs="*", choices=["scene", "composition", "lighting", "portrait"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "vision_heads.pt"
    ckpt = torch.load(ckpt_path, weights_only=False) if ckpt_path.exists() else {"heads": {}, "norms": {}}
    report_path = args.out / "metrics.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    todo = args.only or ["scene", "composition", "lighting", "portrait"]
    sd = lambda m: {k: v.clone() for k, v in m.state_dict().items()}  # noqa: E731
    if "scene" in todo:
        h, r = train_scene(args.feats, args.seed)
        ckpt["heads"]["scene"] = sd(h)
        report["scene"] = r
        print("scene test macro recall", r["test"]["macro_recall"], flush=True)
    if "composition" in todo:
        aadb, crop, r, n = train_composition(args.feats, args.seed)
        ckpt["heads"].update(aadb=sd(aadb), crop=sd(crop))
        ckpt["norms"].update(n)
        report["composition"] = r
        print("composition", json.dumps(r["gaic_test"]), flush=True)
    if "lighting" in todo:
        spaq, koniq, light, r, n = train_lighting(args.feats, args.seed)
        ckpt["heads"].update(spaq=sd(spaq), koniq=sd(koniq), light_class=sd(light))
        ckpt["norms"].update(n)
        report["lighting"] = r
        print("lighting", json.dumps(r["light_class_test"]), flush=True)
    if "portrait" in todo:
        port, eyes, r, n = train_portrait(args.feats, args.seed)
        ckpt["heads"].update(portrait=sd(port), eyes=sd(eyes))
        ckpt["norms"].update(n)
        report["portrait"] = r
        print("portrait", json.dumps(r), flush=True)
    a = torch.load(args.aesthetic, map_location="cpu", weights_only=False)
    ckpt["heads"]["aesthetic"] = a["state_dict"]
    ava = np.load(args.feats / "aesthetic.npz")
    mu = ava["dists"][ava["splits"] == "train"] @ np.arange(1, 11)
    ckpt["norms"].update(ava_mu=float(mu.mean()), ava_sd=float(mu.std()))
    ckpt.update(dim=768, backbone="vit_base_patch32_clip_224.openai", scene_classes=list(SCENE_CLASSES),
                light_classes=LIGHT_CLASSES, aadb_attrs=AADB_ATTRS, spaq_attrs=SPAQ_ATTRS,
                composition_attrs=COMPOSITION_ATTRS)
    torch.save(ckpt, ckpt_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
