#!/usr/bin/env python3
"""Train the scene and aesthetic heads on frozen features (CPU, minutes).

    python -m hf.train_heads scene     --feats feats/scene.npz     --out runs/scene_head
    python -m hf.train_heads aesthetic --feats feats/aesthetic.npz --out runs/aesthetic_head \
        --ava /data/luma-hf/ava

Scene: LayerNorm + linear probe, soft-target cross-entropy, sqrt-inverse class
weights; model selected by macro recall on the validation split.

Aesthetic: shared MLP with two heads, trained jointly:
  * distribution head, EMD (r=2) to the AVA vote histogram (expert crowd);
  * preference head, Bradley-Terry on image pairs whose target is the
    probability that the crowd prefers A over B, Phi(dmean / se), from the
    vote counts. Pairs the votes cannot separate get little weight.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from luma_train.losses import emd_torch  # noqa: E402
from luma_train.taxonomy import CLASS_INDEX, CONFUSABLE_PAIRS, SCENE_CLASSES  # noqa: E402


def torch_setup(seed: int):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch


# ------------------------------------------------------------------ scene

def scene_head(dim: int):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, len(SCENE_CLASSES)))


def scene_metrics(probs: np.ndarray, truth: np.ndarray, present: list[int]) -> dict:
    pred = probs.argmax(1)
    recall = {}
    for c in present:
        m = truth == c
        if m.any():
            recall[SCENE_CLASSES[c]] = float((pred[m] == c).mean())
    confusion = {}
    for a, b in CONFUSABLE_PAIRS:
        ia, ib = CLASS_INDEX[a], CLASS_INDEX[b]
        n = (truth == ia).sum() + (truth == ib).sum()
        if n:
            wrong = ((truth == ia) & (pred == ib)).sum() + ((truth == ib) & (pred == ia)).sum()
            confusion[f"{a}<->{b}"] = float(wrong / n)
    return {"accuracy": float((pred == truth).mean()),
            "macro_recall": float(np.mean(list(recall.values()))) if recall else 0.0,
            "recall": recall, "confusable_pairs": confusion}


def train_scene(feats: Path, out: Path, epochs: int, seed: int) -> dict:
    torch = torch_setup(seed)
    d = np.load(feats)
    X = torch.from_numpy(d["feats"].astype(np.float32))
    Y = torch.from_numpy(d["targets"])
    truth = d["targets"].argmax(1)
    splits = d["splits"]
    tr, va, te = (np.where(splits == s)[0] for s in ("train", "val", "test"))
    present = sorted(set(truth.tolist()))
    counts = np.bincount(truth[tr], minlength=len(SCENE_CLASSES)).astype(np.float64)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    w = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)

    head = scene_head(X.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, history = -1.0, None, []
    tr_t = torch.from_numpy(tr)
    for epoch in range(epochs):
        head.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            logits = head(X[idx])
            logp = torch.log_softmax(logits, 1)
            per = -(Y[idx] * logp).sum(1)
            sample_w = (Y[idx] * w).sum(1)
            loss = (per * sample_w).sum() / sample_w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            pv = torch.softmax(head(X[va]), 1).numpy()
        m = scene_metrics(pv, truth[va], present)
        history.append({"epoch": epoch + 1, "val_macro_recall": m["macro_recall"], "val_acc": m["accuracy"]})
        if m["macro_recall"] > best:
            best, best_state = m["macro_recall"], {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        val = scene_metrics(torch.softmax(head(X[va]), 1).numpy(), truth[va], present)
        test = scene_metrics(torch.softmax(head(X[te]), 1).numpy(), truth[te], present)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "dim": X.shape[1], "backbone": str(d["backbone"]),
                "classes": list(SCENE_CLASSES)}, out / "head.pt")
    report = {"backbone": str(d["backbone"]), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
              "classes_without_data": [c for i, c in enumerate(SCENE_CLASSES) if i not in present],
              "val": val, "test": test, "history": history[-5:]}
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return report


# ------------------------------------------------------------------ aesthetic

class AestheticHead:
    """Factory so export can rebuild the same module."""

    @staticmethod
    def build(dim: int):
        import torch
        import torch.nn as nn

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.2))
                self.dist = nn.Linear(512, 10)
                self.pref = nn.Linear(512, 1)

            def forward(self, f):
                h = self.trunk(f)
                return torch.softmax(self.dist(h), -1), self.pref(h).squeeze(-1)

        return Head()


def crowd_preference(mu_a, mu_b, sd_a, sd_b, n_a, n_b):
    """P(crowd mean of A > crowd mean of B) under a normal approximation."""
    se = np.sqrt(sd_a ** 2 / n_a + sd_b ** 2 / n_b) + 1e-6
    z = (mu_a - mu_b) / se
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def vote_totals(ava: Path, keys: np.ndarray) -> np.ndarray:
    import pyarrow.parquet as pq
    totals = {}
    for f in sorted(ava.rglob("*.parquet")):
        t = pq.read_table(f, columns=["image_id", "total_votes"])
        totals.update(zip(map(str, t.column("image_id").to_pylist()), t.column("total_votes").to_pylist()))
    return np.array([totals.get(k, 50) for k in keys], dtype=np.float64)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def train_aesthetic(feats: Path, out: Path, ava: Path | None, epochs: int, seed: int,
                    pair_weight: float) -> dict:
    torch = torch_setup(seed)
    d = np.load(feats)
    X = torch.from_numpy(d["feats"].astype(np.float32))
    D = d["dists"].astype(np.float64)
    bins = np.arange(1, 11, dtype=np.float64)
    mu = D @ bins
    sd = np.sqrt(np.maximum(D @ bins ** 2 - mu ** 2, 1e-6))
    n = vote_totals(ava, d["keys"]) if ava else np.full(len(mu), 200.0)
    splits = d["splits"]
    tr, va = np.where(splits == "train")[0], np.where(splits != "train")[0]
    Dt = torch.from_numpy(D.astype(np.float32))
    rng = np.random.default_rng(seed)

    head = AestheticHead.build(X.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Fixed validation pairs: crowd-separable (|dmean| >= 0.5).
    va_pairs = rng.integers(0, len(va), size=(20000, 2))
    va_pairs = va_pairs[np.abs(mu[va][va_pairs[:, 0]] - mu[va][va_pairs[:, 1]]) >= 0.5]

    def evaluate():
        head.eval()
        with torch.no_grad():
            dist, pref = head(X[va])
        dist, pref = dist.numpy().astype(np.float64), pref.numpy()
        score = dist @ bins
        a, b = va_pairs[:, 0], va_pairs[:, 1]
        truth = mu[va][a] > mu[va][b]
        return {"srcc": spearman(score, mu[va]), "plcc": float(np.corrcoef(score, mu[va])[0, 1]),
                "emd": float(np.mean(np.sqrt(np.mean((np.cumsum(dist, 1) - np.cumsum(D[va], 1)) ** 2, 1)))),
                "pair_acc_pref": float(np.mean((pref[a] > pref[b]) == truth)),
                "pair_acc_score": float(np.mean((score[a] > score[b]) == truth)),
                "val_pairs": int(len(va_pairs))}

    best, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        head.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            dist, pref = head(X[idx])
            loss = emd_torch(dist, Dt[idx]).mean()
            # Random pairs inside the batch with soft crowd-preference targets.
            j = rng.permutation(len(idx))
            p = crowd_preference(mu[idx], mu[idx][j], sd[idx], sd[idx][j], n[idx], n[idx][j])
            target = torch.from_numpy(p.astype(np.float32))
            weight = torch.from_numpy((np.abs(p - 0.5) * 2).astype(np.float32))
            logit = pref - pref[torch.from_numpy(j)]
            bt = torch.nn.functional.binary_cross_entropy_with_logits(logit, target, weight=weight)
            loss = loss + pair_weight * bt
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        m = evaluate()
        history.append({"epoch": epoch + 1, **m})
        if m["srcc"] + m["pair_acc_pref"] > best:
            best = m["srcc"] + m["pair_acc_pref"]
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    final = evaluate()
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "dim": X.shape[1], "backbone": str(d["backbone"])}, out / "head.pt")
    report = {"backbone": str(d["backbone"]), "n_train": len(tr), "n_val": len(va), "val_metrics": final,
              "history": history[-5:]}
    (out / "metrics.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["scene", "aesthetic"])
    ap.add_argument("--feats", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ava", type=Path, help="AVA parquet dir, for vote totals")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--pair-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.task == "scene":
        report = train_scene(args.feats, args.out, args.epochs, args.seed)
    else:
        report = train_aesthetic(args.feats, args.out, args.ava, args.epochs, args.seed, args.pair_weight)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
