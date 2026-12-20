#!/usr/bin/env python3
"""Train the aesthetic model used for best-shot selection, crop review and
"taste" scoring (replaces sole reliance on VNCalculateImageAestheticsScoresRequest).

Two heads on one backbone, trained jointly:
  * distribution head — 10-bin score distribution, EMD loss, from professional
    and curated ratings (expert panels, licensed pro portfolios, AVA-style data);
  * preference head — scalar logit, Bradley–Terry loss on human A/B choices
    (e.g. which frame of a burst people keep), weighted by annotator agreement.

Example:
  python -m aesthetic.train_aesthetic --ratings data/ratings.jsonl \
      --pairs data/pairs.jsonl --root data/images --out runs/aesthetic
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

import timm

from luma_train.data import read_jsonl, resample_dist, split_of
from luma_train.losses import agreement_weight, bradley_terry_torch, cosine_lr, emd_torch, kendall_tau

IMAGE_SIZE = 384   # aesthetics need more resolution than scene recognition


def transform(train: bool):
    # No random crops: cropping changes composition, which is what we score.
    # Pad-resize keeps the full frame at a fixed input size.
    ops = [T.Resize(IMAGE_SIZE, max_size=IMAGE_SIZE + 1), T.CenterCrop(IMAGE_SIZE)]
    if train:
        ops += [T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.05, contrast=0.05)]
    return T.Compose([*ops, T.ToImage(), T.ToDtype(torch.float32, scale=True)])


class AestheticNet(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        cfg = self.net.pretrained_cfg or {}
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
        d = self.net.num_features
        self.dist = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 10))
        self.pref = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 1))

    def forward(self, x):
        f = self.net((x - self.mean) / self.std)
        dist = torch.softmax(self.dist(f), dim=-1)
        bins = torch.arange(1, 11, device=x.device, dtype=dist.dtype)
        score = (dist * bins).sum(-1, keepdim=True)
        return dist, score, self.pref(f)


class Ratings(Dataset):
    def __init__(self, rows, root, train):
        self.rows, self.root, self.tf = rows, Path(root), transform(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        return self.tf(img), torch.tensor(resample_dist(r["dist"]), dtype=torch.float32)


class Pairs(Dataset):
    def __init__(self, rows, root, train):
        self.rows, self.root, self.tf = rows, Path(root), transform(train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        w = agreement_weight(int(r.get("votes_for", 1)), int(r.get("votes", 1)))
        a = self.tf(Image.open(self.root / r["winner"]).convert("RGB"))
        b = self.tf(Image.open(self.root / r["loser"]).convert("RGB"))
        return a, b, torch.tensor(w, dtype=torch.float32)


def split(rows, key):
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out[split_of(key(r))].append(r)
    return out


@torch.no_grad()
def evaluate(model, ratings_loader, pairs_loader, device):
    model.eval()
    pred, ref = [], []
    for x, d in ratings_loader:
        _, s, _ = model(x.to(device))
        pred += s.squeeze(-1).cpu().tolist()
        bins = torch.arange(1, 11, dtype=d.dtype)
        ref += (d * bins).sum(-1).tolist()
    correct = total = 0
    for a, b, w in pairs_loader:
        _, _, pa = model(a.to(device))
        _, _, pb = model(b.to(device))
        keep = w > 0
        correct += ((pa > pb).squeeze(-1).cpu() & keep).sum().item()
        total += keep.sum().item()
    tau = kendall_tau(pred[:2000], ref[:2000])
    return {"rating_kendall_tau": tau, "pair_accuracy": correct / max(1, total)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--backbone", default="convnext_tiny.fb_in22k_ft_in1k_384")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--out", default="runs/aesthetic")
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    ratings = split(list(read_jsonl(args.ratings)), lambda r: r.get("group") or r["path"])
    pairs = split(list(read_jsonl(args.pairs)), lambda r: r.get("group") or r["winner"])
    rl = DataLoader(Ratings(ratings["train"], args.root, True), batch_size=args.batch, shuffle=True,
                    num_workers=8, drop_last=True)
    pl = DataLoader(Pairs(pairs["train"], args.root, True), batch_size=args.batch // 2, shuffle=True,
                    num_workers=8, drop_last=True)
    rv = DataLoader(Ratings(ratings["val"], args.root, False), batch_size=args.batch, num_workers=8)
    pv = DataLoader(Pairs(pairs["val"], args.root, False), batch_size=args.batch // 2, num_workers=8)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AestheticNet(args.backbone).to(device)
    # Lower LR for the pretrained trunk, higher for the new heads.
    opt = torch.optim.AdamW([
        {"params": model.net.parameters(), "lr": args.lr * 0.1},
        {"params": itertools.chain(model.dist.parameters(), model.pref.parameters()), "lr": args.lr},
    ], weight_decay=0.05)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = max(len(rl), len(pl))
    total, step, best = args.epochs * steps_per_epoch, 0, -1.0

    for epoch in range(args.epochs):
        model.train()
        r_iter, p_iter = itertools.cycle(rl), itertools.cycle(pl)
        for _ in range(steps_per_epoch):
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = cosine_lr(step, total, base, warmup=steps_per_epoch // 2)
            x, d = next(r_iter)
            dist, _, _ = model(x.to(device))
            loss = emd_torch(dist, d.to(device))
            a, b, w = next(p_iter)
            _, _, sa = model(a.to(device))
            _, _, sb = model(b.to(device))
            loss = loss + args.pair_weight * bradley_terry_torch(sa.squeeze(-1), sb.squeeze(-1), w.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        m = evaluate(model, rv, pv, device)
        print(json.dumps({"epoch": epoch, **m}))
        target = m["pair_accuracy"] + 0.5 * m["rating_kendall_tau"]
        if target > best:
            best = target
            torch.save({"model": model.state_dict(), "backbone": args.backbone, "metrics": m}, out / "best.pt")


if __name__ == "__main__":
    main()
