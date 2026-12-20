#!/usr/bin/env python3
"""Train the on-device scene classifier (replaces 0.12's keyword matching).

Example:
  python -m scene.train_scene --manifest data/scene.jsonl --root data/images \
      --backbone mobilenetv4_conv_medium.e500_r256_in1k --epochs 30 --out runs/scene

Then export: python -m scene.export_scene --checkpoint runs/scene/best.pt --out LumaScene.mlpackage
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

import timm

from luma_train.data import class_balance_weights, load_scene_manifest
from luma_train.losses import cosine_lr, scene_loss_torch
from luma_train.taxonomy import CONFUSABLE_PAIRS, SCENE_CLASSES, CLASS_INDEX

IMAGE_SIZE = 256


def viewfinder_augment(train: bool):
    """Augmentations that mimic what the live viewfinder sees: exposure and
    white-balance drift, sensor noise, slight motion blur, tilt, loose framing."""
    if not train:
        return T.Compose([T.Resize(IMAGE_SIZE + 32), T.CenterCrop(IMAGE_SIZE),
                          T.ToImage(), T.ToDtype(torch.float32, scale=True)])
    return T.Compose([
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.45, 1.0), ratio=(0.6, 1.7)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(10)], p=0.3),
        T.ColorJitter(brightness=0.45, contrast=0.3, saturation=0.3, hue=0.03),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.6))], p=0.2),
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.RandomApply([T.Lambda(lambda x: (x + torch.randn_like(x) * 0.02).clamp(0, 1))], p=0.3),
    ])


class SceneDataset(Dataset):
    def __init__(self, items, root: Path, train: bool):
        self.items, self.root, self.tf = items, root, viewfinder_augment(train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(self.root / it.path).convert("RGB")
        return self.tf(img), torch.tensor(it.target), torch.tensor(it.weight)


class Normalized(nn.Module):
    """Applies the backbone's mean/std inside the model, so training, export and
    the app all feed plain 0...1 RGB (Core ML: ImageType scale=1/255)."""

    def __init__(self, net: nn.Module, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(backbone: str, pretrained: bool = True) -> nn.Module:
    net = timm.create_model(backbone, pretrained=pretrained, num_classes=len(SCENE_CLASSES), drop_rate=0.2)
    cfg = net.pretrained_cfg or {}
    return Normalized(net, cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225)))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = len(SCENE_CLASSES)
    conf = torch.zeros(n, n, dtype=torch.long)
    for x, y, _ in loader:
        pred = model(x.to(device)).argmax(-1).cpu()
        truth = y.argmax(-1)
        for t, p in zip(truth, pred):
            conf[t, p] += 1
    acc = conf.diag().sum().item() / max(1, conf.sum().item())
    recall = (conf.diag().float() / conf.sum(1).clamp_min(1).float()).tolist()
    pairs = {}
    for a, b in CONFUSABLE_PAIRS:
        ia, ib = CLASS_INDEX[a], CLASS_INDEX[b]
        total = conf[ia].sum().item() + conf[ib].sum().item()
        pairs[f"{a}<->{b}"] = (conf[ia, ib].item() + conf[ib, ia].item()) / max(1, total)
    macro = sum(recall) / n
    return {"accuracy": acc, "macro_recall": macro,
            "recall": dict(zip(SCENE_CLASSES, recall)), "confusion_rate": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--backbone", default="mobilenetv4_conv_medium.e500_r256_in1k")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/scene")
    args = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    items = load_scene_manifest(args.manifest)
    train = [i for i in items if i.split == "train"]
    val = [i for i in items if i.split == "val"]
    cw = torch.tensor(class_balance_weights(train))

    # Oversample hard classes (those in confusable pairs) a little.
    hard = {CLASS_INDEX[c] for pair in CONFUSABLE_PAIRS for c in pair}
    sample_w = [it.weight * (1.5 if max(range(len(it.target)), key=it.target.__getitem__) in hard else 1.0)
                for it in train]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(train), replacement=True)
    root = Path(args.root)
    tl = DataLoader(SceneDataset(train, root, True), batch_size=args.batch, sampler=sampler,
                    num_workers=args.workers, pin_memory=True, drop_last=True)
    vl = DataLoader(SceneDataset(val, root, False), batch_size=args.batch, num_workers=args.workers)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    total = args.epochs * len(tl)
    step, best = 0, -1.0
    for epoch in range(args.epochs):
        model.train()
        for x, y, w in tl:
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, args.lr, warmup=len(tl))
            logits = model(x.to(device, non_blocking=True))
            loss = scene_loss_torch(logits, y.to(device), cw.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        metrics = evaluate(model, vl, device)
        print(json.dumps({"epoch": epoch, **{k: v for k, v in metrics.items() if k != "recall"}}, ensure_ascii=False))
        # Select on macro recall: rare scenes (snow, document) matter as much as common ones.
        if metrics["macro_recall"] > best:
            best = metrics["macro_recall"]
            torch.save({"model": model.state_dict(), "backbone": args.backbone,
                        "classes": SCENE_CLASSES, "metrics": metrics}, out / "best.pt")
    print("best macro recall", best)


if __name__ == "__main__":
    main()
