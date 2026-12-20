"""Losses for the aesthetic model, with NumPy reference implementations
(unit-tested without torch) and torch versions used in training.

* EMD loss (Talebi & Milanfar, NIMA 2018) on 10-bin score distributions from
  professional/curated ratings (AVA-style vote histograms, expert panels).
* Bradley–Terry pairwise loss on human preference pairs ("A is better than B"),
  optionally weighted by annotator agreement.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------- NumPy references ----------

def emd_np(p: np.ndarray, q: np.ndarray, r: int = 2) -> float:
    """Earth mover's distance between batches of 1-D distributions (rows sum to 1)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    cdf_diff = np.cumsum(p, axis=-1) - np.cumsum(q, axis=-1)
    per = np.mean(np.abs(cdf_diff) ** r, axis=-1) ** (1.0 / r)
    return float(np.mean(per))


def expected_score_np(dist: np.ndarray) -> np.ndarray:
    """Mean score of 10-bin distributions (bins are scores 1..10)."""
    dist = np.asarray(dist, dtype=np.float64)
    bins = np.arange(1, dist.shape[-1] + 1, dtype=np.float64)
    return (dist * bins).sum(-1)


def bradley_terry_np(s_winner: np.ndarray, s_loser: np.ndarray, weight: np.ndarray | None = None) -> float:
    """-log sigmoid(s_w - s_l), averaged (optionally weighted)."""
    d = np.asarray(s_winner, dtype=np.float64) - np.asarray(s_loser, dtype=np.float64)
    loss = np.logaddexp(0.0, -d)                     # stable -log(sigmoid(d))
    if weight is None:
        return float(loss.mean())
    w = np.asarray(weight, dtype=np.float64)
    return float((loss * w).sum() / max(w.sum(), 1e-12))


def agreement_weight(votes_for_winner: int, total_votes: int, prior: float = 1.0) -> float:
    """Confidence that the majority choice is right, from vote counts
    (Beta(prior, prior) smoothing). 0 for a tie, → 1 for unanimous large panels."""
    if total_votes <= 0:
        return 0.0
    p = (votes_for_winner + prior) / (total_votes + 2 * prior)
    return max(0.0, 2 * p - 1)


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank agreement between predicted and reference scores (no ties handling needed for eval)."""
    n = len(a)
    if n < 2:
        return 0.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else 0.0


# ---------- torch versions ----------

def emd_torch(p, q, r: int = 2):
    import torch
    cdf_diff = torch.cumsum(p, dim=-1) - torch.cumsum(q, dim=-1)
    return (cdf_diff.abs().pow(r).mean(dim=-1) + 1e-12).pow(1.0 / r).mean()


def bradley_terry_torch(s_winner, s_loser, weight=None):
    import torch.nn.functional as F
    loss = F.softplus(-(s_winner - s_loser))
    if weight is None:
        return loss.mean()
    return (loss * weight).sum() / weight.sum().clamp_min(1e-12)


def scene_loss_torch(logits, soft_targets, class_weights=None):
    """Cross-entropy with soft targets (mixed scenes) and optional class weights."""
    import torch
    logp = torch.log_softmax(logits, dim=-1)
    per = -(soft_targets * logp)
    if class_weights is not None:
        per = per * class_weights
    return per.sum(-1).mean()


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
