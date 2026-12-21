#!/usr/bin/env python3
"""Averages several LumaMotion checkpoints; picks the combination on validation, scores test once.

    python -m hf.ensemble_motion --data /data/luma/motion --models runs/motion_d/motion.pt ... \
        --out models/heads/motion.pt [--compare models/heads/motion.pt]

Each member contributes its point prediction (the most likely trajectory, or for mixture
models the probability-weighted mean of their trajectories); the ensemble's mean is the
average, its variance the average variance plus the members' spread. Every subset of the
members is tried on the validation anchors; the best is saved as one checkpoint that
hf.train_motion's export turns into a single Core ML model (same input / output layout).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hf.train_motion as M  # noqa: E402


def member_outputs(m, ck, X):
    """(mean (n, N_OUT), log-variance (n, N_OUT)) of one member on full-history features X."""
    import torch
    Xh = M.slice_hist(X, ck.get("hist", 16))
    with torch.no_grad():
        x = torch.from_numpy(Xh)
        mu, lv, logit = m.mixture(x)
        if mu.shape[1] == 1:
            return mu[:, 0].numpy(), lv[:, 0].numpy()
        p = torch.softmax(logit, 1)[:, :, None]
        mean = (mu * p).sum(1)
        var = (p * (torch.exp(lv) + (mu - mean[:, None]) ** 2)).sum(1)
        return mean.numpy(), np.log(var.numpy())


def combine(outs):
    means = np.stack([o[0] for o in outs])
    var = np.exp(np.stack([o[1] for o in outs])).mean(0) + means.var(0)
    return means.mean(0), np.log(var)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--anchor-hist", type=int, default=24)
    args = ap.parse_args(argv)
    members = [M.load_checkpoint(p) for p in args.models]
    M.set_hist(max([args.anchor_hist] + [ck.get("hist", 16) for _, ck in members]))
    tracks = M.load(args.data)
    for t in tracks:
        if t["split"] == "train" and zlib.crc32(t["name"].encode()) % 10 == 0:
            t["split"] = "val"
    Xva, Yva, Sva, _ = M.make_samples(tracks, "val", stride=4)
    Xte, Yte, Ste, mte = M.make_samples(tracks, "test", stride=4)
    val = [member_outputs(m, ck, Xva) for m, ck in members]
    test = [member_outputs(m, ck, Xte) for m, ck in members]
    names = [str(p) for p in args.models]
    results = []
    for k in range(1, len(members) + 1):
        for idx in itertools.combinations(range(len(members)), k):
            e = M.errors(combine([val[i] for i in idx])[0], Yva, Sva)
            results.append((float(np.mean(e["centre_err_sizes"])), idx))
    results.sort()
    best = results[0][1]
    rep = {"val_ranking": [{"members": [names[i] for i in idx], "val_mean_centre_err": round(s, 4)} for s, idx in results[:8]],
           "chosen": [names[i] for i in best], "test": {}}
    mean, lv = combine([test[i] for i in best])
    rep["test"]["ensemble"] = M.errors(mean, Yte, Ste)
    for i, n in enumerate(names):
        rep["test"][n] = M.errors(test[i][0], Yte, Ste)
    if args.compare:
        om, ock = M.load_checkpoint(args.compare)
        rep["test"]["previous_LumaMotion"] = M.errors(member_outputs(om, ock, Xte)[0], Yte, Ste)
    M.set_hist(16)
    for name, p in M.baselines(M.slice_hist(Xte, 16)).items():
        rep["test"][name] = M.errors(p, Yte, Ste)
    src = np.array([tracks[i]["src"] for i in mte])
    rep["test_by_source"] = {}
    for s_ in np.unique(src):
        k = src == s_
        r = {"ensemble": M.errors(mean[k], Yte[k], Ste[k]), "n": int(k.sum()),
             "const_velocity_0.2s": M.errors(M.baselines(M.slice_hist(Xte[k], 16))["const_velocity_0.2s"], Yte[k], Ste[k])}
        if args.compare:
            r["previous_LumaMotion"] = M.errors(member_outputs(om, ock, Xte[k])[0], Yte[k], Ste[k])
        rep["test_by_source"][s_] = r
    y = Yte.reshape(-1, len(M.HORIZONS), 3)
    mu = mean.reshape(-1, len(M.HORIZONS), 3)
    v = lv.reshape(-1, len(M.HORIZONS), 3)
    rep["test"]["ensemble"]["inside_1sigma"] = [round(float(x), 3) for x in
                                                (((y[..., :2] - mu[..., :2]) ** 2 / np.exp(v[..., :2])).sum(-1) < 1).mean(0)]
    import torch
    torch.save({"ensemble": [str(names[i]) for i in best],
                "members": [{"state": members[i][0].state_dict(), **{k: v for k, v in members[i][1].items() if k != "state"}}
                            for i in best]}, args.out)
    args.out.with_suffix(".metrics.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v["centre_err_sizes"] for k, v in rep["test"].items()}, indent=1))
    print("chosen:", rep["chosen"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
