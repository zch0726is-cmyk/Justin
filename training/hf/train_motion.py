#!/usr/bin/env python3
"""LumaMotion: where a tracked subject will be in 0.2 / 0.4 / 0.6 / 1.0 s (CPU, minutes).

    python -m hf.train_motion --data /data/luma/motion --out runs/motion
    python -m hf.train_motion --data /data/luma/motion --out runs/motion --export models/LumaMotion.mlpackage

Input (what the app's tracker gives): the subject box over the last ~1 s,
resampled to 15 Hz (16 steps, oldest first), as features relative to the
latest box (so the model is independent of where and how big the subject
is): per step dx, dy (in units of the latest box size s = sqrt(w h)),
log w / w0, log h / h0; then where the latest box is in the frame (x / aspect,
y in 0..1), log s and log(w / h). 68 numbers, built by luma_motion_features
in ipa-patch/LumaFix/LumaPolicy.c (same order).

Output: for each horizon, dx, dy, log(s_t / s0) and their log-variances
(Gaussian, trained with negative log-likelihood), 24 numbers:
mean[h][3] for h = 0.2, 0.4, 0.6, 1.0 s, then logvar[h][3].

Compared on the test tracks with what trackers usually assume: the box
stays where it is, and constant velocity (from the last 0.2 s and the last
0.4 s). Errors are in units of the subject's size (s) and of the image height.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DT = 1 / 15
HIST = 16
HORIZONS = [3, 6, 9, 15]  # steps of DT: 0.2, 0.4, 0.6, 1.0 s
N_IN = HIST * 4 + 4
N_OUT = len(HORIZONS) * 3


def set_hist(h: int):
    """History length in 15 Hz steps (the app builds the same with LUMA_MOTION_HIST)."""
    global HIST, N_IN
    HIST, N_IN = h, h * 4 + 4


def slice_hist(X, h):
    """Features of a longer history -> those of the last h steps (all are relative to the latest box)."""
    hx = (X.shape[1] - 4) // 4
    return np.concatenate([X[:, (hx - h) * 4:hx * 4], X[:, hx * 4:]], 1)


def load(data: Path, sources=("lasot", "dancetrack", "got10k")):
    tracks = []
    for s in sources:
        p = data / f"motion_{s}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        d = {k: z[k] for k in z.files}  # each z[k] decompresses the whole array: read each once
        for i in range(len(d["start"])):
            b = d["boxes"][d["start"][i]:d["start"][i] + d["length"][i]].copy()
            tracks.append({"boxes": b, "fps": float(d["fps"][i]), "aspect": float(d["aspect"][i]),
                           "split": str(d["split"][i]), "name": str(d["name"][i]), "src": s})
    return tracks


def resample(boxes, fps, dt):
    """Linear interpolation of the box series onto a dt grid; NaN where a neighbour is missing."""
    t = np.arange(len(boxes)) / fps
    grid = np.arange(0, t[-1], dt)
    i = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 2)
    a = ((grid - t[i]) * fps)[:, None]
    return boxes[i] * (1 - a) + boxes[i + 1] * a  # NaN propagates


def features(hist, aspect):
    """hist: (HIST, 4) cx, cy, w, h (image-height units), oldest first -> (N_IN,)."""
    cx0, cy0, w0, h0 = hist[-1]
    s0 = np.sqrt(w0 * h0)
    f = np.empty(N_IN, np.float32)
    f[0:HIST * 4:4] = (hist[:, 0] - cx0) / s0
    f[1:HIST * 4:4] = (hist[:, 1] - cy0) / s0
    f[2:HIST * 4:4] = np.log(hist[:, 2] / w0)
    f[3:HIST * 4:4] = np.log(hist[:, 3] / h0)
    f[HIST * 4:] = [cx0 / aspect, cy0, np.log(s0), np.log(w0 / h0)]
    return f


def targets(hist_last, fut):
    cx0, cy0, w0, h0 = hist_last
    s0 = np.sqrt(w0 * h0)
    return np.stack([(fut[:, 0] - cx0) / s0, (fut[:, 1] - cy0) / s0,
                     0.5 * np.log(fut[:, 2] * fut[:, 3] / (w0 * h0))], 1).reshape(-1).astype(np.float32)


def make_samples(tracks, split, stride=3, speed=(1.0,), flip=False, seed=0):
    """Anchors every `stride` grid steps where the whole history and every horizon are visible.
    Vectorised per track (sliding windows), so millions of samples fit in memory."""
    from numpy.lib.stride_tricks import sliding_window_view
    rng = np.random.default_rng(seed)
    hz = np.array(HORIZONS)
    Xs, Ys, Ss, Ms = [], [], [], []
    for ti, tr in enumerate(tracks):
        if tr["split"] != split:
            continue
        aspect = tr["aspect"]
        for sp in speed:
            g = resample(tr["boxes"], tr["fps"] * sp, DT).astype(np.float32)  # sp > 1: the same path, faster
            n = len(g)
            if n < HIST + HORIZONS[-1] + 1:
                continue
            ok = np.isfinite(g).all(1) & (g[:, 2] > 1e-3) & (g[:, 3] > 1e-3)
            k = np.arange(HIST - 1 + int(rng.integers(stride)), n - HORIZONS[-1], stride)
            okw = sliding_window_view(ok, HIST)  # okw[i] = ok[i : i + HIST]
            good = okw[k - HIST + 1].all(1) & ok[k[:, None] + hz].all(1)
            k = k[good]
            if not len(k):
                continue
            hist = sliding_window_view(g, HIST, axis=0)[k - HIST + 1].transpose(0, 2, 1).copy()  # (m, HIST, 4)
            fut = g[k[:, None] + hz]  # (m, H, 4)
            if flip:
                f = rng.random(len(k)) < 0.5
                hist[f, :, 0] = aspect - hist[f, :, 0]
                fut[f, :, 0] = aspect - fut[f, :, 0]
            last = hist[:, -1]  # (m, 4)
            s0 = np.sqrt(last[:, 2] * last[:, 3])
            X = np.empty((len(k), N_IN), np.float32)
            X[:, 0:HIST * 4:4] = (hist[:, :, 0] - last[:, None, 0]) / s0[:, None]
            X[:, 1:HIST * 4:4] = (hist[:, :, 1] - last[:, None, 1]) / s0[:, None]
            X[:, 2:HIST * 4:4] = np.log(hist[:, :, 2] / last[:, None, 2])
            X[:, 3:HIST * 4:4] = np.log(hist[:, :, 3] / last[:, None, 3])
            X[:, HIST * 4] = last[:, 0] / aspect
            X[:, HIST * 4 + 1] = last[:, 1]
            X[:, HIST * 4 + 2] = np.log(s0)
            X[:, HIST * 4 + 3] = np.log(last[:, 2] / last[:, 3])
            Y = np.stack([(fut[:, :, 0] - last[:, None, 0]) / s0[:, None], (fut[:, :, 1] - last[:, None, 1]) / s0[:, None],
                          0.5 * np.log(fut[:, :, 2] * fut[:, :, 3] / (last[:, None, 2] * last[:, None, 3]))], 2)
            Xs.append(X)
            Ys.append(Y.reshape(len(k), -1).astype(np.float32))
            Ss.append(s0.astype(np.float32))
            Ms.append(np.full(len(k), ti))
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ss), np.concatenate(Ms)


def baselines(X):
    """Predicted means (n, N_OUT) of: stay, constant velocity over 0.2 s, over 0.4 s."""
    n = len(X)
    dx = X[:, 0:HIST * 4:4]
    dy = X[:, 1:HIST * 4:4]
    out = {"stay": np.zeros((n, N_OUT), np.float32)}
    for name, k in (("const_velocity_0.2s", 3), ("const_velocity_0.4s", 6)):
        vx = (dx[:, -1] - dx[:, -1 - k]) / k
        vy = (dy[:, -1] - dy[:, -1 - k]) / k
        lw = X[:, 2:HIST * 4:4]
        lh = X[:, 3:HIST * 4:4]
        vs = (0.5 * (lw[:, -1] + lh[:, -1]) - 0.5 * (lw[:, -1 - k] + lh[:, -1 - k])) / k
        p = np.zeros((n, len(HORIZONS), 3), np.float32)
        for j, h in enumerate(HORIZONS):
            p[:, j] = np.stack([vx * h, vy * h, vs * h], 1)
        out[name] = p.reshape(n, -1)
    return out


def errors(pred, Y, S):
    """Mean centre error per horizon, in subject sizes and in % of image height; size error (log)."""
    p = pred.reshape(len(pred), len(HORIZONS), 3)
    y = Y.reshape(len(Y), len(HORIZONS), 3)
    e = np.sqrt(((p[:, :, :2] - y[:, :, :2]) ** 2).sum(-1))
    return {"centre_err_sizes": [round(float(v), 4) for v in e.mean(0)],
            "centre_err_pct_height": [round(float(v), 3) for v in (e * S[:, None]).mean(0) * 100],
            "median_centre_err_sizes": [round(float(v), 4) for v in np.median(e, 0)],
            "size_err_log": [round(float(v), 4) for v in np.abs(p[:, :, 2] - y[:, :, 2]).mean(0)]}


def build_model(hidden=256, blocks=3, modes=1, n_in=None):
    """modes = 1: one Gaussian per output (the first LumaMotion). modes > 1: a mixture of whole
    trajectories (keeps going / stops / turns ...), each with its own probability; the
    forward pass returns the most likely one in the single-Gaussian layout, so the app does
    not change. mixture(x) gives all of them (training, evaluation)."""
    import torch
    import torch.nn as nn
    n_in = n_in or N_IN

    class LumaMotion(nn.Module):
        def __init__(self):
            super().__init__()
            self.modes = modes
            self.inp = nn.Linear(n_in, hidden)
            self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                                       nn.Linear(hidden, hidden)) for _ in range(blocks)])
            self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, modes * 2 * N_OUT + (modes if modes > 1 else 0)))
            self.register_buffer("x_mu", torch.zeros(n_in))
            self.register_buffer("x_sd", torch.ones(n_in))

        def mixture(self, x):
            """-> means (B, K, N_OUT), log-variances (B, K, N_OUT), mode logits (B, K)."""
            h = self.inp((x - self.x_mu) / self.x_sd)
            for b in self.blocks:
                h = h + b(h)
            o = self.out(h)
            K = self.modes
            mu = o[:, :K * N_OUT].reshape(-1, K, N_OUT)
            lv = o[:, K * N_OUT:2 * K * N_OUT].reshape(-1, K, N_OUT).clamp(-8, 6)
            logit = o[:, 2 * K * N_OUT:] if K > 1 else torch.zeros(o.shape[0], 1)
            return mu, lv, logit

        def forward(self, x):  # (B, N_IN) -> (B, 2 * N_OUT): the most likely trajectory, its log-variances
            mu, lv, logit = self.mixture(x)
            if self.modes == 1:
                return torch.cat([mu[:, 0], lv[:, 0]], 1)
            # one-hot of the most likely mode, without gather (exports to Core ML as plain ops)
            w = (logit >= logit.max(1, keepdim=True).values).float()
            w = w / w.sum(1, keepdim=True)
            return torch.cat([(mu * w[:, :, None]).sum(1), (lv * w[:, :, None]).sum(1)], 1)

    return LumaMotion()


def nll(m, x, y):
    """Negative log-likelihood of whole future trajectories under the model's mixture."""
    import torch
    mu, lv, logit = m.mixture(x)
    ll = -0.5 * (lv + (y[:, None] - mu) ** 2 * torch.exp(-lv)).sum(-1)  # (B, K), up to a constant
    return -(torch.logsumexp(torch.log_softmax(logit, 1) + ll, 1)).mean() / N_OUT


def predict_all(m, X, batch=65536):
    """-> most likely trajectory (n, 2 N_OUT), mixture mean (n, N_OUT), best-of-modes oracle input."""
    import torch
    outs, means, mus, ps = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch])
            mu, lv, logit = m.mixture(x)
            p = torch.softmax(logit, 1)
            outs.append(m(x).numpy())
            means.append((mu * p[:, :, None]).sum(1).numpy())
            mus.append(mu.numpy())
            ps.append(p.numpy())
    return np.concatenate(outs), np.concatenate(means), np.concatenate(mus), np.concatenate(ps)


def point_loss(m, x, y):
    """The error the metrics report, minimised directly: Euclidean centre distance per horizon plus
    the size error, on the point prediction (mode 0); its uncertainty is learned by the Gaussian
    NLL around the (detached) point, so the variance does not bend the point."""
    import torch
    mu, lv, _ = m.mixture(x)
    p, lv = mu[:, 0], lv[:, 0]
    P = p.reshape(-1, len(HORIZONS), 3)
    Y = y.reshape(-1, len(HORIZONS), 3)
    dist = torch.sqrt(((P[..., :2] - Y[..., :2]) ** 2).sum(-1) + 1e-6).mean() + (P[..., 2] - Y[..., 2]).abs().mean()
    nll_ = (0.5 * (lv + (y - p.detach()) ** 2 * torch.exp(-lv))).mean()
    return dist + 0.2 * nll_


def train(Xtr, Ytr, Xva, Yva, Sva, epochs=25, seed=0, log=print, hidden=256, blocks=3, modes=1, lr=1e-3,
          point=False):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    m = build_model(hidden, blocks, modes, Xtr.shape[1])
    m.x_mu.copy_(torch.from_numpy(Xtr.mean(0)))
    m.x_sd.copy_(torch.from_numpy(Xtr.std(0) + 1e-3))
    Xt, Yt = torch.from_numpy(Xtr), torch.from_numpy(np.clip(Ytr, -20, 20))
    hist = (Xtr.shape[1] - 4) // 4
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(Xt) // 1024)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    rng = np.random.default_rng(seed)
    best, state = 1e9, None
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm) - 1023, 1024):
            b = torch.from_numpy(perm[i:i + 1024])
            x = Xt[b].clone()
            # tracker jitter: 2 % of the subject size on the history (the latest box is the reference, kept exact)
            noise = 0.02 * torch.randn(len(b), hist, 4)
            noise[:, -1] = 0
            x[:, :hist * 4] += noise.reshape(len(b), -1)
            loss = point_loss(m, x, Yt[b]) if point else nll(m, x, Yt[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        m.eval()
        pv = predict_all(m, Xva)[0][:, :N_OUT]
        err = errors(pv, Yva, Sva)
        score = float(np.mean(err["centre_err_sizes"]))
        log(f"  epoch {ep} loss {float(loss):.4f} val centre err (sizes, most likely trajectory) "
            f"{err['centre_err_sizes']} ({time.time() - t0:.0f} s)")
        if score < best:
            best, state = score, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    return m.eval()


def export(model, out: Path):
    import coremltools as ct
    import torch
    n_in = model.x_mu.shape[0]
    x = torch.zeros(1, n_in)
    prog = torch.export.export(model, (x,)).run_decompositions({})
    ml = ct.convert(prog, inputs=[ct.TensorType(name="history", shape=(1, n_in))],
                    outputs=[ct.TensorType(name="motion")], convert_to="mlprogram",
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT32)
    h = (n_in - 4) // 4
    ml.short_description = (f"LumaMotion: subject box over the last {h / 15:.2f} s (15 Hz) -> its most likely box in "
                            "0.2/0.4/0.6/1.0 s with uncertainty (training/hf/train_motion.py)")
    ml.author = "Luma training/hf"
    ml.user_defined_metadata["layout"] = (f"history[{n_in}]: {h} x (dx, dy, log w/w0, log h/h0) + (x/aspect, y, log s, "
                                          "log w/h); motion[24]: mean[4][3] then logvar[4][3]")
    ml.save(str(out))
    return {"out": str(out)}


def build_ensemble(members):
    """Members (built LumaMotion models, same history) -> one module: the average of their point
    predictions (mixtures contribute their probability-weighted mean), variance = mean variance +
    the members' spread. Same input / output layout as one LumaMotion."""
    import torch
    import torch.nn as nn

    class Ensemble(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList(members)
            self.register_buffer("x_mu", members[0].x_mu.clone())  # input size, for export

        def forward(self, x):
            means, variances = [], []
            for m in self.members:
                mu, lv, logit = m.mixture(x)
                p = torch.softmax(logit, 1).unsqueeze(-1)
                mean = (mu * p).sum(1)
                means.append(mean)
                variances.append((p * (torch.exp(lv) + (mu - mean.unsqueeze(1)) ** 2)).sum(1))
            means = torch.stack(means)
            mean = means.mean(0)
            var = torch.stack(variances).mean(0) + ((means - mean) ** 2).mean(0)
            return torch.cat([mean, torch.log(var)], 1)

    return Ensemble().eval()


def load_checkpoint(path: Path):
    import torch
    ck = torch.load(path, weights_only=False)
    if "ensemble" in ck:
        ms = []
        for c in ck["members"]:
            m = build_model(c.get("hidden", 256), c.get("blocks", 3), c.get("modes", 1), c.get("hist", 16) * 4 + 4)
            m.load_state_dict(c["state"])
            ms.append(m.eval())
        hists = {c.get("hist", 16) for c in ck["members"]}
        assert len(hists) == 1, "ensemble members must share the history length"
        return build_ensemble(ms), {"hist": hists.pop(), "ensemble": ck["ensemble"]}
    m = build_model(ck.get("hidden", 256), ck.get("blocks", 3), ck.get("modes", 1), ck.get("hist", 16) * 4 + 4)
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--hist", type=int, default=16, help="history steps at 15 Hz (16 = 1.07 s)")
    ap.add_argument("--modes", type=int, default=1, help="trajectory modes (1 = a single Gaussian)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--point", action="store_true",
                    help="train the point prediction on the reported error (distance) instead of the NLL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--compare", type=Path, help="an earlier motion.pt, scored on the same test anchors")
    ap.add_argument("--anchor-hist", type=int, default=0,
                    help="build samples needing this much history (so runs with different --hist share anchors)")
    ap.add_argument("--sources", nargs="+", default=["lasot", "dancetrack", "got10k"])
    ap.add_argument("--export", type=Path, help="also export the Core ML model here")
    ap.add_argument("--from-checkpoint", action="store_true", help="export <out>/motion.pt without training")
    args = ap.parse_args(argv)
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    if args.from_checkpoint:
        m, _ = load_checkpoint(args.out / "motion.pt")
        print(json.dumps(export(m, args.export)))
        return 0
    old = load_checkpoint(args.compare) if args.compare else None
    hist_max = max(args.hist, old[1].get("hist", 16) if old else 0, args.anchor_hist)
    set_hist(hist_max)
    tracks = load(args.data, args.sources)
    # validation: 10 % of the training tracks by name (the test tracks are only scored once)
    import zlib
    for t in tracks:
        if t["split"] == "train" and zlib.crc32(t["name"].encode()) % 10 == 0:
            t["split"] = "val"
    t0 = time.time()
    Xtr, Ytr, _, _ = make_samples(tracks, "train", stride=3, speed=(0.75, 1.0, 1.33), flip=True)
    Xva, Yva, Sva, _ = make_samples(tracks, "val", stride=4)
    Xte, Yte, Ste, mte = make_samples(tracks, "test", stride=4)
    # every model sees the same anchors (those with hist_max of history), cut to its own history
    Xtr, Xva, Xte_h = slice_hist(Xtr, args.hist), slice_hist(Xva, args.hist), slice_hist(Xte, args.hist)
    print(f"samples: train {len(Xtr)} val {len(Xva)} test {len(Xte)} ({time.time() - t0:.0f} s)", flush=True)
    set_hist(args.hist)
    if args.point and args.modes != 1:
        raise SystemExit("--point needs --modes 1")
    m = train(Xtr, Ytr, Xva, Yva, Sva, epochs=args.epochs, hidden=args.hidden, blocks=args.blocks, modes=args.modes,
              point=args.point, seed=args.seed)
    o, mean, mus, ps = predict_all(m, Xte_h)
    rep = {"horizons_s": [h * DT for h in HORIZONS], "config": vars(args) | {"data": str(args.data), "out": str(args.out),
           "compare": str(args.compare), "export": str(args.export)},
           "samples": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)}, "test": {}}
    rep["test"]["LumaMotion"] = errors(o[:, :N_OUT], Yte, Ste)
    if args.modes > 1:
        rep["test"]["LumaMotion_mixture_mean"] = errors(mean, Yte, Ste)
        # best of the modes (an oracle: how much the alternatives cover)
        y = Yte.reshape(len(Yte), 1, len(HORIZONS), 3)
        mu = mus.reshape(len(mus), args.modes, len(HORIZONS), 3)
        d = np.sqrt(((mu[..., :2] - y[..., :2]) ** 2).sum(-1)).mean(-1)
        rep["test"]["LumaMotion_best_of_modes_oracle"] = errors(mus[np.arange(len(mus)), d.argmin(1)], Yte, Ste)
        rep["mode_probability_mean"] = [round(float(v), 3) for v in np.sort(ps, 1)[:, ::-1].mean(0)]
    if old:
        om, ock = old
        rep["test"]["previous_LumaMotion"] = errors(predict_all(om, slice_hist(Xte, ock.get("hist", 16)))[0][:, :N_OUT], Yte, Ste)
    set_hist(16)
    for name, p in baselines(slice_hist(Xte, 16)).items():
        rep["test"][name] = errors(p, Yte, Ste)
    src = np.array([tracks[i]["src"] for i in mte])
    rep["test_by_source"] = {}
    for s_ in np.unique(src):
        k = src == s_
        r = {"LumaMotion": errors(o[k, :N_OUT], Yte[k], Ste[k]), "n": int(k.sum()),
             "const_velocity_0.2s": errors(baselines(slice_hist(Xte[k], 16))["const_velocity_0.2s"], Yte[k], Ste[k])}
        if old:
            r["previous_LumaMotion"] = errors(predict_all(om, slice_hist(Xte[k], ock.get("hist", 16)))[0][:, :N_OUT],
                                              Yte[k], Ste[k])
        rep["test_by_source"][s_] = r
    # calibration of the most likely trajectory: share of true centres inside its 1-sigma ellipse
    lv = o[:, N_OUT:].reshape(-1, len(HORIZONS), 3)
    mu1 = o[:, :N_OUT].reshape(-1, len(HORIZONS), 3)
    yy = Yte.reshape(-1, len(HORIZONS), 3)
    z2 = ((yy[:, :, :2] - mu1[:, :, :2]) ** 2 / np.exp(lv[:, :, :2])).sum(-1)
    rep["test"]["LumaMotion"]["inside_1sigma"] = [round(float(v), 3) for v in (z2 < 1).mean(0)]
    torch.save({"state": m.state_dict(), "hist": args.hist, "dt": DT, "horizons": HORIZONS, "hidden": args.hidden,
                "blocks": args.blocks, "modes": args.modes, "point": args.point}, args.out / "motion.pt")
    (args.out / "motion_metrics.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep["test"][k]["centre_err_sizes"] for k in rep["test"]}, indent=1))
    if args.export:
        print(json.dumps(export(m, args.export)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
