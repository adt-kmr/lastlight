"""Train on one event type, tune on 2023 and store predictions. Never prints a test metric."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.nn import functional as F

from .data import load
from .fetch import OUT
from .geometry import AZIMUTHS, STATIONS
from .models import MODELS, PLACEBO, placebo_loss, take, turn

RUNS = OUT / "runs"
NAMES = ["corridor", *(n for n in MODELS if not n.endswith("_m"))]
LAMBDA = 0.5
_cache = {}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fit(name, d, train, valid, seed, epochs=30, patience=5, batch=256, lam=LAMBDA):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MODELS[name]().to(DEVICE)
    slow = name == "ray"
    optim = torch.optim.AdamW(model.parameters(), lr=0.02 if slow else 2e-3, weight_decay=0 if slow else 0.02)
    x, y, az = (torch.as_tensor(d[k], dtype=torch.float32, device=DEVICE) for k in ("x", "y", "az"))
    group = torch.as_tensor(d["station"], device=DEVICE)
    q = torch.ones(len(STATIONS), device=DEVICE) / len(STATIONS)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order) - batch // 2, batch):
            k = torch.as_tensor(order[i : i + batch], device=DEVICE)
            xb, ab, yb = x[k], az[k], y[k]
            if name == "north_aug":
                bins = torch.as_tensor(rng.integers(0, AZIMUTHS, len(k)), device=DEVICE)
                xb, ab = turn(xb, bins), (ab + bins * 360 / AZIMUTHS) % 360
            if name in PLACEBO:
                curve = model.curve(xb)
                loss = F.binary_cross_entropy_with_logits(take(curve, ab)[:, 0], yb)
                loss = loss + lam * placebo_loss(curve, ab, yb)
            else:
                each = F.binary_cross_entropy_with_logits(model(xb, ab), yb, reduction="none")
                loss = each.mean()
                if name == "north_dro":
                    present = group[k].unique()
                    means = torch.stack([each[group[k] == g].mean() for g in present])
                    q[present] *= torch.exp(0.05 * means.detach())
                    q /= q.sum()
                    loss = (q[present] / q[present].sum() * means).sum()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        model.eval()
        with torch.no_grad():
            # In pieces, because a whole year at once exhausts an 8 GB card shared by several workers.
            logits = torch.cat([model(x[k], az[k]) for k in torch.as_tensor(valid, device=DEVICE).split(256)])
            value = F.binary_cross_entropy_with_logits(logits, y[valid]).item()
        if value < best - 1e-4:
            best, wait = value, 0
            state = {n: v.clone() for n, v in model.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model, best


def profiles(model, x, az):
    """Logits at all 36 assumed directions, true direction first."""
    with torch.no_grad():
        return np.concatenate([
            model.profile(torch.as_tensor(x[r], device=DEVICE),
                          torch.as_tensor(az[r], dtype=torch.float32, device=DEVICE)).cpu().numpy()
            for r in np.array_split(np.arange(len(x)), max(1, len(x) // 256))]).astype("f4")


class Corridor:
    """The project's approach: boosted trees on near and far cloud cover along the solar path."""

    def __init__(self, seed):
        self.trees = HistGradientBoostingClassifier(max_iter=85, max_depth=4, learning_rate=0.06, random_state=seed)

    @staticmethod
    def inputs(x, az, offset=0):
        centre = np.rint(az / 360 * AZIMUTHS).astype(int) + offset
        rows = np.arange(len(x))
        tracks = np.stack([x[rows, :, (centre + k) % AZIMUTHS] for k in (-1, 0, 1)], 1)
        near, far = tracks[..., 3:10], tracks[..., 10:]
        local = x[..., 0].mean(2)
        return np.concatenate([local, near.mean((1, 3)), far.mean((1, 3)), near.std((1, 3)),
                               near[:, :, 0].max(2).min(1)[:, None], local[:, 2:] - near[:, :, 0].mean((1, 2))[:, None]], 1)

    def fit(self, x, az, y):
        self.trees.fit(self.inputs(x, az), y)
        return self

    def profile(self, x, az):
        return np.stack([self.trees.decision_function(self.inputs(x, az, k)) for k in range(AZIMUTHS)], 1).astype("f4")


def job(key):
    name, event, held, seed, test = key
    target = RUNS / ("final" if test else "dev") / f"{name}-{event}-{held}-{seed}.npz"
    if target.exists():
        return str(target.name), 0.0
    start = time.time()
    torch.set_num_threads(2)
    if test not in _cache:
        _cache[test] = load(test=test)
    d = _cache[test]
    inside = d["station"] != held
    if event < 2:
        inside &= d["event"] == event
    else:  # Both events, thinned to the size of a single-event training set.
        inside &= np.random.default_rng(7).random(len(inside)) < 0.5
    train = np.flatnonzero(inside & (d["year"] <= 2022))
    valid = np.flatnonzero(inside & (d["year"] == 2023))
    if name == "corridor":
        model, best = Corridor(seed).fit(d["x"][train], d["az"][train], d["y"][train]), np.nan
    else:
        model, best = fit(name, d, train, valid, seed)
    # Both event types, held station only when one is held out. 2023 rows support development.
    rows = np.flatnonzero((d["year"] >= 2023) & ((d["station"] == held) | (held < 0)))
    x, az = d["x"][rows], d["az"][rows]
    curves = model.profile(x, az) if name == "corridor" else profiles(model, x, az)
    temp = target.with_suffix(".tmp.npz")
    np.savez(temp, rows=rows, curve=curves, valid=best)
    temp.replace(target)
    if name != "corridor":
        torch.save(model.cpu().state_dict(), target.with_suffix(".pt"))
    return target.name, time.time() - start


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=NAMES, choices=["corridor", *MODELS])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=4 if DEVICE == "cuda" else 10)
    p.add_argument("--held", action="store_true", help="also leave each station out")
    p.add_argument("--events", type=int, nargs="+", default=[1, 0], choices=(0, 1, 2),
                   help="train on sunrises (0), sunsets (1) or an equal-sized mix (2)")
    p.add_argument("--test", action="store_true", help="store 2024 predictions too")
    a = p.parse_args()
    (RUNS / ("final" if a.test else "dev")).mkdir(parents=True, exist_ok=True)
    held = [-1] + (list(range(len(STATIONS))) if a.held else [])
    keys = [(m, e, h, s, a.test) for h in held for s in range(a.seeds) for e in a.events for m in a.models]
    began = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (name, sec) in enumerate(pool.map(job, keys), 1):
            if i % 20 == 0 or i == len(keys):
                print(f"{i}/{len(keys)} {name} {sec:.0f}s, elapsed {time.time() - began:.0f}s", flush=True)
