"""Registered tests A1 to A4. The only module that reads 2025 labels."""

import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .arch import BACKBONES, FRAMES, OFFSETS, RUNS, TEST
from .evaluate import auc
from .fetch import OUT
from .geometry import STATIONS
from .models import MODELS
from .train import RUNS as FIRST
from .train import Corridor, profiles

ORIGINAL = ("local", "orbit", "ray", "corridor", "north", "north_dro", "north_aug", "sun", "ocn")
STEP = 3  # OFFSETS are 30 degrees apart, the first study's profiles 10.


def original(d, rows, names=ORIGINAL):
    """Weights fitted in the first study, applied unchanged. Corridor trees are refitted on the same rows."""
    out = {}
    for n in names:
        for t in (1, 0):
            for s in range(3):
                if n == "corridor":
                    k = (d["year"] <= 2022) & (d["event"] == t)
                    c = Corridor(s).fit(d["x"][k], d["az"][k], d["y"][k]).profile(d["x"][rows], d["az"][rows])
                else:
                    m = MODELS[n]()
                    m.load_state_dict(torch.load(FIRST / "final" / f"{n}-{t}--1-{s}.pt", map_location="cpu"))
                    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
                    c = profiles(m, d["x"][rows], d["az"][rows])
                out[n, t, s] = c[:, ::STEP]
    return out


def holm(p):
    order, out, worst = np.argsort(p), np.empty(len(p)), 0
    for i, k in enumerate(order):
        worst = max(worst, min(1, p[k] * (len(p) - i)))
        out[k] = worst
    return out


def weighted_aucs(y, s, w):
    """AUC for many integer weightings at once. `w` is (draws, rows). Ties get half credit."""
    order = np.argsort(s, kind="stable")
    first = np.flatnonzero(np.r_[True, np.diff(s[order]) > 0])
    pos = np.add.reduceat(w[:, order] * y[order], first, axis=1)
    neg = np.add.reduceat(w[:, order] * (1 - y[order]), first, axis=1)
    total = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (np.cumsum(neg, 1) - neg / 2)).sum(1) / total


def main(draws=2000):
    d = dict(np.load(OUT / "table_arch.npz"))
    rows = np.flatnonzero(d["year"] == TEST)
    y, st, ev, week = d["y"][rows], d["station"][rows], d["event"][rows], (d["day"][rows] // 7).astype(int)
    curves = original(d, rows)
    names = list(ORIGINAL)
    for b in BACKBONES:
        for f in FRAMES:
            names.append(f"{b}/{f}")
            for t in (1, 0):
                for s in range(3):
                    curves[names[-1], t, s] = np.load(RUNS / f"{b}-{f}-{t}-{s}.npz")["curve"]

    def score(n, t, e, offset=0):
        return float(np.nanmean([auc(y[m], curves[n, t, s][m, offset])
                                 for s in range(3) for k in range(len(STATIONS)) if (m := (st == k) & (ev == e)).any()]))

    rng = np.random.default_rng(0)
    weights = np.stack([np.ones(len(y))] + [np.bincount(rng.integers(0, 53, 53), minlength=53)[week] for _ in range(draws)])
    point, boot = {}, [{} for _ in range(draws)]  # Per model: mean swap loss, mean AUC after the swap.
    for n in names:
        v = {(t, e): np.nanmean([weighted_aucs(y[m], curves[n, t, s][m, 0], weights[:, m]) for s in range(3)
                                 for k in range(len(STATIONS)) if (m := (st == k) & (ev == e)).any()], 0)
             for t in (1, 0) for e in (1, 0)}
        loss = np.mean([v[e, e] - v[1 - e, e] for e in (1, 0)], 0)
        after = np.mean([v[1 - e, e] for e in (1, 0)], 0)
        point[n] = loss[0], after[0]
        for b, q in zip(boot, zip(loss[1:], after[1:])):
            b[n] = q

    def test(fn, sided=1):
        v = np.array([fn(b) for b in boot])
        low, high = np.percentile(v, [2.5, 97.5])
        p = (1 + (v <= 0).sum()) / (1 + draws)
        if sided == 2:
            p = min(1, 2 * min(p, (1 + (v >= 0).sum()) / (1 + draws)))
        return {"value": round(float(fn(point)), 4), "low": round(float(low), 4), "high": round(float(high), 4), "p": float(p)}

    families = {
        "A1": {"original": test(lambda b: b["north"][0] - b["sun"][0])},
        "A2": {k: test(lambda b, k=k: b[f"{k}/north"][0] - b[f"{k}/sun"][0]) for k in BACKBONES},
        "A3": {k: test(lambda b, k=k: b[f"{k}/map"][0] - b[f"{k}/sun"][0]) for k in BACKBONES},
        "A4": {k: test(lambda b, k=k: b["ray"][1] - b[f"{k}/sun"][1], 2) for k in BACKBONES},
    }
    for f in families.values():
        for v, p in zip(f.values(), holm(np.array([v["p"] for v in f.values()]))):
            v["holm"] = round(float(p), 4)
    models = {n: {"same": {q: round(score(n, e, e), 4) for q, e in (("rise", 0), ("set", 1))},
                  "other": {q: round(score(n, 1 - e, e), 4) for q, e in (("rise", 0), ("set", 1))},
                  "swap_loss": round(float(point[n][0]), 4),
                  "profile": {f"{t}{e}": [round(score(n, t, e, k), 4) for k in range(len(OFFSETS))] for t in (1, 0) for e in (1, 0)}}
              for n in names}
    for n in names:  # Second implementation of every headline value.
        for e in (1, 0):
            direct = np.mean([roc_auc_score(y[m], curves[n, 1 - e, s][m, 0]) for s in range(3) for k in range(7)
                              if (m := (st == k) & (ev == e)).any()])
            assert abs(direct - score(n, 1 - e, e)) < 1e-6
    result = {"year": TEST, "events": {"sunsets": int((ev == 1).sum()), "sunrises": int((ev == 0).sum())},
              "rates": {b: json.loads((RUNS / f"rates-{b}.json").read_text()) for b in BACKBONES},
              "tests": families, "models": models}
    (OUT / "results-architectures.json").write_text(json.dumps(result, indent=1))
    print(result["events"])
    print(f"{'model':28} rise same/other   set same/other   loss")
    for n, v in models.items():
        print(f"{n:28} {v['same']['rise']:.3f} {v['other']['rise']:.3f}     {v['same']['set']:.3f} {v['other']['set']:.3f}    {v['swap_loss']:+.3f}")
    for f, t in families.items():
        for k, v in t.items():
            print(f, k, v)


if __name__ == "__main__":
    main()
