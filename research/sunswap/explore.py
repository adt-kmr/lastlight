"""Follow-ups chosen after seeing 2024 results. Exploratory, outside the Holm family."""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from .evaluate import Scores, drop, interval, mean_swap
from .fetch import OUT
from .geometry import STATIONS


def main():
    s = Scores("final", 2024, 3, False)
    matched = lambda n, w=None: np.mean([s.metric(n, t, t, 0, w) for t in (1, 0)])
    out = {"tests": {}}
    for a, b in (("ray", "sun"), ("ray", "north"), ("ray", "orbit"), ("corridor", "sun")):
        out["tests"][f"{a} minus {b}, swapped"] = interval(lambda w: mean_swap(s, a, w) - mean_swap(s, b, w), draws=1000)
    out["tests"]["north minus sun, matched"] = interval(lambda w: matched("north", w) - matched("sun", w), draws=1000)

    # Second implementation of the headline numbers, straight from the arrays.
    y, st, ev = (s.d[k][s.rows] for k in ("y", "station", "event"))
    direct = lambda n, t, e: float(np.mean([roc_auc_score(y[m], s.curve(n, t, seed)[m, 0]) for seed in range(3)
                                            for k in range(7) if (m := (st == k) & (ev == e)).any()]))
    for n in ("north", "sun", "ray"):
        for t in (1, 0):
            for e in (1, 0):
                assert abs(direct(n, t, e) - s.metric(n, t, e)) < 1e-9
    out["recomputed_with_sklearn"] = True
    out["events"] = {k: int((ev == e).sum()) for k, e in (("sunsets", 1), ("sunrises", 0))}
    out["stations"] = {}
    for k, name in enumerate(STATIONS):
        def one(n, t, e):
            m = (st == k) & (ev == e)
            return np.mean([roc_auc_score(y[m], s.curve(n, t, seed)[m, 0]) for seed in range(3)])
        lost = {n: float(np.mean([one(n, t, t) - one(n, t, 1 - t) for t in (1, 0)])) for n in ("north", "sun", "ray")}
        out["stations"][name] = {n: round(v, 4) for n, v in lost.items()}
    ray = [np.load(OUT / "runs/final" / f"ray-{t}--1-{seed}.npz")["valid"].item() for t in (1, 0) for seed in range(3)]
    out["ray_validation_loss"] = [round(v, 4) for v in ray]
    import torch

    out["ray_heights_km"] = {t: [round(float(v), 2) for v in torch.load(OUT / "runs/final" / f"ray-{t}--1-0.pt")["height"].exp()] for t in (1, 0)}
    out["parameters"] = {n: sum(p.numel() for p in __import__("research.sunswap.models", fromlist=["MODELS"]).MODELS[n]().parameters()) for n in ("ray", "sun", "north", "ocn")}
    (OUT / "results-explore.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
