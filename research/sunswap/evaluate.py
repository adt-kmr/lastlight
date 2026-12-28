"""Score stored predictions. This is the only module that reads 2024 labels."""

import argparse
import json

import numpy as np
from scipy.stats import rankdata

from .data import load
from .fetch import OUT
from .geometry import AZIMUTHS, STATIONS
from .train import NAMES, RUNS

HALF_TURN = AZIMUTHS // 2


def auc(y, s, w=None):
    """Weighted AUC with half credit for ties. Weights are integer resampling counts."""
    if w is None:
        n1, n0 = y.sum(), len(y) - y.sum()
        return (rankdata(s)[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
    _, inv = np.unique(s, return_inverse=True)
    neg = np.bincount(inv, w * (y == 0), inv.max() + 1)
    pos = np.bincount(inv, w * (y > 0), inv.max() + 1)
    total = pos.sum() * neg.sum()
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / total) if total else np.nan


def logloss(y, s, w=None):
    return np.average(np.logaddexp(0, -(2 * y - 1) * s), weights=w)


class Scores:
    """Ensemble-free access: metrics are computed per seed and then averaged."""

    def __init__(self, stage, year, seeds, held):
        self.d = load(test=stage == "final")
        self.stage, self.seeds, self.held = stage, seeds, held
        self.rows = np.flatnonzero(self.d["year"] == year)
        self.week = (self.d["day"][self.rows] // 7).astype(int)
        self.cache = {}

    def curve(self, name, trained, seed):
        """(rows, 36) logits. With `held`, each station is scored by a model that never saw it."""
        key = name, trained, seed
        if key not in self.cache:
            full = np.full((len(self.d["y"]), AZIMUTHS), np.nan, "f4")
            for h in range(len(STATIONS)) if self.held else [-1]:
                f = np.load(RUNS / self.stage / f"{name}-{trained}-{h}-{seed}.npz")
                full[f["rows"]] = f["curve"]
            self.cache[key] = full[self.rows]
        return self.cache[key]

    def metric(self, name, trained, event, offset=0, weeks=None, fn=auc):
        """Mean over seeds of the equally weighted station metric."""
        d, out = self.d, []
        w = None if weeks is None else weeks[self.week]
        for seed in range(self.seeds):
            s = self.curve(name, trained, seed)[:, offset]
            for k in range(len(STATIONS)):
                m = (d["station"][self.rows] == k) & (d["event"][self.rows] == event)
                if m.any():
                    out.append(fn(d["y"][self.rows][m], s[m], None if w is None else w[m]))
        return float(np.nanmean(out))


def interval(fn, weeks=53, draws=2000, seed=0):
    """Point estimate, 95% interval and one-sided p for a positive effect."""
    rng = np.random.default_rng(seed)
    values = np.array([fn(np.bincount(rng.integers(0, weeks, weeks), minlength=weeks)) for _ in range(draws)])
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {"value": round(fn(None), 4), "low": round(float(low), 4), "high": round(float(high), 4),
            "p": float((1 + (values <= 0).sum()) / (1 + draws))}


def direction(s, name, trained, weeks=None):
    """Swap difference-in-differences: (direction, prevailing-side bias)."""
    gap = [s.metric(name, trained, e, 0, weeks) - s.metric(name, trained, e, HALF_TURN, weeks) for e in (1, 0)]
    return (gap[0] + gap[1]) / 2, (gap[0] - gap[1]) / 2


def table(s, names):
    out = {}
    for n in names:
        out[n] = {}
        for t in (1, 0):
            tag = ("rise", "set")[t]
            out[n][tag] = {
                "matched_auc": round(s.metric(n, t, t), 4), "swapped_auc": round(s.metric(n, t, 1 - t), 4),
                "matched_logloss": round(s.metric(n, t, t, fn=logloss), 4),
                "swapped_logloss": round(s.metric(n, t, 1 - t, fn=logloss), 4),
                "direction_and_bias": [round(v, 4) for v in direction(s, n, t)]}
    return out


def mean_swap(s, name, weeks=None):
    return np.mean([s.metric(name, t, 1 - t, 0, weeks) for t in (1, 0)])


def drop(s, name, weeks=None):
    return np.mean([s.metric(name, t, t, 0, weeks) - s.metric(name, t, 1 - t, 0, weeks) for t in (1, 0)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("dev", "final"), required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--held", action="store_true")
    p.add_argument("--mixed", nargs="*", default=[], help="models also trained on both events")
    p.add_argument("--models", nargs="+", default=NAMES)
    a = p.parse_args()
    s = Scores(a.stage, 2024 if a.stage == "final" else 2023, a.seeds, a.held)
    result = {"stage": a.stage, "held_station": a.held, "events": len(s.rows), "models": table(s, a.models)}
    tests = {}
    if {"north", "sun"} <= set(a.models):
        tests["H1 extra drop of north over sun"] = lambda w: drop(s, "north", w) - drop(s, "sun", w)
    if "sun" in a.models:
        tests["H2 sunward effect in sun"] = lambda w: np.mean([direction(s, "sun", t, w)[0] for t in (1, 0)])
    if {"ocn", "sun"} <= set(a.models):
        tests["H3 ocn minus sun, swapped"] = lambda w: mean_swap(s, "ocn", w) - mean_swap(s, "sun", w)
    if {"sun", "orbit"} <= set(a.models):
        tests["sun minus orbit, swapped"] = lambda w: mean_swap(s, "sun", w) - mean_swap(s, "orbit", w)
    if {"sun", "north_aug"} <= set(a.models):
        tests["sun minus north_aug, swapped"] = lambda w: mean_swap(s, "sun", w) - mean_swap(s, "north_aug", w)
    if a.mixed:
        result["mixed"] = {n: {("rise", "set")[e]: round(s.metric(n, 2, e), 4) for e in (1, 0)} for n in a.mixed}
        print("trained on both", result["mixed"])
    result["tests"] = {k: interval(f, draws=a.draws) for k, f in tests.items()}
    result["profiles"] = {
        n: {f"{t}{e}": [round(s.metric(n, t, e, k), 4) for k in range(AZIMUTHS)] for t in (1, 0) for e in (1, 0)}
        for n in a.models}
    path = OUT / f"results-{a.stage}-{'held' if a.held else 'all'}.json"
    path.write_text(json.dumps(result, indent=1))
    for n, v in result["models"].items():
        print(f"{n:10}", *(f"{t}: {v[t]['matched_auc']:.3f} -> {v[t]['swapped_auc']:.3f} "
                           f"dir {v[t]['direction_and_bias'][0]:+.3f} bias {v[t]['direction_and_bias'][1]:+.3f} |"
                           for t in ("set", "rise")))
    print(json.dumps(result["tests"], indent=1))


if __name__ == "__main__":
    main()
