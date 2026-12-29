"""Comparisons on 2025 chosen after seeing the registered results. Exploratory, not corrected."""

import json

import numpy as np

from .arch import BACKBONES, RUNS, TEST
from .arch_evaluate import original, weighted_aucs
from .fetch import OUT
from .geometry import STATIONS

PAIRS = (("resnet18_scratch/map", "ray"), ("resnet18_scratch/map", "resnet18_scratch/sun"), ("ray", "sun"),
         ("ray", "north"), ("local", "north")) + tuple((f"{b}/sun", f"{b}/map") for b in BACKBONES)


def main(draws=1000):
    d = dict(np.load(OUT / "table_arch.npz"))
    rows = np.flatnonzero(d["year"] == TEST)
    y, st, ev, week = d["y"][rows], d["station"][rows], d["event"][rows], (d["day"][rows] // 7).astype(int)
    first = ("local", "ray", "north", "sun")
    curves = {k: v[:, 0] for k, v in original(d, rows, first).items()}
    names = first + tuple(f"{b}/{f}" for b in BACKBONES for f in ("north", "map", "sun"))
    for n in names[len(first):]:
        for t in (1, 0):
            for s in range(3):
                curves[n, t, s] = np.load(RUNS / f"{n.replace('/', '-')}-{t}-{s}.npz")["curve"][:, 0]
    rng = np.random.default_rng(1)
    w = np.stack([np.ones(len(y))] + [np.bincount(rng.integers(0, 53, 53), minlength=53)[week] for _ in range(draws)])

    def score(n, t, e):
        return np.nanmean([weighted_aucs(y[m], curves[n, t, s][m], w[:, m]) for s in range(3)
                           for k in range(len(STATIONS)) if (m := (st == k) & (ev == e)).any()], 0)

    after = {n: {"rise": score(n, 1, 0), "set": score(n, 0, 1)} for n in names}

    def show(v):
        return [round(float(q), 4) for q in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]

    out = {"after_swap_mean": {n: show((v["rise"] + v["set"]) / 2) for n, v in after.items()},
           "after_swap_difference": {f"{a} minus {b}": show(sum(after[a][q] - after[b][q] for q in ("rise", "set")) / 2) for a, b in PAIRS},
           "sunset_trained_at_sunrise_minus_local": {n: show(v["rise"] - after["local"]["rise"]) for n, v in after.items() if n != "local"}}
    (OUT / "results-architectures-explore.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k)
        for n, q in v.items():
            print("  ", n, q)


if __name__ == "__main__":
    main()
