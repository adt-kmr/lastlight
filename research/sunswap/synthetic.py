"""Known-truth control. Real cloud fields, simulated labels, so the right answer is known.

`light` labels depend on clouds towards the sun. `west` labels depend on clouds to the west at
both events, which is the shortcut. `both` mixes them. The usual same-event placebo gap should
be fooled by `west`; the swap difference-in-differences should not.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .data import load
from .evaluate import HALF_TURN, auc
from .fetch import OUT
from .geometry import AZIMUTHS
from .train import fit, profiles

KINDS = {"light": (1, 0), "west": (0, 1), "both": (1, 1)}


def sector(x, az):
    """Mean cover within 15 degrees of a bearing and 16 to 144 km out."""
    centre = np.rint(np.asarray(az) / 360 * AZIMUTHS).astype(int)
    rows = np.arange(len(x))
    return np.mean([x[rows, :, (centre + k) % AZIMUTHS, 2:18].mean((1, 2)) for k in (-1, 0, 1)], 0)


def job(key):
    kind, model, seed = key
    torch.set_num_threads(2)
    d = load()
    a, b = KINDS[kind]
    rng = np.random.default_rng(100 + seed)
    z = a * sector(d["x"], d["az"]) + b * sector(d["x"], np.full(len(d["az"]), 270.0))
    z = (z - z.mean()) / z.std()
    d["y"] = (rng.random(len(z)) < 1 / (1 + np.exp(4 * z))).astype("f4")
    sunset = d["event"] == 1
    m, _ = fit(model, d, np.flatnonzero(sunset & (d["year"] == 2021)), np.flatnonzero(sunset & (d["year"] == 2022)), seed)
    out = {}
    for e in (1, 0):
        r = np.flatnonzero((d["year"] == 2023) & (d["event"] == e))
        c = profiles(m, d["x"][r], d["az"][r])
        out[e] = [auc(d["y"][r], c[:, k]) for k in (0, HALF_TURN)]
    gap = [out[e][0] - out[e][1] for e in (1, 0)]
    return kind, model, seed, {"matched": out[1][0], "swapped": out[0][0], "naive_gap": gap[0],
                               "direction": (gap[0] + gap[1]) / 2, "bias": (gap[0] - gap[1]) / 2}


if __name__ == "__main__":
    keys = [(k, m, s) for k in KINDS for m in ("sun", "north") for s in range(5)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(job, keys))
    result = {}
    for k in KINDS:
        for m in ("sun", "north"):
            v = [r[3] for r in rows if r[:2] == (k, m)]
            result[f"{k}/{m}"] = {n: [round(float(np.mean([i[n] for i in v])), 4),
                                      round(float(np.std([i[n] for i in v], ddof=1)), 4)] for n in v[0]}
            print(k, m, result[f"{k}/{m}"])
    (OUT / "results-synthetic.json").write_text(json.dumps(result, indent=1))
