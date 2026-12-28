"""H4. Read frozen SunSwap models on historical GFS clouds against sunset-posting labels.

No parameter is fitted here. The labels say how much people posted, not how the sky looked.
"""

import json
import sys

import numpy as np
import torch
from scipy.io import netcdf_file
from scipy.ndimage import map_coordinates

from .evaluate import HALF_TURN, auc, interval
from .fetch import OUT
from .geometry import AZIMUTHS, RADII, apparent, destination, sun
from .models import MODELS
from .train import RUNS

ROOT = OUT.parent
FIELDS = [f"{n}_cloud_6_Hour_Average" for n in (
    "Total_cloud_cover_low", "Total_cloud_cover_middle", "Total_cloud_cover_high")]


def fields():
    sys.path.insert(0, str(ROOT.parent / "sunset_model"))
    from research.benchmarks.stanford_data import CITIES, geometry, labels

    x, y, az, city, day = [], [], [], [], []
    events = labels()
    dates = sorted({d for _, d in events})
    a = np.arange(AZIMUTHS)[:, None] * 360 / AZIMUTHS
    km = (np.arange(RADII)[None] + 0.5) * 8
    for (name, d), good in sorted(events.items(), key=lambda v: (v[0][1], v[0][0])):
        lat, lon, _ = CITIES[name]
        when = geometry(name, d)[0].timestamp()
        t = when - np.arange(0, 3600, 60)
        el, bearing = sun(t, lat, lon)
        k = np.abs(apparent(el) - 4).argmin()
        hours = (when - np.datetime64(f"{d}T12:00", "s").astype(int)) / 3600
        lead = 12 if hours < 12 else 18
        with netcdf_file(ROOT / "weather-study" / f"{d}-{lead}.nc", mmap=False) as f:
            v = f.variables
            glat, glon = v["latitude"][:].astype(float), v["longitude"][:].astype(float) - 360
            grid = np.stack([v[n][0] for n in FIELDS]) / 100
        p, q = destination(lat, lon, a, km)
        at = [(p - glat[0]) / (glat[1] - glat[0]), (q - glon[0]) / (glon[1] - glon[0])]
        x.append([map_coordinates(g, at, order=1, mode="nearest") for g in grid])
        y.append(good), az.append(bearing[k]), city.append(name), day.append(dates.index(d))
    return np.array(x, "f4").clip(0, 1), np.array(y, "f4"), np.array(az, "f4"), np.array(city), np.array(day)


def main(names=("local", "orbit", "ray", "north", "north_aug", "sun", "sun_pc", "ocn"), seeds=3):
    x, y, az, city, day = fields()
    week, cities = day // 7, np.unique(city)
    curves = {}
    for n in names:
        for s in range(seeds):
            m = MODELS[n]()
            m.load_state_dict(torch.load(RUNS / "final" / f"{n}-1--1-{s}.pt", map_location="cpu"))
            with torch.no_grad():
                curves[n, s] = m.eval().profile(torch.as_tensor(x), torch.as_tensor(az)).numpy()

    def score(n, offset, weeks=None, sign=1):
        w = np.ones(len(y)) if weeks is None else weeks[week]
        return np.nanmean([auc(y[city == c], sign * curves[n, s][city == c, offset], w[city == c])
                           for s in range(seeds) for c in cities])

    count = week.max() + 1
    out = {"events": len(y), "positive": int(y.sum()), "models": {}}
    for n in names:
        profile = [round(float(score(n, k)), 4) for k in range(AZIMUTHS)]
        out["models"][n] = {"profile": profile, "sunward_minus_antisolar": interval(
            lambda w: score(n, 0, w) - score(n, HALF_TURN, w), weeks=count, draws=1000)}
        print(n, profile[0], profile[HALF_TURN], out["models"][n]["sunward_minus_antisolar"], flush=True)
    (OUT / "results-stanford.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
