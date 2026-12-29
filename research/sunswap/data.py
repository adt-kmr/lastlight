"""Join labels and polar cloud fields. Test labels need an explicit flag."""

import numpy as np

from .fetch import MARGIN, OUT, YEARS
from .geometry import STATIONS, polar_index

THRESHOLD = 120.0
TEST_YEAR = 2024


def label(plan, minutes):
    """WMO sunshine threshold on mean direct normal irradiance, and usable-minute share."""
    offset = (np.arange(-MARGIN, MARGIN + 1) * 60)[None] + plan[:, 2:3]
    inside = (offset >= plan[:, 5:6]) & (offset <= plan[:, 6:7])
    value, flag = minutes[:, :, 0], minutes[:, :, 1]
    good = inside & np.isfinite(value) & (flag == 0) & (value > -50) & (value < 1500)
    count = good.sum(1)
    mean = np.where(good, value, 0).sum(1) / np.maximum(count, 1)
    return mean, count / inside.sum(1)


def polar(patch, station):
    _, lat, lon, _ = STATIONS[station]
    i, j = polar_index(lat, lon)
    if i.min() < 0 or j.min() < 0 or i.max() >= patch.shape[2] or j.max() >= patch.shape[3]:
        raise ValueError("Polar grid leaves the stored patch")
    return (patch[:, :, i, j].astype("f4") / 100).mean((-1, -2))


def build(years=YEARS):
    """Assemble one table. Exclusion rules follow PROTOCOL.md and use 2021-2022 labels only."""
    parts = []
    for s, station in enumerate(STATIONS):
        for year in years:
            r = np.load(OUT / "radiation" / f"{station}-{year}.npz")
            c = np.load(OUT / "clouds" / f"{station}-{year}.npz")
            if not np.array_equal(r["plan"], c["plan"]):
                raise ValueError("Schedules differ")
            plan = r["plan"]
            mean, share = label(plan, r["minutes"])
            parts.append(dict(
                x=polar(c["patch"], station), dni=mean, share=share, cloud=c["ok"],
                station=np.full(len(plan), s), year=np.full(len(plan), year), day=plan[:, 0],
                event=plan[:, 1], index=np.arange(len(plan)), ref=plan[:, 2], az=plan[:, 3], lag=c["hour"] - plan[:, 2]))
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d["y"] = (d["dni"] > THRESHOLD).astype("f4")
    usable = (d["share"] >= 0.8) & d["cloud"]
    dropped = []
    for s in range(len(STATIONS)):
        for e in (0, 1):
            m = usable & (d["station"] == s) & (d["event"] == e)
            rate = d["y"][m & (d["year"] <= 2022)].mean()
            if not 0.05 <= rate <= 0.95:
                dropped.append((list(STATIONS)[s], e, float(rate)))
                usable &= ~((d["station"] == s) & (d["event"] == e))
    summary = {"scheduled": int(len(usable)), "bad_minutes": int((d["share"] < 0.8).sum()),
               "missing_clouds": int((~d["cloud"]).sum()), "dropped_sites": dropped,
               "usable": int(usable.sum())}
    return {k: v[usable] for k, v in d.items()}, summary


def load(test=False):
    d = dict(np.load(OUT / "table.npz"))
    if not test:
        keep = d["year"] < TEST_YEAR
        d = {k: v[keep] for k, v in d.items()}
    return d


if __name__ == "__main__":
    import json
    import sys

    table, summary = build(tuple(map(int, sys.argv[1:])) or YEARS)
    np.savez(OUT / "table.npz", **table)
    early = table["year"] <= 2022
    summary["train_rates"] = {
        f"{n}-{('rise', 'set')[e]}": [int(m.sum()), round(float(table["y"][m].mean()), 3)]
        for s, n in enumerate(STATIONS) for e in (0, 1)
        if (m := early & (table["station"] == s) & (table["event"] == e)).any()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
