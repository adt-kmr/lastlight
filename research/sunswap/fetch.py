"""Resumable collection of SURFRAD minutes and HRRR cloud patches. Run --radiation or --clouds."""

import argparse
import asyncio
import datetime as dt
from pathlib import Path

import aiohttp
import numcodecs
import numpy as np

from .geometry import HALF, NX, NY, STATIONS, apparent, project, sun

OUT = Path(__file__).resolve().parents[2] / "local-data" / "sunswap"
YEARS = (2021, 2022, 2023, 2024)
SURFRAD = "https://gml.noaa.gov/aftp/data/radiation/surfrad/"
HRRR = "https://hrrrzarr.s3.amazonaws.com/sfc/"
LAYERS = ("low_cloud_layer/LCDC", "middle_cloud_layer/MCDC", "high_cloud_layer/HCDC")
MARGIN = 35


def schedule(station, year):
    """Every sunrise (0) and sunset (1): reference time, azimuth and window bounds."""
    _, lat, lon, _ = STATIONS[station]
    rows = []
    first = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
    for n in range((dt.date(year + 1, 1, 1) - dt.date(year, 1, 1)).days):
        noon = int((first + dt.timedelta(days=n, hours=12)).timestamp() - lon / 15 * 3600)
        noon -= noon % 60
        for event, minutes in ((0, np.arange(-720, 1)), (1, np.arange(0, 721))):
            t = noon + minutes * 60
            el, az = sun(t, lat, lon)
            el = apparent(el)
            k = np.abs(el - 4).argmin()
            inside = t[(el >= 3) & (el <= 5)]
            rows.append((n, event, t[k], az[k], el[k], inside.min(), inside.max()))
    return np.array(rows, float)


async def get(session, url, headers=None):
    for attempt in range(5):
        try:
            async with session.get(url, headers=headers) as r:
                if r.status in (403, 404, 416):
                    return None
                if r.status in (200, 206):
                    return await r.read()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(2**attempt)
    raise OSError(f"No response from {url}")


def parse(raw):
    rows = {}
    for line in raw.decode("ascii", "ignore").splitlines():
        v = line.split()
        if len(v) != 48:
            continue
        try:
            stamp = dt.datetime(*(int(v[i]) for i in (0, 2, 3, 4, 5)), tzinfo=dt.timezone.utc)
            # direct normal and flag, diffuse and flag, zenith
            rows[int(stamp.timestamp())] = [float(v[i]) for i in (12, 13, 14, 15, 7)]
        except ValueError:
            continue
    return rows


async def minutes(session, station, start, end):
    """Rows between two times. Files have fixed-width rows, so read only those bytes."""
    folder = STATIONS[station][0]
    found, t = {}, int(start)
    while t <= end:
        day = dt.datetime.fromtimestamp(t, dt.timezone.utc)
        midnight = t - t % 86400
        stop = min(int(end), midnight + 86340)
        url = f"{SURFRAD}{folder}/{day:%Y}/{station}{day:%y%j}.dat"
        # Rows are 240 or 244 bytes and headers 40 to 60, depending on the station logger.
        a = max(0, 40 + ((t - midnight) // 60 - 1) * 240)
        b = 60 + ((stop - midnight) // 60 + 2) * 244
        raw = await get(session, url, {"Range": f"bytes={a}-{b}"})
        rows = parse(raw) if raw else {}
        if raw is not None and not (t in rows and stop in rows):  # Gaps shift the offsets.
            raw = await get(session, url)
            rows = parse(raw) if raw else {}
        found.update({k: v for k, v in rows.items() if t <= k <= stop})
        t = midnight + 86400
    return found


async def radiation(session, station, year):
    plan = schedule(station, year)
    values = np.full((len(plan), 2 * MARGIN + 1, 5), np.nan)

    async def one(i):
        ref = int(plan[i, 2])
        rows = await minutes(session, station, ref - MARGIN * 60, ref + MARGIN * 60)
        for k, v in rows.items():
            values[i, (k - ref) // 60 + MARGIN] = v

    await asyncio.gather(*(one(i) for i in range(len(plan))))
    return {"plan": plan, "minutes": values.astype("f4")}


async def clouds(session, station, year):
    plan = schedule(station, year)
    _, lat, lon, _ = STATIONS[station]
    row, col = (int(round(float(v))) for v in project(lat, lon))
    r0, c0, size = row - HALF, col - HALF, 2 * HALF + 1
    if not (0 <= r0 and r0 + size <= NY and 0 <= c0 and c0 + size <= NX):
        raise ValueError("Patch leaves the HRRR domain")
    hour = np.floor(plan[:, 2] / 3600 + 0.5).astype(int) * 3600
    patch = np.zeros((len(plan), 3, size, size), "u1")
    ok = np.ones(len(plan), bool)
    codec = numcodecs.Blosc()
    tiles = [(i, j) for i in range(r0 // 150, (r0 + size - 1) // 150 + 1)
             for j in range(c0 // 150, (c0 + size - 1) // 150 + 1)]

    async def one(n, k, i, j):
        t = dt.datetime.fromtimestamp(int(hour[n]), dt.timezone.utc)
        name = LAYERS[k]
        raw = await get(session, f"{HRRR}{t:%Y%m%d}/{t:%Y%m%d_%H}z_anl.zarr/{name}/{name}/{i}.{j}")
        if raw is None:
            ok[n] = False
            return
        cells = codec.decode(raw)
        # The archive moved from 16-bit to 32-bit floats between October 2023 and June 2024.
        kind = {45000: "<f2", 90000: "<f4"}[len(cells)]
        a = np.frombuffer(cells, kind).reshape(150, 150).astype("f4")
        y0, x0 = max(r0, i * 150), max(c0, j * 150)
        y1, x1 = min(r0 + size, i * 150 + 150), min(c0 + size, j * 150 + 150)
        part = a[y0 - i * 150 : y1 - i * 150, x0 - j * 150 : x1 - j * 150]
        if not ((part >= 0) & (part <= 100.5)).all():
            ok[n] = False
            return
        patch[n, k, y0 - r0 : y1 - r0, x0 - c0 : x1 - c0] = np.rint(part)

    await asyncio.gather(*(one(n, k, i, j) for n in range(len(plan)) for k in range(3) for i, j in tiles))
    return {"plan": plan, "hour": hour, "patch": patch, "ok": ok}


async def run(kind, limit, stations, years):
    folder = OUT / kind
    folder.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=90)
    connector = aiohttp.TCPConnector(limit=limit)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        for year in years:
            for station in stations:
                path = folder / f"{station}-{year}.npz"
                if path.exists():
                    continue
                data = await {"radiation": radiation, "clouds": clouds}[kind](session, station, year)
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, **data)
                temp.replace(path)
                good = data["ok"].mean() if kind == "clouds" else np.isfinite(data["minutes"][:, :, 0]).mean()
                print(kind, station, year, "available", round(float(good), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("radiation", "clouds"))
    parser.add_argument("--limit", type=int, default=8, help="simultaneous connections")
    parser.add_argument("--stations", nargs="+", default=list(STATIONS), choices=list(STATIONS))
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS))
    a = parser.parse_args()
    asyncio.run(run(a.kind, a.limit, a.stations, a.years))
