"""Compare the solar series and map projection with independent published values."""

from urllib.request import urlopen

import numcodecs
import numpy as np

from .geometry import STATIONS, apparent, project, sun

HRRR = "https://hrrrzarr.s3.amazonaws.com/sfc/20240610/20240610_12z_anl.zarr/"


def main():
    row, col = project(21.138123, -122.719528)
    print("lower-left corner", round(float(row), 3), round(float(col), 3))
    assert abs(row) < 0.05 and abs(col) < 0.05
    worst = 0
    for key, (folder, lat, lon, height) in STATIONS.items():
        i, j = (int(round(float(v))) for v in project(lat, lon))
        url = HRRR + f"surface/HGT/surface/HGT/{i // 150}.{j // 150}"
        raw = numcodecs.Blosc().decode(urlopen(url, timeout=60).read())
        a = np.frombuffer(raw, "<f4")
        a = a.reshape(150, -1)
        model = float(a[i % 150, j % 150])
        flipped = float(a[149 - i % 150, j % 150])
        url = f"https://gml.noaa.gov/aftp/data/radiation/surfrad/{folder}/2024/{key}24100.dat"
        text = urlopen(url, timeout=60).read().decode().splitlines()[2:]
        cells = np.array([list(map(float, r.split()[:8])) for r in text])
        t0 = np.datetime64("2024-04-09").astype("datetime64[s]").astype(int)
        el, _ = sun(t0 + cells[:, 4] * 3600 + cells[:, 5] * 60, lat, lon)
        gap = np.abs(90 - cells[:, 7] - apparent(el))
        low = cells[:, 7] < 88
        worst = max(worst, gap[low].max())
        print(key, "elevation", height, "HRRR", round(model), "flipped", round(flipped),
              "| zenith gap max", round(float(gap[low].max()), 3), len(cells))
    # Refraction formulas differ by about 0.1 degree at the horizon and agree higher up.
    assert worst < 0.15


if __name__ == "__main__":
    main()
