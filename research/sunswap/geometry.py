"""Solar position, HRRR map projection and polar sampling. No labels are read here."""

import numpy as np

STATIONS = {
    # id: (folder, latitude, longitude, elevation in metres), from the SURFRAD headers
    "bon": ("Bondville_IL", 40.05, -88.37, 213),
    "tbl": ("Boulder_CO", 40.125, -105.237, 1689),
    "dra": ("Desert_Rock_NV", 36.624, -116.019, 1007),
    "fpk": ("Fort_Peck_MT", 48.308, -105.102, 634),
    "gwn": ("Goodwin_Creek_MS", 34.255, -89.873, 98),
    "psu": ("Penn_State_PA", 40.72, -77.93, 376),
    "sxf": ("Sioux_Falls_SD", 43.73, -96.62, 473),
}
RADIUS, DX = 6371229.0, 3000.0
NY, NX = 1059, 1799
AZIMUTHS, RADII = 36, 24
HALF = 72  # patch half-width in 3 km cells, 216 km


def sun(unix, lat, lon):
    """Geometric solar elevation and azimuth in degrees (NOAA low-precision series)."""
    d = np.asarray(unix, float) / 86400 + 2440587.5 - 2451545.0
    g = np.radians(357.529 + 0.98560028 * d)
    q = 280.459 + 0.98564736 * d
    ecl = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    e = np.radians(23.439 - 0.00000036 * d)
    ra = np.arctan2(np.cos(e) * np.sin(ecl), np.cos(ecl))
    dec = np.arcsin(np.sin(e) * np.sin(ecl))
    gmst = np.radians((280.46061837 + 360.98564736629 * d) % 360)
    ha = gmst + np.radians(lon) - ra
    p = np.radians(lat)
    up = np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha)
    east = -np.cos(dec) * np.sin(ha)
    north = np.cos(p) * np.sin(dec) - np.sin(p) * np.cos(dec) * np.cos(ha)
    return np.degrees(np.arcsin(up)), np.degrees(np.arctan2(east, north)) % 360


def apparent(elevation):
    """Add standard refraction (Saemundsson), applied down to one degree below the horizon."""
    h = np.asarray(elevation, float)
    lift = 1.02 / np.tan(np.radians(h + 10.3 / (h + 5.11))) / 60
    return h + np.where(h > -1, lift, 0)


def project(lat, lon):
    """Fractional HRRR (row, column), rows counted from the south."""
    n = np.sin(np.radians(38.5))
    f = np.cos(np.radians(38.5)) * np.tan(np.pi / 4 + np.radians(38.5) / 2) ** n / n
    rho = RADIUS * f / np.tan(np.pi / 4 + np.radians(lat) / 2) ** n
    t = n * np.radians(np.asarray(lon) + 97.5)
    x = rho * np.sin(t)
    y = RADIUS * f / np.tan(np.pi / 4 + np.radians(38.5) / 2) ** n - rho * np.cos(t)
    return (y + 1587306.1526) / DX, (x + 2697520.1425) / DX


def destination(lat, lon, bearing, km):
    p, b, d = np.radians(lat), np.radians(bearing), np.asarray(km) * 1000 / RADIUS
    q = np.arcsin(np.sin(p) * np.cos(d) + np.cos(p) * np.sin(d) * np.cos(b))
    m = np.arctan2(np.sin(b) * np.sin(d) * np.cos(p), np.cos(d) - np.sin(p) * np.sin(q))
    return np.degrees(q), lon + np.degrees(m)


def polar_index(lat, lon, n_az=AZIMUTHS, n_r=RADII, step=8.0):
    """Patch indices for cells averaged over 3 x 2 sub-points. Azimuth 0 is true north."""
    row, col = project(lat, lon)
    r0, c0 = int(round(float(row))) - HALF, int(round(float(col))) - HALF
    az = (np.arange(n_az)[:, None] + np.array([-1, 0, 1]) / 3) * 360 / n_az
    km = (np.arange(n_r)[:, None] + np.array([0.25, 0.75])) * step
    a, k = np.broadcast_arrays(az[:, None, :, None], km[None, :, None, :])
    i, j = project(*destination(lat, lon, a, k))
    return np.rint(i).astype(int) - r0, np.rint(j).astype(int) - c0
