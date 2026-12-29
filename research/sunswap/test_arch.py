"""Orientation checks for the image pipeline, on synthetic patches."""

import unittest

import numpy as np
import torch

from .arch import DEVICE, HALF, SIZE, Net, affine, render, spin, sun_map
from .arch_evaluate import holm, weighted_aucs
from .evaluate import auc
from .geometry import AZIMUTHS, RADII, STATIONS, destination, project


def blob(station, bearing, km=120):
    """A patch whose only cloud sits at a true bearing and distance."""
    _, lat, lon, _ = STATIONS[station]
    i, j = project(*destination(lat, lon, bearing, km))
    row, col = (round(float(v)) for v in project(lat, lon))
    patch = np.zeros((1, 3, 2 * HALF + 1, 2 * HALF + 1), "u1")
    r, c = round(float(i)) - row + HALF, round(float(j)) - col + HALF
    patch[:, :, r - 3 : r + 4, c - 3 : c + 4] = 100
    centre, matrix = affine(station)
    return [torch.as_tensor(v, device=DEVICE) for v in (patch, centre[None], matrix[None])]


def bearing_of(image):
    v = (np.arange(SIZE) + 0.5) / SIZE * 2 - 1
    w = image[0, 0].cpu().numpy()
    return np.degrees(np.arctan2((w * v[None]).sum(), (w * -v[:, None]).sum())) % 360


class Frames(unittest.TestCase):
    def test_true_bearing_survives_the_map_projection(self):
        for station in STATIONS:
            for b in (0, 90, 225, 300):
                got = bearing_of(render(*blob(station, b), torch.zeros(1, device=DEVICE)))
                self.assertLess(abs((got - b + 180) % 360 - 180), 2, (station, b))

    def test_sun_frame_puts_the_sun_on_top(self):
        for b in (75.0, 280.0):
            got = bearing_of(render(*blob("dra", b), torch.tensor([b], device=DEVICE)))
            self.assertLess(abs((got + 180) % 360 - 180), 2)

    def test_map_channel_points_at_the_sun(self):
        for az in (60.0, 265.0):
            m = sun_map(torch.tensor([az], device=DEVICE), False).clamp(min=0) ** 8
            self.assertLess(abs((bearing_of(m) - az + 180) % 360 - 180), 2)
            p = sun_map(torch.tensor([az], device=DEVICE), True)[0, 0, :, 0]
            self.assertLessEqual(abs(int(p.argmax()) * 10 - az), 5)

    def test_polar_spin(self):
        x = torch.zeros(1, 3, AZIMUTHS, RADII, device=DEVICE)
        x[:, :, 27] = 1
        self.assertEqual(int(spin(x, torch.tensor([270.0], device=DEVICE))[0, 0, :, 0].argmax()), 0)

    def test_sun_frame_ignores_joint_rotation_and_offsets_agree(self):
        torch.manual_seed(0)
        x = torch.rand(2, 3, AZIMUTHS, RADII, device=DEVICE)
        az = torch.tensor([250.0, 280.0], device=DEVICE)
        net = Net("polar_vit", "sun").to(DEVICE).eval()
        with torch.no_grad():
            a = net({"x": x, "az": az})
            b = net({"x": spin(x, torch.full((2,), 40.0, device=DEVICE)), "az": az - 40})
            c, d = net({"x": x, "az": az}, 30.0), net({"x": x, "az": az + 30})
        self.assertLess((a - b).abs().max(), 1e-3)
        self.assertLess((c - d).abs().max(), 1e-3)


class Statistics(unittest.TestCase):
    def test_vectorized_auc_matches_the_first_study(self):
        rng = np.random.default_rng(0)
        y, s = (rng.random(300) < 0.3).astype(float), rng.normal(size=300).round(1)  # Rounded to force ties.
        w = rng.integers(0, 4, (20, 300)).astype(float)
        np.testing.assert_allclose(weighted_aucs(y, s, w), [auc(y, s, v) for v in w], atol=1e-12)

    def test_holm(self):
        np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
