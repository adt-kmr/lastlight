"""Synthetic checks. No network or downloaded data."""

import unittest

import numpy as np
import torch

from .data import label
from .fetch import MARGIN, parse, schedule
from .geometry import AZIMUTHS, HALF, RADII, STATIONS, destination, polar_index, project
from .models import MODELS, Sun, mirror, placebo_loss, take, turn


def field(n=4):
    torch.manual_seed(0)
    return torch.rand(n, 3, AZIMUTHS, RADII), torch.tensor([245.0, 270.0, 300.0, 92.5])[:n]


class Geometry(unittest.TestCase):
    def test_swap_moves_the_sun_across_north(self):
        plan = schedule("bon", 2023)
        rise, low = plan[plan[:, 1] == 0], plan[plan[:, 1] == 1]
        self.assertTrue((rise[:, 3] < 180).all() and (low[:, 3] > 180).all())
        self.assertEqual(len(plan), 730)
        self.assertLess(np.abs(plan[:, 4] - 4).max(), 0.2)
        self.assertGreater(np.ptp(low[:, 3]), 50)

    def test_polar_grid_points_the_right_way(self):
        for name, (_, lat, lon, _) in STATIONS.items():
            i, j = polar_index(lat, lon)
            self.assertEqual(i.shape[:2], (AZIMUTHS, RADII))
            self.assertTrue(i.min() >= 0 and i.max() <= 2 * HALF, name)
            self.assertGreater(i[0, -1].mean(), HALF + 55)  # North increases the row.
            self.assertGreater(j[9, -1].mean(), HALF + 55)  # East increases the column.

    def test_destination_east(self):
        lat, lon = destination(0.0, 0.0, 90.0, 111.195)
        self.assertAlmostEqual(float(lon), 1.0, places=3)


class Labels(unittest.TestCase):
    def test_window_flags_and_threshold(self):
        plan = np.array([[0, 1, 0, 270, 4, -300, 300.0]])
        m = np.zeros((1, 2 * MARGIN + 1, 5))
        m[0, :, 0] = 900  # Bright outside the window must not count.
        m[0, MARGIN - 5 : MARGIN + 6, 0] = 100
        mean, share = label(plan, m)
        self.assertAlmostEqual(mean[0], 100)
        self.assertEqual(share[0], 1)
        m[0, MARGIN - 5 : MARGIN, 1] = 1
        self.assertAlmostEqual(label(plan, m)[1][0], 6 / 11)

    def test_parse_skips_partial_rows(self):
        row = " 2021 150  5 30  7 57  7.950 111.57" + "    -2.0 0" * 20
        got = parse((row[5:] + "\n" + row + "\n").encode())
        self.assertEqual(len(got), 1)


class Symmetry(unittest.TestCase):
    def test_joint_rotation(self):
        x, az = field()
        bins = torch.tensor([3, 11, 20, 35])
        for name in ("local", "orbit", "ray", "sun", "ocn", "sun_m", "ocn_m", "orbit_m"):
            model = MODELS[name]().eval()
            with torch.no_grad():
                a, b = model(x, az), model(turn(x, bins), (az + 10 * bins) % 360)
            self.assertLess((a - b).abs().max(), 1e-4, name)

    def test_mirror_symmetry(self):
        x, az = field()
        for name in ("orbit_m", "sun_m", "ocn_m"):
            model = MODELS[name]().eval()
            with torch.no_grad():
                self.assertLess((model(x, az) - model(mirror(x, 2), -az % 360)).abs().max(), 1e-4, name)

    def test_blind_models_have_flat_profiles(self):
        x, az = field()
        with torch.no_grad():
            for name in ("local", "orbit"):
                self.assertLess(MODELS[name]().eval().profile(x, az).std(1).max(), 1e-4)

    def test_profile_matches_turned_weather(self):
        x, az = field()
        with torch.no_grad():
            for name in ("sun", "ocn"):
                m = MODELS[name]().eval()
                self.assertLess((m.profile(x, az) - super(Sun, m).profile(x, az)).abs().max(), 1e-4)

    def test_centred_curve_and_placebo_bound(self):
        x, az = field()
        m = MODELS["ocn"]().eval()
        y = torch.tensor([0.0, 1, 1, 0])
        with torch.no_grad():
            z = m.encoder(x)
            pooled = torch.cat([z.mean(1), z.amax(1)], 1)
            self.assertLess((m.curve(x).mean(1) - m.orbit(pooled)).abs().max(), 1e-5)
            flat = torch.ones(4, AZIMUTHS, 1) * 0.7
            self.assertAlmostEqual(float(placebo_loss(flat, az, y)), 0, places=5)
            sharp = torch.full((1, AZIMUTHS, 1), -30.0)
            sharp[0, 27] = 30
            self.assertAlmostEqual(float(-placebo_loss(sharp, torch.tensor([270.0]), torch.ones(1))),
                                   float(np.log(AZIMUTHS)), places=4)

    def test_take_wraps(self):
        v = torch.arange(AZIMUTHS).float()[None, :, None]
        self.assertAlmostEqual(float(take(v, torch.tensor([355.0]))), 17.5, places=4)


if __name__ == "__main__":
    unittest.main()
