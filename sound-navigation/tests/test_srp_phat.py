"""Spherical source tests with real GCC computation, no microphone or ROS needed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from srp_phat import PAIRS, SRPPhat, spherical_delays
from dji_synth import recording


def angular_error(a, b):
    return abs((a - b + 180) % 360 - 180)


class SRPTests(unittest.TestCase):
    def setUp(self):
        self.engine = SRPPhat(sample_rate=16000, ranges=(0.3, 0.5, 1, 2, 5), heights=(0, 0.5, 1))

    def frame(self, bearing, horizontal=1, height=0, seed=10):
        distance = np.hypot(horizontal, height)
        elevation = np.degrees(np.arctan2(height, horizontal))
        return recording(bearing, range_m=distance, elevation_deg=elevation, rate=16000,
                         lead_s=0.05, gap_s=0.05, noise=0.00001, seed=seed)

    def test_all_quadrants_and_wraparound(self):
        for bearing in (0, 90, -90, -180, 178, 44, -126):
            with self.subTest(bearing=bearing):
                result = self.engine.estimate(self.frame(bearing))
                self.assertLessEqual(angular_error(result["bearing_deg"], bearing), 4)
                self.assertEqual(result["status"], "ok")

    def test_elevated_nearby_source(self):
        result = self.engine.estimate(self.frame(-50, horizontal=0.5, height=0.5))
        self.assertLessEqual(angular_error(result["bearing_deg"], -50), 4)
        self.assertEqual(result["status"], "ok")

    def test_near_field_does_not_require_planar_closure(self):
        bearing, radius = 44, 0.3
        a = np.radians(bearing)
        point = np.array([[radius * np.sin(a), -radius * np.cos(a), 0]])
        delays = spherical_delays(point, self.engine.microphones, self.engine.rate)[:, 0]
        # Three CH1-referenced delays do not add in this spherical example.
        residual_at_48k = (delays[2] - delays[0] - delays[1]) * 3
        self.assertGreater(abs(residual_at_48k), 3)
        result = self.engine.estimate(self.frame(bearing, horizontal=radius))
        self.assertLessEqual(angular_error(result["bearing_deg"], bearing), 4)

    def test_physical_limits_and_six_pairs(self):
        self.assertEqual(len(PAIRS), 6)
        self.assertTrue(np.all(np.abs(self.engine.delays) <= self.engine.limits[:, None] + 1e-9))
        self.assertLess(self.engine.limits[0], self.engine.limits[2])

    def test_flat_score_profile_is_ambiguous(self):
        curves = [(np.linspace(-bound - 1, bound + 1, 200), np.ones(200))
                  for bound in self.engine.limits]
        with patch.object(self.engine, "correlations", return_value=curves):
            result = self.engine.estimate(np.zeros((1024, 4)))
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["gap"], 0)

    def test_silence_and_bad_frames(self):
        result = self.engine.estimate(np.zeros((1024, 4)))
        self.assertEqual(result["status"], "low_score")
        with self.assertRaises(ValueError):
            self.engine.estimate(np.zeros((1024, 2)))
        with self.assertRaises(ValueError):
            self.engine.estimate(np.full((1024, 4), np.nan))

    def test_rejects_invalid_geometry_and_grid(self):
        for kwargs in ({"width_mm": 0}, {"ranges": (0,)}, {"heights": (-1,)},
                       {"bearing_step": 20}, {"interpolation": 1.5}, {"sample_rate": 4000}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SRPPhat(**kwargs)


if __name__ == "__main__":
    unittest.main()
