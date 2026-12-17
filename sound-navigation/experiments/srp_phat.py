"""Near-field SRP-PHAT over a fixed grid. Pure NumPy; no audio devices or ROS.

Coordinates: x right, y back, z up. Bearing 0 front, positive right.
Ranges below are horizontal distances from the array center, not slant ranges.
"""
from itertools import combinations

import numpy as np

PAIRS = tuple(combinations(range(4), 2))
SOUND_SPEED = 343.0


def rectangle(width_mm=120.0, depth_mm=234.0):
    w, d = width_mm / 2000.0, depth_mm / 2000.0
    return np.array([[-w, -d, 0], [w, -d, 0], [-w, d, 0], [w, d, 0]])


def spherical_delays(points, microphones, sample_rate):
    """Observed delay t_j - t_i, in samples, for each candidate and each pair."""
    distances = np.linalg.norm(np.asarray(points)[:, None, :] - microphones[None, :, :], axis=2)
    return np.array([(distances[:, j] - distances[:, i]) * sample_rate / SOUND_SPEED
                     for i, j in PAIRS])


class SRPPhat:
    def __init__(self, sample_rate=48000, width_mm=120.0, depth_mm=234.0,
                 ranges=(0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8),
                 heights=(0, 0.25, 0.5, 0.75, 1, 1.5), bearing_step=2.0,
                 low_hz=250.0, high_hz=4000.0, interpolation=4):
        finite_positive = (sample_rate, width_mm, depth_mm, bearing_step, interpolation)
        if not all(np.isfinite(v) and v > 0 for v in finite_positive):
            raise ValueError("rate, dimensions, bearing step, and interpolation must be positive and finite")
        if bearing_step > 10 or interpolation != int(interpolation):
            raise ValueError("bearing step must be <= 10 degrees and interpolation an integer")
        self.ranges, self.heights = np.unique(ranges), np.unique(heights)
        if (self.ranges.ndim != 1 or self.heights.ndim != 1 or not len(self.ranges)
                or not len(self.heights) or not np.all(np.isfinite(self.ranges))
                or not np.all(np.isfinite(self.heights)) or np.any(self.ranges <= 0)
                or np.any(self.heights < 0)):
            raise ValueError("ranges must be positive; heights must be nonnegative; both must be finite lists")
        if not 0 < low_hz < high_hz < sample_rate / 2:
            raise ValueError("need 0 < low frequency < high frequency < Nyquist")
        self.rate, self.low_hz, self.high_hz = sample_rate, low_hz, high_hz
        self.interpolation = int(interpolation)
        self.microphones = rectangle(width_mm, depth_mm)
        self.bearings = np.arange(-180.0, 180.0, bearing_step)
        self.shape = (len(self.bearings), len(self.ranges), len(self.heights))
        if np.prod(self.shape) > 250000:
            raise ValueError("search grid too large; increase bearing step or use fewer ranges/heights")
        angles, radii, z = np.meshgrid(np.radians(self.bearings), self.ranges, self.heights, indexing="ij")
        self.points = np.column_stack((radii.ravel() * np.sin(angles.ravel()),
                                      -radii.ravel() * np.cos(angles.ravel()), z.ravel()))
        self.delays = spherical_delays(self.points, self.microphones, sample_rate)
        self.limits = np.array([np.linalg.norm(self.microphones[j] - self.microphones[i])
                                * sample_rate / SOUND_SPEED for i, j in PAIRS])

    def correlations(self, frame):
        """Keep the full GCC curve inside each pair's own physical lag bound."""
        frame = np.array(frame, dtype=np.float64, copy=True)
        if frame.ndim != 2 or frame.shape[1] != 4 or len(frame) < 256:
            raise ValueError("need a frame of at least 256 samples and exactly four channels")
        if not np.all(np.isfinite(frame)):
            raise ValueError("audio contains NaN or infinity")
        frame -= np.mean(frame, axis=0)
        frame *= np.hanning(len(frame))[:, None]
        fft_size = 1 << (2 * len(frame) - 1).bit_length()
        spectrum = np.fft.rfft(frame, n=fft_size, axis=0)
        freqs = np.fft.rfftfreq(fft_size, 1.0 / self.rate)
        band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        curves = []
        for k, (i, j) in enumerate(PAIRS):
            cross = spectrum[:, j] * np.conj(spectrum[:, i])
            cross /= np.maximum(np.abs(cross), 1e-12)
            cross[~band] = 0
            # Zero padding in frequency interpolates the time-domain correlation.
            correlation = np.fft.irfft(cross, n=fft_size * self.interpolation) * self.interpolation
            bound = int(np.ceil(self.limits[k] * self.interpolation))
            indexes = np.arange(-bound, bound + 1)
            lags = indexes / self.interpolation
            values = correlation[indexes % len(correlation)]
            physical = np.abs(lags) <= self.limits[k] + 1e-9
            scale = max(float(np.max(np.abs(values[physical]))), 1e-12)
            curves.append((lags, values / scale))
        return curves

    def estimate(self, frame, min_score=0.2, min_gap=0.05):
        curves = self.correlations(frame)
        pair_scores = np.array([np.interp(self.delays[k], lag, curve)
                                for k, (lag, curve) in enumerate(curves)])
        scores = np.mean(pair_scores, axis=0)
        profile = scores.reshape(self.shape).max(axis=(1, 2))
        best = int(np.argmax(scores))
        ai, ri, hi = np.unravel_index(best, self.shape)
        bearing = float(self.bearings[ai])
        separation = np.abs((self.bearings - bearing + 180) % 360 - 180)
        # Nearby grid points are the same broad directional peak, not rivals.
        rivals = separation >= 20.0
        second_ai = int(np.argmax(np.where(rivals, profile, -np.inf)))
        best_score, second_score = float(scores[best]), float(profile[second_ai])
        gap = max(0.0, (best_score - second_score) / max(abs(best_score), 1e-12))
        status = "ok" if best_score >= min_score and gap >= min_gap else (
            "low_score" if best_score < min_score else "ambiguous")
        peaks = []
        for k, (lag, curve) in enumerate(curves):
            allowed = np.abs(lag) <= self.limits[k] + 1e-9
            peaks.append(float(lag[np.argmax(np.where(allowed, curve, -np.inf))]))
        return {"bearing_deg": bearing, "status": status, "score": best_score, "gap": gap,
                "rival_bearing_deg": float(self.bearings[second_ai]),
                "supporting_pairs": int(np.sum(pair_scores[:, best] >= 0.6)),
                "horizontal_range_candidate_m": float(self.ranges[ri]),
                "height_candidate_m": float(self.heights[hi]),
                "range_on_boundary": ri in (0, len(self.ranges) - 1),
                "predicted_delays_samples": self.delays[:, best].tolist(),
                "pair_peak_delays_samples": peaks, "bearing_profile": profile}
