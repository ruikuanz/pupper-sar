#!/usr/bin/env python3
"""Experimental 3D source position/range from four synchronized microphone channels.

Unlike localize_angle.py, this uses spherical-wave distance differences. It assumes
the source is in the half-space above the microphone plane. Range becomes poorly
observable as the source gets far away compared with the small microphone array.
"""
from __future__ import annotations

import argparse
import queue
import sys

import numpy as np
import sounddevice as sd

from audio_utils import choose_input_device, list_input_devices


SOUND_SPEED = 343.0


def gcc_phat_windowed(first: np.ndarray, second: np.ndarray, sample_rate: int,
                      max_delay_seconds: float) -> float:
    """Estimate tau=t_second-t_first in samples, with a Hann window and speech band."""
    # Work on copies: applying the window in place must not alter the shared
    # frame before the next channel is correlated against CH1.
    first = np.array(first, dtype=np.float64, copy=True)
    second = np.array(second, dtype=np.float64, copy=True)
    first -= np.mean(first)
    second -= np.mean(second)
    window = np.hanning(len(first))
    first *= window
    second *= window
    fft_size = 1 << (2 * len(first) - 1).bit_length()
    spectrum_first = np.fft.rfft(first, n=fft_size)
    spectrum_second = np.fft.rfft(second, n=fft_size)
    cross_power = spectrum_second * np.conj(spectrum_first)
    magnitude = np.abs(cross_power)
    cross_power /= np.maximum(magnitude, 1e-12)
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    cross_power[(frequencies < 200.0) | (frequencies > min(4000.0, sample_rate / 2.0))] = 0.0
    correlation = np.fft.irfft(cross_power, n=fft_size)
    max_lag = min(int(np.ceil(max_delay_seconds * sample_rate)), len(first) - 1)
    lags = np.arange(-max_lag, max_lag + 1, dtype=int)
    bounded = correlation[np.mod(lags, fft_size)]
    peak = int(np.argmax(bounded))
    fraction = 0.0
    if 0 < peak < len(bounded) - 1:
        left, center, right = bounded[peak - 1:peak + 2]
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-12:
            fraction = float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))
    return float(np.clip(float(lags[peak]) + fraction,
                         -max_delay_seconds * sample_rate,
                         max_delay_seconds * sample_rate))


def solve_position(delay_samples: np.ndarray, sample_rate: int, positions_xy: np.ndarray,
                   condition_limit: float = 1000.0) -> dict:
    """Solve spherical TDOA for source (x right, y back, z above) and range from array center.

    `delay_samples[i]` is t_(channel i+2)-t_CH1 for channels CH2, CH3, CH4.
    Squaring the exact range equations gives a linear solve for source x, y and
    the source-to-CH1 range r1. Height follows from the 3D range equation.
    """
    delays = np.asarray(delay_samples, dtype=np.float64)
    positions = np.asarray(positions_xy, dtype=np.float64)
    p0 = positions[0]
    delta = SOUND_SPEED * delays / sample_rate  # r_i - r_1 in meters
    other = positions[1:]
    displacement = other - p0
    # 2*dp_x*x + 2*dp_y*y + 2*delta*r1 = |p_i|^2-|p_1|^2-delta^2
    matrix = np.column_stack((2.0 * displacement, 2.0 * delta))
    rhs = np.sum(other * other, axis=1) - float(np.dot(p0, p0)) - delta * delta
    condition = float(np.linalg.cond(matrix))
    solution, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    x, y, r1 = map(float, solution)

    z_squared = r1 * r1 - (x - p0[0]) ** 2 - (y - p0[1]) ** 2
    predicted = np.linalg.norm(np.array([x, y])[None, :] - positions, axis=1)
    # For z >= 0, add the solved height to each planar mic distance.
    if z_squared >= 0:
        z = float(np.sqrt(z_squared))
        predicted = np.sqrt(predicted * predicted + z * z)
        geometry_ok = True
    elif z_squared >= -0.02 ** 2:
        z = 0.0
        geometry_ok = True
    else:
        z = float("nan")
        geometry_ok = False

    residual_samples = float(np.sqrt(np.mean(((predicted[1:] - predicted[0]) - delta) ** 2))
                             * sample_rate / SOUND_SPEED) if geometry_ok else float("inf")
    distance = float(np.sqrt(x * x + y * y + z * z)) if geometry_ok else float("nan")
    bearing = float(np.degrees(np.arctan2(x, -y))) if geometry_ok and (abs(x) + abs(y) > 1e-9) else float("nan")
    return {
        "x_m": x, "y_back_m": y, "z_m": z, "distance_m": distance,
        "bearing_right_deg": bearing, "condition": condition,
        "residual_samples": residual_samples, "geometry_ok": geometry_ok,
        "range_reliable": geometry_ok and condition <= condition_limit and residual_samples <= 2.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="input device index or unique name fragment")
    parser.add_argument("--rate", type=int, default=48000)
    parser.add_argument("--width-mm", type=float, default=120.0)
    parser.add_argument("--height-mm", type=float, default=234.0)
    parser.add_argument("--threshold", type=float, default=0.01, help="event RMS threshold, linear 0–1")
    parser.add_argument("--frame-seconds", type=float, default=0.35)
    parser.add_argument("--condition-limit", type=float, default=1000.0,
                        help="above this matrix condition number, mark range unreliable")
    args = parser.parse_args()
    if min(args.rate, args.width_mm, args.height_mm, args.frame_seconds, args.condition_limit) <= 0:
        parser.error("rate, array dimensions, frame duration, and condition limit must be positive")
    if args.threshold < 0:
        parser.error("--threshold cannot be negative")

    devices = list_input_devices()
    if not devices:
        return 1
    try:
        device_index, device = choose_input_device(devices, args.device)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    channels = int(device["max_input_channels"])
    print(f"\nSelected [{device_index}] {device['name']} with {channels} input channel(s).")
    if channels < 4:
        print("Position estimation requires four USB capture channels; set the Mic 3 receiver to Q mode.", file=sys.stderr)
        return 1

    width, height = args.width_mm / 1000.0, args.height_mm / 1000.0
    # x increases to the right; y increases toward the back. Mic plane is z=0.
    positions = np.array([[-width / 2, -height / 2], [width / 2, -height / 2],
                          [-width / 2, height / 2], [width / 2, height / 2]], dtype=np.float64)
    diagonal = float(np.linalg.norm([width, height]))
    max_delay = diagonal / SOUND_SPEED
    frame_size = max(256, int(round(args.frame_seconds * args.rate)))
    hop_size = max(1, int(round(0.10 * args.rate)))
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    statuses: list[str] = []

    def callback(indata, frames, timing, status):
        if status:
            statuses.append(str(status))
        audio_queue.put(indata.copy())

    print("\nExperimental 3D TDOA range mode; no ROS or movement commands.")
    print("Layout: CH1 front-left, CH2 front-right, CH3 back-left, CH4 back-right.")
    print(f"Array: {args.width_mm:.0f} × {args.height_mm:.0f} mm; assumed source is above the mic plane.")
    print("Range comes from wavefront curvature, not loudness. Far-away range may be unobservable.")
    print("Each output includes a geometry condition number and timing residual; low-confidence range is labeled.")
    print("Press Ctrl+C to stop.\n")

    rolling = np.empty((0, 4), dtype=np.float32)
    samples_since_estimate = 0
    armed = True
    try:
        with sd.InputStream(device=device_index, channels=4, samplerate=args.rate,
                            blocksize=1024, dtype="float32", callback=callback):
            while True:
                try:
                    block = audio_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                rolling = np.concatenate((rolling, block), axis=0)
                if len(rolling) > frame_size:
                    rolling = rolling[-frame_size:]
                samples_since_estimate += len(block)
                if len(rolling) < frame_size or samples_since_estimate < hop_size:
                    continue
                samples_since_estimate %= hop_size
                frame = rolling.astype(np.float64, copy=False)
                rms = float(np.sqrt(np.mean(frame * frame)))
                if rms < args.threshold * 0.65:
                    armed = True
                    continue
                if rms < args.threshold or not armed:
                    continue

                delays = np.array([
                    gcc_phat_windowed(frame[:, 0], frame[:, channel], args.rate, max_delay)
                    for channel in range(1, 4)
                ])
                estimate = solve_position(delays, args.rate, positions, args.condition_limit)
                print(f"RMS={rms:.4f} | delays vs CH1=[{delays[0]:+.2f}, {delays[1]:+.2f}, {delays[2]:+.2f}] samples | "
                      f"bearing={estimate['bearing_right_deg']:+.1f}° (right +) | "
                      f"position x={estimate['x_m']:+.2f} m, back={estimate['y_back_m']:+.2f} m, "
                      f"height={estimate['z_m']:.2f} m | range={estimate['distance_m']:.2f} m | "
                      f"condition={estimate['condition']:.0f} | residual={estimate['residual_samples']:.2f} samples | "
                      f"range={'OK' if estimate['range_reliable'] else 'LOW CONFIDENCE'}", flush=True)
                if not estimate["geometry_ok"]:
                    print("  Delays have no plausible source above the array plane; timing offsets/reflections may dominate.")
                elif not estimate["range_reliable"]:
                    print("  Range is poorly constrained by this array and these delays; do not use it for navigation yet.")
                armed = False
    except KeyboardInterrupt:
        print("\nStopped position estimation.")
    except Exception as exc:
        print(f"Could not start four-channel input: {exc}", file=sys.stderr)
        print("Check microphone permission, USB data connection, and receiver Q mode.")
        return 1
    if statuses:
        print(f"Audio stream status: {', '.join(statuses[-3:])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
