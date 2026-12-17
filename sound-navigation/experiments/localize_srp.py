#!/usr/bin/env python3
"""Separate six-pair spherical-wave localization test. Reports only; no ROS/motion."""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sound-localization"))
from audio_utils import choose_input_device, list_input_devices
from keyphrase.audio import mic_blocks, read_wav
from srp_phat import PAIRS, SRPPhat


def numbers(text):
    try:
        values = tuple(float(v) for v in text.split(","))
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError()
        return values
    except ValueError:
        raise argparse.ArgumentTypeError("provide comma-separated finite numbers")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true")
    source.add_argument("--wav", type=Path, help="four-channel 16-bit PCM recording")
    source.add_argument("--list", action="store_true")
    ap.add_argument("--device", help="input index or unique name; use pulse on Pupper")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--width-mm", type=float, default=120)
    ap.add_argument("--depth-mm", type=float, default=234)
    ap.add_argument("--ranges", type=numbers, default=numbers("0.3,0.5,0.75,1,1.5,2,3,5,8"))
    ap.add_argument("--heights", type=numbers, default=numbers("0,0.25,0.5,0.75,1,1.5"))
    ap.add_argument("--bearing-step", type=float, default=2)
    ap.add_argument("--frame-seconds", type=float, default=0.25)
    ap.add_argument("--hop-seconds", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=0.01, help="RMS trigger; lower if voice is too quiet")
    ap.add_argument("--min-score", type=float, default=0.2)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--seconds", type=float, default=0, help="live limit; 0 until Ctrl+C")
    ap.add_argument("--record", type=Path, help="save live four-channel audio as 16-bit PCM WAV")
    ap.add_argument("--debug", action="store_true", help="print pair peaks and spherical predicted delays")
    ap.add_argument("--profile-csv", type=Path, help="overwrite this file with the latest bearing score curve")
    args = ap.parse_args(argv)
    vals = (args.frame_seconds, args.hop_seconds, args.threshold, args.seconds, args.min_score, args.min_gap)
    if not all(math.isfinite(x) for x in vals) or min(vals[:2]) <= 0 or min(vals[2:]) < 0:
        ap.error("frame/hop must be positive; thresholds and seconds nonnegative; all must be finite")
    if args.hop_seconds > args.frame_seconds:
        ap.error("hop must be no longer than frame")
    if args.record and not args.live:
        ap.error("--record requires --live")

    writer = timer = None
    stop = threading.Event()
    try:
        if args.list:
            list_input_devices()
            return 0
        if args.wav:
            pcm, rate = read_wav(args.wav)
            if pcm.shape[1] != 4:
                raise ValueError("WAV must have exactly four independent microphone channels")
            block_size = max(1, int(rate * 0.1))
            blocks = ((pcm[i:i + block_size], rate) for i in range(0, len(pcm), block_size))
        else:
            index, dev = choose_input_device(list_input_devices(), args.device)
            if int(dev["max_input_channels"]) < 4:
                raise ValueError("receiver must expose four channels; check Q mode")
            rate = args.rate
            print(f"Selected [{index}] {dev['name']} with four capture channels", file=sys.stderr)
            blocks = mic_blocks(index, 4, rate, stop=stop)
            if args.seconds:
                timer = threading.Timer(args.seconds, stop.set)
                timer.daemon = True
                timer.start()
            if args.record:
                writer = wave.open(str(args.record), "wb")
                writer.setnchannels(4)
                writer.setsampwidth(2)
                writer.setframerate(rate)
        engine = SRPPhat(rate, args.width_mm, args.depth_mm, args.ranges, args.heights, args.bearing_step)
        frame_size, hop = int(rate * args.frame_seconds), max(1, int(rate * args.hop_seconds))
        if frame_size < 256:
            raise ValueError("frame must contain at least 256 samples")
        pending, start_sample = np.empty((0, 4), np.float32), 0
        last_quiet_sample = -rate
        print(f"SRP-PHAT: 120/234 mm defaults; actual {args.width_mm:g} x {args.depth_mm:g} mm, "
              f"{len(engine.points)} candidates, six pairs; 0 front, +90 right, -90 left.\n"
              "Range/height are search candidates, not reliable distance measurements. No word filter or motion.",
              file=sys.stderr)
        for block, _ in blocks:
            if writer:
                writer.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
            pending = np.concatenate((pending, block), axis=0)
            while len(pending) >= frame_size:
                frame = pending[:frame_size]
                rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
                # Silence or a missing channel cannot constrain all six pairs.
                channel_rms = np.sqrt(np.mean(np.square(frame - frame.mean(axis=0), dtype=np.float64), axis=0))
                if rms >= args.threshold:
                    if np.any(channel_rms < 1e-7):
                        print(f"audio={start_sample / rate:.2f}s | missing/silent channel; check routing", flush=True)
                    else:
                        result = engine.estimate(frame, args.min_score, args.min_gap)
                        profile = result.pop("bearing_profile")
                        angle = f"{result['bearing_deg']:+.1f}°"
                        if result["status"] != "ok":
                            angle = f"uncertain (best {angle})"
                        print(f"audio={start_sample / rate:.2f}s | RMS={rms:.4f} | bearing={angle} | "
                              f"score={result['score']:.3f} | gap={result['gap']:.3f} | "
                              f"pairs={result['supporting_pairs']}/6 | "
                              f"rival={result['rival_bearing_deg']:+.1f}° | "
                              f"candidate range={result['horizontal_range_candidate_m']:g}m "
                              f"height={result['height_candidate_m']:g}m | {result['status']}", flush=True)
                        if args.debug:
                            print("  " + json.dumps({"pairs": [f"CH{i+1}-CH{j+1}" for i, j in PAIRS],
                                                    "peak_samples": result["pair_peak_delays_samples"],
                                                    "predicted_samples": result["predicted_delays_samples"],
                                                    "range_on_boundary": result["range_on_boundary"]}), flush=True)
                        if args.profile_csv:
                            np.savetxt(args.profile_csv, np.column_stack((engine.bearings, profile)),
                                       delimiter=",", header="bearing_right_deg,score", comments="")
                elif args.debug and start_sample - last_quiet_sample >= rate:
                    print(f"audio={start_sample / rate:.2f}s | RMS={rms:.4f} | below threshold {args.threshold:g}",
                          flush=True)
                    last_quiet_sample = start_sample
                pending = pending[hop:]
                start_sample += hop
        return 0
    except KeyboardInterrupt:
        print("Stopped SRP localization.", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"SRP localization failed: {exc}", file=sys.stderr)
        return 2
    finally:
        stop.set()
        if timer:
            timer.cancel()
        if writer:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
