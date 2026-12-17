#!/usr/bin/env python3
"""A simulated room for the sound-navigation side demo (stepper.py): a sound source that moves, a sound module
that reports noisy bearings (and sometimes echoes), and a Pupper whose legs follow the commands late and slower
than commanded. NOT PART OF THE SEARCH-AND-RESCUE DEMO.

    python3 room_sim.py                       one run, printed step by step
    python3 room_sim.py --runs 50             many seeds: how close Pupper gets after each move of the source

The source sits still, then jumps to a new place every --move-every seconds (someone walks round the room with
the speaker). Pupper is judged by how far it is from the source just before each jump.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stepper import Settings, Stepper, wrap  # noqa: E402

DT = 0.05
FACTOR = 0.53            # the legs' real speed / commanded (measured once on the floor, 26 Nov)


def run(seed: int, settings: Settings | None = None, minutes: float = 4.0, move_every: float = 60.0,
        noise_deg: float = 8.0, echo_p: float = 0.15, call_every: float = 2.0, verbose: bool = False) -> dict:
    rng = random.Random(seed)
    st = Stepper(settings or Settings())
    x, y, yaw = 0.0, 0.0, rng.uniform(-math.pi, math.pi)
    vx = wz = 0.0
    src = (rng.uniform(-3, 3), rng.uniform(-3, 3))
    t, next_call, next_move, pending = 0.0, 1.0, move_every, []
    before_move, path = [], []
    while t < minutes * 60.0:
        if t >= next_move:
            before_move.append(math.hypot(src[0] - x, src[1] - y))
            src = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            next_move += move_every
            if verbose:
                print("%6.1f  the source moves to (%.1f, %.1f)" % (t, *src))
        if t >= next_call:                       # a call; the module reports it about 0.4 s later
            next_call = t + call_every
            if rng.random() < 0.85:
                true = math.degrees(-wrap(math.atan2(src[1] - y, src[0] - x) - yaw))   # positive right
                b = true + rng.gauss(0.0, noise_deg)
                if rng.random() < echo_p:
                    b += rng.choice((-1, 1)) * rng.uniform(30.0, 90.0)
                pending.append((t + 0.4, b))
        for tb, b in [p for p in pending if p[0] <= t]:
            st.bearing(t, b, 1.0)
        pending = [p for p in pending if p[0] > t]
        cmd, events = st.tick(t, yaw)
        if verbose:
            for name, det in events:
                print("%6.1f  %-15s %s   at (%.2f, %.2f), %.1f m from the source" % (
                    t, name, det, x, y, math.hypot(src[0] - x, src[1] - y)))
        k = min(1.0, DT / 0.3)                   # the legs follow about 0.3 s late
        vx += (cmd[0] * FACTOR - vx) * k
        wz += (cmd[2] - wz) * k
        yaw = wrap(yaw + wz * DT)
        x += vx * math.cos(yaw) * DT
        y += vx * math.sin(yaw) * DT
        path.append((x, y))
        t += DT
    before_move.append(math.hypot(src[0] - x, src[1] - y))
    return {"steps": st.steps, "dist_before_move": before_move}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agree", type=int, default=1)
    ap.add_argument("--move-every", type=float, default=60.0)
    a = ap.parse_args()
    s = Settings(agree=a.agree)
    if a.runs == 1:
        r = run(a.seed, s, move_every=a.move_every, verbose=True)
        print("steps %d; metres from the source just before each move: %s" % (
            r["steps"], ", ".join("%.2f" % d for d in r["dist_before_move"])))
        return
    d = [x for k in range(a.runs) for x in run(a.seed + k, s, move_every=a.move_every)["dist_before_move"]]
    print("%d runs, %d moves of the source: metres from it just before it moved: median %.2f, 90th percentile %.2f, "
          "within 1 m: %d%%" % (a.runs, len(d), statistics.median(d), sorted(d)[int(0.9 * len(d))],
                                round(100 * sum(x <= 1.0 for x in d) / len(d))))


if __name__ == "__main__":
    main()
