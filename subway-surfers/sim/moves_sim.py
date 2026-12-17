"""Play the game's moves (surfer/moves.py, unchanged) on the simulated Pupper and measure them.

    python3 sim/moves_sim.py                 # jump and squat, 20 simulated robots each
    python3 sim/moves_sim.py --seeds 50 --run 6
    python3 sim/moves_sim.py --moves run --run 20 --jog sway   # running in place only: drift and turn

Each trial: Pupper stands, runs in place for a moment, and is told to jump (or
squat) exactly as the server tells it (Surfer.begin, then Surfer.tick 20 times a
second). Measured from the moment the move is decided ("decide") and from the
moment the game's runner starts it ("emit": the table is sent):

    jump   lift-off (all four feet off), apex time, apex height above standing,
           landing, tilt, turn, drift, falls (the controller's tilt e-stop)
    squat  lowest point and when, how far down, any foot-off (a squat must not hop)
    run    sway (sideways speed), drift, turn, how often each foot lifts

Needs PUPPER_XML and PUPPER_POLICY (pupper_sim.py), and MuJoCo (pip install mujoco).
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "surfer"))

import moves  # noqa: E402
import pose_offsets  # noqa: E402
from pupper_sim import PupperSim, SimCfg, randomized  # noqa: E402
from robot_io import REFERENCES, load_reference  # noqa: E402

TICK_S = 1.0 / 50.0   # the server's act loop (ACT_RATE)


class SimLegs:
    """The robot_io interface over a PupperSim (moves.py talks to this exactly as to RealRobot)."""

    def __init__(self, sim: PupperSim):
        self.sim = sim
        self.seconds, self.messages = {}, {}
        for name, path in REFERENCES.items():
            self.seconds[name], self.messages[name] = load_reference(path)
        self.sent: list[tuple[float, str, bool]] = []

    def send_speed(self, vx, vy, wz_deg):
        self.sim.send_speed(vx, vy, math.radians(wz_deg))

    poses = True   # False: the old reference tables (--tables)

    def uses_poses(self):
        return self.poses

    def play_move(self, name):
        if self.poses:
            ok = self.sim.play_pose(pose_offsets.message(name))
        else:
            ok = self.sim.play_reference(self.messages[name])
        self.sent.append((self.sim.t, name, ok))

    def move_seconds(self, name):
        return pose_offsets.seconds(name) if self.poses else self.seconds[name]

    def yaw_deg(self):
        return math.degrees(self.sim.yaw())


def run_in_place(cfg: SimCfg, run_s: float, jog: str = moves.JOG):
    """Running in place only, for run_s: how far Pupper wandered and turned (dict)."""
    sim = PupperSim(cfg)
    legs = SimLegs(sim)
    surfer = moves.Surfer(legs, lambda m: None, jog=jog)
    surfer.start(sim.t)
    start = None
    next_tick, end = sim.t, sim.t + run_s
    while sim.t < end and not sim.estop:
        if sim.t >= next_tick:
            surfer.tick(sim.t)
            next_tick += TICK_S
        sim.step()
        if start is None and sim.trace:
            start = sim.trace[-1]
    last = sim.trace[-1]
    c, sn = math.cos(math.radians(start.yaw)), math.sin(math.radians(start.yaw))
    dx, dy = last.x - start.x, last.y - start.y
    return {"fell": sim.estop, "forward": c * dx + sn * dy, "left": -sn * dx + c * dy,
            "drift": math.hypot(dx, dy), "turn": last.yaw - start.yaw,
            "max_turn": max(abs(s.yaw - start.yaw) for s in sim.trace)}


def run_trial(move: str, cfg: SimCfg, run_s: float = 2.0, after_s: float = 2.5, surfer_cls=None, poses=True,
              jog: str = moves.JOG):
    """One move on one simulated robot. Returns the measurements (dict)."""
    sim = PupperSim(cfg)
    legs = SimLegs(sim)
    legs.poses = poses
    shown = []   # (time, message) the game would get
    surfer = (surfer_cls or moves.Surfer)(legs, lambda m: shown.append((sim.t, m)), jog=jog)
    surfer.start(sim.t)
    stand_h = statistics.mean(s.height for s in sim.trace[-10:]) if sim.trace else float(sim.d.xpos[sim.base][2])
    next_tick = sim.t
    decided_at = None
    end = sim.t + run_s + after_s
    begin_at = sim.t + run_s
    while sim.t < end and not sim.estop:
        if sim.t >= next_tick:
            if decided_at is None and sim.t >= begin_at:
                if surfer.begin(move, sim.t):
                    decided_at = sim.t
            surfer.tick(sim.t)
            next_tick += TICK_S
        sim.step()
    tr = sim.trace
    out = {"fell": sim.estop, "decide": decided_at, "refused": sim.refused,
           "shown": [(t - decided_at if decided_at else None, m["duration"]) for t, m in shown]}
    emit_t = next((t for t, name, ok in legs.sent if name == move and ok), None)
    out["emit"] = emit_t
    if decided_at is None:
        return out
    after = [s for s in tr if s.t >= decided_at]
    before = [s for s in tr if s.t < decided_at]
    out["stand_h"] = stand_h
    out["run_sway"] = float(np.std([s.y for s in before[-50:]])) if len(before) > 10 else 0.0
    out["min_feet"] = min(s.feet_down for s in after)
    if move == "jump" and not poses:
        off = [s for s in after if s.feet_down == 0]
        apex = max(after, key=lambda s: s.height)
        out["liftoff"] = (off[0].t - decided_at) if off else None
        out["air_s"] = len(off) / PupperSim.CONTROL_HZ
        out["apex_t"] = apex.t - decided_at
        out["apex_from_table"] = apex.t - emit_t if emit_t is not None else None
        out["liftoff_from_table"] = (off[0].t - emit_t) if (off and emit_t is not None) else None
        out["apex_h"] = apex.height - stand_h
    else:
        low = min(after[: int(1.5 * PupperSim.CONTROL_HZ)], key=lambda s: s.height)
        out["low_t"] = low.t - decided_at
        out["low_from_table"] = low.t - emit_t if emit_t is not None else None
        out["depth"] = stand_h - low.height
        out["hop"] = any(s.feet_down == 0 for s in after)
        down = [s for s in after if stand_h - s.height >= 0.5 * out["depth"]]
        out["down_from"] = (down[0].t - decided_at) if down else None
        out["down_to"] = (down[-1].t - decided_at) if down else None
        out["down_to_from_table"] = (down[-1].t - emit_t) if (down and emit_t is not None) else None
    out["max_tilt"] = max(s.tilt for s in after)
    yaw0 = statistics.mean(s.yaw for s in before[-5:]) if before else after[0].yaw
    out["turn"] = after[-1].yaw - yaw0
    out["drift"] = math.hypot(after[-1].x - after[0].x, after[-1].y - after[0].y)
    out["end_tilt"] = after[-1].tilt
    return out


def summarise(move, results, poses=True):
    n = len(results)
    falls = sum(r["fell"] for r in results)
    print(f"\n{move}: {n} robots, falls {falls}")

    def stat(key, scale=1.0, fmt="%.2f"):
        vals = [r[key] * scale for r in results if r.get(key) is not None]
        if not vals:
            return "-"
        return (fmt % statistics.median(vals)) + " (" + (fmt % min(vals)) + ".." + (fmt % max(vals)) + ")"

    if results and results[0].get("emit") is not None:
        lead = [r["emit"] - r["decide"] for r in results if r.get("emit")]
        print("  table sent after deciding (s):", "%.2f" % statistics.median(lead))
    keys = (["liftoff", "apex_t", "liftoff_from_table", "apex_from_table", "air_s", ("apex_h", 100, "%.1f")]
            if move == "jump" and not poses else
            ["down_from", "low_t", "low_from_table", "down_to", "down_to_from_table", ("depth", 100, "%.1f")])
    for k in keys + [("max_tilt", 1, "%.0f"), ("turn", 1, "%.0f"), ("drift", 100, "%.0f"), ("end_tilt", 1, "%.0f")]:
        key, scale, fmt = (k, 1.0, "%.2f") if isinstance(k, str) else k
        print(f"  {key:10s} {stat(key, scale, fmt)}")
    if move == "squat" or poses:
        print("  hopped (a foot-off):", sum(r.get("hop", False) for r in results))
    print("  fewest feet down:", min(r.get("min_feet", 4) for r in results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--run", type=float, default=2.0, help="s of running in place before the move")
    ap.add_argument("--moves", default="jump,squat")
    ap.add_argument("--tables", action="store_true", help="the old reference tables instead of knee bends")
    ap.add_argument("--jog", choices=["twist", "sway"], default=moves.JOG, help="how to run in place (moves.JOG)")
    args = ap.parse_args()
    poses = not args.tables
    for move in args.moves.split(","):
        if move == "run":
            results = [run_in_place(randomized(s), args.run, args.jog) for s in range(args.seeds)]
            print(f"\nrun in place ({args.jog}) for {args.run:.0f} s: {len(results)} robots, falls {sum(r['fell'] for r in results)}")
            for key, scale, unit in (("forward", 100, "cm"), ("left", 100, "cm"), ("drift", 100, "cm"),
                                     ("turn", 1, "deg"), ("max_turn", 1, "deg")):
                vals = [r[key] * scale for r in results]
                print(f"  {key:9s} median {statistics.median(vals):6.1f} {unit}  ({min(vals):.1f} .. {max(vals):.1f})")
            continue
        results = [run_trial(move, randomized(s), args.run + 0.037 * s % 0.75, poses=poses, jog=args.jog)
                   for s in range(args.seeds)]
        summarise(move, results, poses)


if __name__ == "__main__":
    main()
