#!/usr/bin/env python3
"""The whole demo run, in two dimensions, on a laptop.

    python3 sim/course_sim.py                  one run, printed
    python3 sim/course_sim.py --runs 100       how often it ends in front of the cover
    python3 sim/course_sim.py --moe 8          with a worse sound module (margin of error, degrees)
    python3 sim/course_sim.py --runs 100 --sigma 10 --echo 0.3 --drop 0.6    a harsh room

What is real and what is a stand-in:

    real      the mission (nav/mission.py), the position estimate and the line following;
              terrain agility's state machine and steering (terrain-agility/terrain/state_machine.py),
              fed a range scan cast geometrically with the camera's field of view
    stand-in  the sound module: one bearing per cry, or none (missed); the true bearing plus noise, or an
              echo 30-90 degrees off, half of them from one wall of the room (so echoes repeat, as in a room)
              the walk (follows the mux's command with a lag and a speed error the mission does not know)
              the IMU (true yaw plus a slow drift)
              the dodge node (sees a ball late in its flight, bursts across its path, then recovers)
              the survivor, the throwers and the operator (the script in "Demo instructions"): when Pupper
              has stopped at the cover the operator presses Found; stopped at anything else, they take it
              away (Pupper walks on by itself once the lane is clear)

So it checks the logic that strings the components together: zones, the line, step and listen, the
second listen, who has the legs, when the reflexes are switched on. It says nothing about perception,
real sound in a real room, or the legs.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TERRAIN = ROOT.parent / "terrain-agility"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TERRAIN))
sys.path.insert(0, str(TERRAIN / "sim"))

from nav import events as EV  # noqa: E402
from nav.board import Board  # noqa: E402
from nav.config import DemoConfig, load_config  # noqa: E402
from nav.heading import wrap  # noqa: E402
from nav.mission import ARRIVE, IDLE, REFIX, RESCUE, ZONE1, ZONE2, Mission  # noqa: E402
from avoid_sim import Rect, to_obstacles  # noqa: E402  (terrain-agility/sim)
from terrain import state_machine as SM  # noqa: E402

DT = 0.05
MUX_ORDER = ["/teleop_cmd_vel", "/dodge_cmd_vel", "/terrain_cmd_vel", "/nav_cmd_vel"]
MUX_TIMEOUT = 0.5
BODY_HALF_X, BODY_HALF_Y = 0.20, 0.12       # the box a ball has to miss
BALL_R = 0.037
CAMERA_X = 0.145


@dataclass
class SimOptions:
    seed: int = 0
    start_yaw_deg: float | None = None      # which way Pupper faces on the start mark; None = random
    moe_deg: float | None = None            # the sound module's margin of error; None = the config's
    sigma_deg: float | None = None          # bearing noise, one standard deviation; None = half the margin of error
    # Real takes (29 Nov): echoes 30-90 degrees off are common, and the same wall answers again and again.
    echo_p: float = 0.15                    # chance that a bearing is an echo, 30-90 degrees off the true direction
    echo_wall: float = 0.5                  # of those, the share that come from one wall (one direction per room)
    # localize_angle.py locates a sound once and then waits for quiet: one bearing per cry.
    # In synthetic quiet-room recordings about 40 % of them fail the bridge's checks (README.md).
    per_cry: int = 1                        # bearings the sound module reports for one cry
    drop_p: float = 0.4                     # chance that a cry gives no usable bearing
    call_every_s: float = 5.0               # the survivor's "Help!" rhythm (Demo instructions, 2026-11-29)
    speed_factor: float = 0.92              # true walking speed / what the mission believes (reckon.forward_factor)
    walk_lag: float = 0.25
    yaw_drift_deg_min: float = 1.5          # IMU drift
    # Things in the way on the first stretch, for the sim only (the demo course has none, nav knows of none):
    # {"near": m from the start mark, "depth": along the line, "width": across it}. All tall: Pupper stops in
    # front of one, and the operator takes it away and presses Resume.
    obstacles: list = field(default_factory=list)
    throws: bool = True
    # The sim stands in for the team: "projectiles" when Pupper passes the first markers, "projectiles over"
    # at the last (only with gauntlet.team_signal; the buttons and `pupper throws on|off` work as well).
    team_signals: bool = True
    volley: int = 4                         # with gauntlet.stand_for_throws: balls thrown before "projectiles over"
    throw_gap_s: float = 3.0
    flight_s: float = 1.0
    aim_sigma: float = 0.12                 # m, how well the throwers hit where Pupper is
    dodge_react_s: float = 0.55             # the dodge node moves this long before the ball would land
    survivor_calls: bool = True
    # The team's cue since 2026-11-29: keep calling every 5 s while Pupper walks (it listens at its stops)
    keeps_calling: bool = True
    second_call: bool = True
    operator: bool = True                   # the operator presses Found at the cover (Resume after clearing anything else)
    operator_wait_s: float = 3.0            # this long after Pupper has stopped


class CourseSim:
    def __init__(self, cfg: DemoConfig | None = None, opt: SimOptions | None = None, motion: bool = True):
        self.cfg = cfg or DemoConfig()
        self.opt = opt or SimOptions()
        self.rng = random.Random(self.opt.seed)
        self.np_rng = np.random.default_rng(self.opt.seed)
        c = self.cfg.course
        self.board = Board(self.cfg)
        self.mission = Mission(self.cfg, motion=motion)
        self.t = 0.0
        yaw0 = self.opt.start_yaw_deg if self.opt.start_yaw_deg is not None else self.rng.uniform(-180.0, 180.0)
        self.pose = np.array([0.0, 0.0, math.radians(yaw0)])        # truth, course frame
        self.vel = np.zeros(3)
        self.imu_offset = self.rng.uniform(-math.pi, math.pi)       # the IMU's zero is wherever it woke up
        self.imu_drift = 0.0
        self.path = [(0.0, 0.0)]
        self.survivor = (c.cover_near + 0.45, 0.0)
        # the wall that answers: one direction (course frame) per room, 30-90 degrees off the survivor's
        self.wall = math.radians(self.rng.choice((-1, 1)) * self.rng.uniform(30.0, 90.0))
        # Anything laid in the way (SimOptions.obstacles), then the cover.
        self.rects = [Rect(float(ob["near"]) + float(ob["depth"]) / 2, 0.0, float(ob["depth"]), float(ob["width"]))
                      for ob in self.opt.obstacles]
        self.laid = [dict(ob) for ob in self.opt.obstacles]            # still in the room (the operator may clear them)
        self.rects.append(Rect(c.cover_near + 0.03, 0.0, 0.06, c.cover_width))
        self.min_clear = {"tall": 9.9, "cover": 9.9, "body": 9.9}  # body centre to each; "body": the body's box to the cover
        # terrain agility (the real state machine)
        # terrain agility is given the same measured speed factor as navigation (its steer.speed_scale)
        self.fsm = SM.TerrainFsm(SM.FsmConfig(steer=SM.SteerConfig(speed_scale=self.cfg.reckon.forward_factor)))
        self.terrain_enabled = False
        self.next_scan = 0.0
        self.obstacles = []
        self.points = np.zeros((0, 2))
        # the mux
        self.sources = {name: (-1e9, None) for name in MUX_ORDER}
        self.nudge_until = -1e9
        self.nudge_cmd = (0.0, 0.0, 0.0)
        # dodging
        self.dodge_armed = False
        self.dodge_state = "SEARCH"
        self.balls: list = []               # in flight and landed
        self.burst = None                   # (cmd, until, recover_until)
        self.next_throw = 0.0
        self.throw_side = 1
        self.team_said = ""                     # the team's stand-in: "", "on", "off"
        self.throws_at_on = 0                   # balls thrown when the team said "on"
        self.throws = self.hits = self.dodged = 0
        # the survivor
        self.voice_until = -1e9             # Pupper is talking until then (the survivor waits)
        self.calls_due: list = []           # times the survivor will cry out
        self.pending_bearings: list = []    # (time, bearing)
        self.call_until = -1e9
        self.found_by = ""                  # what the operator stand-in did: "found", "cleared"
        self.cleared = 0                    # obstacles the operator stand-in took away (each one a stop)
        self.refix_calls_made = False
        self.next_first_call = None
        self.survivor_says = ""
        self.survivor_says_until = -1e9

    # ------------------------------------------------------------------ operator
    def command(self, text: str) -> None:
        if text.startswith("nudge:"):       # a tap on the joystick, to show the pause: "nudge:<vx>,<vy>"
            try:
                vx, vy = (float(v) for v in text[6:].split(","))
            except ValueError:
                return
            self.nudge_cmd, self.nudge_until = (vx, vy, 0.0), self.t + 1.0
            return
        if text.startswith("goto:") and self.mission.state not in ("PREFLIGHT", "SEEK", "ORIENT", "CONFIRM", ZONE1,
                                                                   "REFIX", ZONE2, "ARRIVE", "PAUSED", "HOLD", RESCUE):
            # starting from a stage: the operator has put Pupper there, facing along the line
            c = self.cfg.course
            at = {"REFIX": c.refix_at + 0.1, "ZONE2": c.refix_at + 0.1, "ARRIVE": c.length, "RESCUE": c.length}
            self.pose[:] = (at.get(text[5:], 0.0), 0.0, 0.0)
            self.vel[:] = 0.0
            self.path = [(float(self.pose[0]), 0.0)]
            self.balls = []
        if text in ("start", "start!") or text.startswith("goto:"):
            self.team_said = ""
        self.board.command(text)

    # ------------------------------------------------------------------ geometry
    def imu_yaw(self) -> float:
        return wrap(self.pose[2] + self.imu_offset + self.imu_drift)

    def true_bearing(self) -> float:
        return wrap(math.atan2(self.survivor[1] - self.pose[1], self.survivor[0] - self.pose[0]) - self.pose[2])

    def cast(self):
        """Obstacle foot points as the fisheye would give them: body frame, one per 2 degrees."""
        x, y, th = self.pose
        cam = np.array([x + CAMERA_X * math.cos(th), y + CAMERA_X * math.sin(th)])
        bearings = np.radians(np.arange(-100.0, 100.1, 2.0))
        ang = th + bearings
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        best = np.full(len(bearings), np.inf)
        owner = np.full(len(bearings), -1)
        for k, r in enumerate(self.rects):
            c = r.corners()
            for i in range(4):
                p, q = c[i], c[(i + 1) % 4]
                e = q - p
                den = d[:, 0] * e[1] - d[:, 1] * e[0]
                w = p - cam
                with np.errstate(divide="ignore", invalid="ignore"):
                    tt = (w[0] * e[1] - w[1] * e[0]) / den
                    u = (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
                ok = (np.abs(den) > 1e-12) & (tt > 0.02) & (u >= 0.0) & (u <= 1.0) & (tt < best)
                best = np.where(ok, tt, best)
                owner = np.where(ok, k, owner)
        seen = best < 2.5
        rr = best[seen] + self.np_rng.normal(0.0, 0.012, int(seen.sum()))
        b = bearings[seen]
        pts = np.stack([CAMERA_X + rr * np.cos(b), rr * np.sin(b)], axis=1) if len(rr) else np.zeros((0, 2))
        return pts, owner[seen]

    # ------------------------------------------------------------------ the survivor and the sound module
    def _hear_pupper(self, events) -> None:
        for name, _ in events:
            if not EV.is_spoken(name):
                continue
            self.voice_until = max(self.voice_until, self.t + EV.speak_time(name) - EV.SETTLE_AFTER_SPEECH_S)
            if name == "start" and self.opt.survivor_calls:
                self.next_first_call = self.voice_until + 0.6
            elif name == "refix" and self.opt.survivor_calls and self.opt.second_call:
                self.calls_due = [self.voice_until + 0.7, self.voice_until + 2.7]

    def _cry(self) -> None:
        """One "Help! Help me!": the sound module reports a bearing (or none) while it lasts."""
        self.call_until = self.t + 1.2
        self.survivor_says, self.survivor_says_until = "Help! Help me!", self.t + 1.4
        moe = self.opt.moe_deg if self.opt.moe_deg is not None else self.cfg.sound.moe_deg
        # the margin of error read as two standard deviations, unless sigma_deg says otherwise
        sigma = math.radians(self.opt.sigma_deg) if self.opt.sigma_deg is not None else math.radians(moe) / 2.0
        for k in range(self.opt.per_cry):
            if self.rng.random() < self.opt.drop_p:
                continue
            b = self.true_bearing() + self.rng.gauss(0.0, sigma)
            if self.rng.random() < self.opt.echo_p:
                if self.rng.random() < self.opt.echo_wall:      # the wall: the same direction every time
                    b = self.wall - self.pose[2] + self.rng.gauss(0.0, math.radians(8.0))
                else:
                    b += math.radians(self.rng.choice((-1, 1)) * self.rng.uniform(30.0, 90.0))
            self.pending_bearings.append((self.t + 0.5 + 0.4 * k, wrap(b)))

    def _survivor(self) -> None:
        st = self.mission.state
        if self.next_first_call is not None and self.t >= self.next_first_call:
            walking = st in (ZONE1, "REFIX", ZONE2)
            if st in ("ARRIVE", RESCUE, IDLE, "DONE") or walking and not self.opt.keeps_calling:
                self.next_first_call = None          # at the cover (or told to stop): stop calling
            elif self.t >= self.voice_until + 0.3:
                self._cry()
                self.next_first_call = self.t + self.opt.call_every_s
            else:
                self.next_first_call = self.voice_until + 0.6
        while self.calls_due and self.t >= self.calls_due[0]:
            self.calls_due.pop(0)
            self._cry()
        due = [b for b in self.pending_bearings if b[0] <= self.t]
        self.pending_bearings = [b for b in self.pending_bearings if b[0] > self.t]
        for _, b in due:
            # the module reports relative to the nose as it is now
            self.board.bearing(self.t, b, 1.0)

    def _operator(self) -> None:
        """The operator's stand-in: Pupper is standing still for something in its way (lane_wait) or at the end
        of the floor. At the cover: Found. In front of anything else (an obstacle laid in the way): take it away
        (Pupper walks on by itself once the lane is clear). At the end of the floor: Found if the survivor is
        close by, else wait. (Before the 30 Nov evening these stops were ARRIVE.)"""
        m = self.mission
        stopped = m.state == "ARRIVE" or (m.lane_wait or m.blocked_why) and m.blocked_since is not None
        since = m.t_state if m.state == "ARRIVE" else (m.blocked_since if m.blocked_since is not None else self.t)
        if not self.opt.operator or not stopped or self.t - since < self.opt.operator_wait_s:
            return
        p = self.pose[:2]
        near = [k for k, r in enumerate(self.rects) if r.distance(p) < 1.0]
        if self.rects and len(self.rects) - 1 in near or \
                math.hypot(self.survivor[0] - p[0], self.survivor[1] - p[1]) < 2.5 and not near:
            self.found_by = "found"
            self.command("found")
        elif near:
            for k in sorted(near, reverse=True):
                del self.rects[k]                       # taken away by hand
                del self.laid[k]
            self.found_by = "cleared"
            self.cleared += 1
            if m.state == "ARRIVE":
                self.command("resume")

    # ------------------------------------------------------------------ terrain agility
    def _terrain(self, nav_cmd):
        """Tick the real state machine; returns its velocity command or None."""
        mode = self.board.wanted["terrain_mode"]
        self.terrain_enabled = mode != "off"
        if self.terrain_enabled and mode != self.fsm.mode:
            self.fsm.set_mode(mode)
        t = self.t
        new_scan = t >= self.next_scan
        if new_scan:
            self.next_scan = t + 1.0 / 8.0
            self.points, owner = self.cast()
            self.obstacles = to_obstacles(self.points, owner, self.rects) if len(self.points) else []
            self.board.terrain_obstacles(t, [
                {"nearest": round(o.nearest, 3), "bearing_deg": round(o.nearest_bearing_deg, 1),
                 "left_deg": round(o.left_deg, 1), "right_deg": round(o.right_deg, 1),
                 "left_xy": [round(float(v), 3) for v in o.left_xy], "right_xy": [round(float(v), 3) for v in o.right_xy],
                 "width": round(o.width, 3), "height": None if not math.isfinite(o.height) else round(o.height, 3),
                 "tall": o.tall, "is_box": o.is_box} for o in self.obstacles])
        if not self.terrain_enabled:
            self.board.terrain_state(t, {"state": "DISABLED", "mode": "off", "reason": ""})
            return None
        intent = nav_cmd if nav_cmd is not None else None
        inp = SM.Inputs(t=t, yaw=self.imu_yaw(), level=True, obstacles=self.obstacles,
                        points=self.points if new_scan else None,
                        seen_sector=(-math.radians(100.0), math.radians(100.0)), scan_range=2.5, intent=intent,
                        dodge_event=self._dodge_moved)
        self._dodge_moved = False
        out = self.fsm.tick(inp)
        status = {"state": out.state, "mode": self.fsm.mode,
                  "reason": self.fsm.hold_reason if self.fsm.state == SM.HOLD else "", "scan_ms": 0.0}
        if out.state == SM.AVOID:
            status["kind"] = "go_around"
        self.board.terrain_state(t, status)
        return out.cmd

    # ------------------------------------------------------------------ throwers and the dodge node
    _dodge_moved = False

    def _dodge(self):
        """Throwers, balls and the dodge reflex; returns the dodge node's velocity command or None."""
        c, t, opt = self.cfg.course, self.t, self.opt
        self.dodge_armed = bool(self.board.wanted["arm_dodge"])
        x, y, th = self.pose
        if self.cfg.gauntlet.team_signal:
            m = self.mission
            if opt.throws and opt.team_signals and m.state in (ZONE1, REFIX, ZONE2, ARRIVE):
                standing = self.cfg.gauntlet.stand_for_throws
                if self.team_said == "" and x >= c.throw_from:
                    self.team_said = "on"
                    self.throws_at_on = self.throws
                    self.command("throws_on")
                elif self.team_said == "on" and standing and self.throws - self.throws_at_on >= opt.volley \
                        and not any(b["flying"] for b in self.balls):
                    self.team_said = "off"              # Pupper stood for the volley: the team calls it over
                    self.command("throws_off")
                elif self.team_said == "on" and not standing and x > c.throw_to:
                    self.team_said = "off"
                    self.command("throws_off")
            in_window = m.throws and m.state in (ZONE1, REFIX, ZONE2, ARRIVE)
        else:
            in_window = c.throw_from <= x <= c.throw_to and self.mission.state == ZONE2
        if opt.throws and in_window and t >= self.next_throw and not any(b["flying"] for b in self.balls):
            side = self.throw_side
            self.throw_side = -side
            self.next_throw = t + opt.throw_gap_s
            self.throws += 1
            lead = self.vel[0] * opt.flight_s * 0.8          # they aim a little ahead of a walking dog
            tx = x + lead * math.cos(th) + self.rng.gauss(0.0, opt.aim_sigma)
            ty = y + lead * math.sin(th) + self.rng.gauss(0.0, opt.aim_sigma)
            self.balls.append({"x0": c.thrower_along, "y0": side * c.thrower_side, "x1": tx, "y1": ty, "t0": t,
                               "t1": t + opt.flight_s, "flying": True, "side": side, "dodged": False, "hit": False,
                               "x": c.thrower_along, "y": side * c.thrower_side, "z": 1.0})
        cmd, tracks = None, []
        for b in self.balls:
            if not b["flying"]:
                continue
            f = (t - b["t0"]) / (b["t1"] - b["t0"])
            b["x"], b["y"] = b["x0"] + (b["x1"] - b["x0"]) * f, b["y0"] + (b["y1"] - b["y0"]) * f
            b["z"] = max(0.0, 1.0 + 3.2 * f - 4.2 * f * f)          # a lob: up, then down to the floor
            rel = (b["x"] - x, b["y"] - y)
            rng_m = math.hypot(*rel)
            az = math.degrees(wrap(math.atan2(rel[1], rel[0]) - th))
            if f > 0.2:
                tracks.append({"id": self.throws, "confirmed": f > 0.3, "range_m": round(rng_m, 2),
                               "azimuth_deg": round(az, 1), "elevation_deg": round(math.degrees(math.atan2(b["z"], rng_m)), 1),
                               "closing_speed": round(rng_m / max(0.05, b["t1"] - t), 2), "cams": ["elp_left" if az > 0 else "elp_right"]})
                if self.dodge_state == "SEARCH":
                    self.dodge_state = "TRACK"
            # where it will land, in the body frame
            lx = (b["x1"] - x) * math.cos(th) + (b["y1"] - y) * math.sin(th)
            ly = -(b["x1"] - x) * math.sin(th) + (b["y1"] - y) * math.cos(th)
            threat = abs(lx) < BODY_HALF_X + BALL_R + 0.10 and abs(ly) < BODY_HALF_Y + BALL_R + 0.10
            if threat and self.dodge_state in ("TRACK", "SEARCH"):
                self.dodge_state = "THREAT"
            if threat and self.burst is None and b["t1"] - t <= opt.dodge_react_s and not b.get("judged"):
                b["judged"] = True
                # across the ball's ground track, away from where it lands
                ux, uy = b["x1"] - b["x0"], b["y1"] - b["y0"]
                n = math.hypot(ux, uy) or 1.0
                # the ball's direction in the body frame, and its left-hand normal
                bx = (ux * math.cos(th) + uy * math.sin(th)) / n
                by = (-ux * math.sin(th) + uy * math.cos(th)) / n
                left = (-by, bx)
                side_of_landing = lx * left[0] + ly * left[1]
                sign = -1.0 if side_of_landing > 0 else 1.0
                dx, dy = sign * left[0], sign * left[1]
                vx = (1.0 if dx > 0 else -0.8) if abs(dx) >= 0.25 else 0.0
                vy = math.copysign(0.5, dy) if abs(dy) >= 0.25 else 0.0
                if vx and vy:
                    vx, vy = 0.8 * vx, 0.8 * vy
                event = {"t": round(t, 3), "event": "dodge", "dry_run": not self.dodge_armed, "late": False,
                         "threat": {"tau": round(b["t1"] - t, 2), "azimuth_deg": round(az, 1)},
                         "plan": {"vx": vx, "vy": vy, "mode": "perpendicular"}}
                self.board.dodge_event(t, event)
                if self.dodge_armed:
                    self.burst = ((vx, vy, 0.0), t + 0.42, t + 0.42 + 0.6)
                    self.dodge_state = "DODGE"
                    self._dodge_moved = True
                    b["dodged"] = True
            if t >= b["t1"]:
                b["flying"] = False
                b["x"], b["y"], b["z"] = b["x1"], b["y1"], 0.0
                hit = bool(abs(lx) < BODY_HALF_X + BALL_R and abs(ly) < BODY_HALF_Y + BALL_R)
                b["hit"] = hit
                if hit:
                    self.hits += 1
                elif b["dodged"]:
                    self.dodged += 1
                elif not b.get("judged"):
                    self.board.dodge_event(t, {"t": round(t, 3), "event": "throw_seen"})
        if self.burst is not None:
            burst_cmd, until, recover = self.burst
            if t < until:
                cmd = burst_cmd
            elif t < recover:
                self.dodge_state = "RECOVER"
                cmd = (0.0, 0.0, 0.0)
            else:
                self.burst = None
        if self.burst is None and not tracks and self.dodge_state != "SEARCH":
            self.dodge_state = "SEARCH"
        self.board.dodge_state(t, {
            "state": self.dodge_state, "armed": self.dodge_armed, "can_dodge": True,
            "cannot_reason": "",
            "tracks": tracks, "stats": {"dodges": self.dodged + self.hits, "throws": self.throws},
            "cameras": {"fisheye": {"fps": 28.0, "latency_ms": 45.0, "alive": True},
                        "elp_left": {"fps": 30.0, "latency_ms": 38.0, "alive": True},
                        "elp_right": {"fps": 30.0, "latency_ms": 38.0, "alive": True}}})
        return cmd

    # ------------------------------------------------------------------ one step
    def step(self) -> None:
        t = self.t = round(self.t + DT, 4)
        board = self.board
        self.imu_drift += math.radians(self.opt.yaw_drift_deg_min) / 60.0 * DT
        board.imu(t, self.imu_yaw(), 0.0)
        board.walking_active(t, True)
        board.sound_alive(t, {"alive": True, "mics": 4})
        board.voice(t, 1)
        self._survivor()
        self._operator()

        # the mission
        inp = board.inputs(t)
        out = self.mission.tick(inp)
        board.record(t, out, self.mission)
        self._hear_pupper(out.events)
        if out.cmd is not None:
            self.sources["/nav_cmd_vel"] = (t, out.cmd)
        nav_fresh = self.sources["/nav_cmd_vel"]
        nav_intent = nav_fresh[1] if t - nav_fresh[0] < 0.4 else None

        # the reflexes
        tcmd = self._terrain(nav_intent)
        if tcmd is not None:
            self.sources["/terrain_cmd_vel"] = (t, tcmd)
        dcmd = self._dodge()
        if dcmd is not None:
            self.sources["/dodge_cmd_vel"] = (t, dcmd)
        if t < self.nudge_until:
            self.sources["/teleop_cmd_vel"] = (t, self.nudge_cmd)

        # the mux: the first input, in priority order, heard from in the last half second
        active, cmd = "none", (0.0, 0.0, 0.0)
        for name in MUX_ORDER:
            ts, c = self.sources[name]
            if c is not None and t - ts <= MUX_TIMEOUT:
                active, cmd = name, c
                break
        board.mux(t, active)
        board.cmd_vel(t, *cmd)

        # the walk
        k = self.opt.speed_factor * self.cfg.reckon.forward_factor   # the legs are slower than commanded, and not exactly as measured
        target = np.array([cmd[0] * k, cmd[1] * k, cmd[2]])
        self.vel += (target - self.vel) * min(1.0, DT / self.opt.walk_lag)
        th = self.pose[2]
        self.pose[0] += (self.vel[0] * math.cos(th) - self.vel[1] * math.sin(th)) * DT
        self.pose[1] += (self.vel[0] * math.sin(th) + self.vel[1] * math.cos(th)) * DT
        self.pose[2] = wrap(th + self.vel[2] * DT)
        if math.hypot(self.pose[0] - self.path[-1][0], self.pose[1] - self.path[-1][1]) > 0.03:
            self.path.append((round(float(self.pose[0]), 3), round(float(self.pose[1]), 3)))
        p = self.pose[:2]
        for rect in self.rects[:-1]:                    # anything laid in the way: how close it came
            self.min_clear["tall"] = min(self.min_clear["tall"], rect.distance(p))
        self.min_clear["cover"] = min(self.min_clear["cover"], self.rects[-1].distance(p))
        c, s_ = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.min_clear["body"] = min(self.min_clear["body"], min(
            self.rects[-1].distance((p[0] + bx * c - by * s_, p[1] + bx * s_ + by * c))
            for bx in (-BODY_HALF_X, 0.0, BODY_HALF_X) for by in (-BODY_HALF_Y, 0.0, BODY_HALF_Y)))

    # ------------------------------------------------------------------ what tools/pupper shows (/nav/telemetry)
    def snapshot(self) -> dict:
        x, y, th = (float(v) for v in self.pose)
        truth = {
            "robot": [round(x, 3), round(y, 3), round(th, 4)],
            "path": self.path[-400:],
            "survivor": list(self.survivor),
            "survivor_says": self.survivor_says if self.t < self.survivor_says_until else "",
            "balls": [{"x": round(b["x"], 3), "y": round(b["y"], 3), "z": round(b["z"], 2), "flying": b["flying"],
                       "hit": b["hit"], "dodged": b["dodged"]} for b in self.balls[-12:]],
            "throws": self.throws, "hits": self.hits, "dodged": self.dodged,
            "true_bearing_deg": round(math.degrees(self.true_bearing()), 1),
        }
        return self.board.snapshot(self.t, self.mission, mode="sim", extra={"truth": truth})

    # ------------------------------------------------------------------ a whole run, for tests
    def run(self, max_time: float = 420.0, start: str = "start!") -> dict:
        self.step()
        self.command("motion_on")
        self.command(start)
        events = []
        seen = 0
        t0, first_move = self.t, None
        while self.t < max_time:
            self.step()
            if first_move is None and self.board.cmd is not None and self.board.cmd[0] > 0.05:
                first_move = round(self.t - t0, 1)         # the legs first told to walk forward
            log = self.board.log
            events += [(e["t"], e["event"]) for e in log[seen:]]
            seen = len(log)
            if self.mission.state == RESCUE and self.t - self.mission.t_state > 2.0:
                break
            if self.mission.state in ("HOLD", "DONE", IDLE) and self.t > 5.0:
                break
        c = self.cfg.course
        x, y, th = (float(v) for v in self.pose)
        nose = x + 0.2 * math.cos(th)
        in_front = abs(y) <= c.cover_width / 2 - 0.05 and c.cover_near - 1.2 <= nose <= c.cover_near + 0.02
        st = self.mission.status()
        return {"state": self.mission.state, "reached": bool(self.mission.state == RESCUE and in_front),
                "time": round(self.t, 1), "x": round(x, 2), "y": round(y, 2), "est_s": st["s"], "est_d": st["d"],
                "throws": self.throws, "hits": self.hits, "dodged": self.dodged, "reason": st["reason"],
                "clear_tall": round(self.min_clear["tall"], 2), "clear_cover": round(self.min_clear["cover"], 2),
                "touched_cover": self.min_clear["body"] < 0.01, "clear_body": round(self.min_clear["body"], 3),
                "first_move": first_move,
                "stops": self.cleared, "steps": self.mission.steps,
                "found_by": self.found_by, "events": events}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moe", type=float, default=None, help="sound module margin of error, degrees (default: the config's)")
    ap.add_argument("--no-second-call", action="store_true", help="the survivor does not call again at 2 m")
    ap.add_argument("--no-throws", action="store_true")
    ap.add_argument("--drop", type=float, default=None, help="chance a cry gives no usable bearing (default 0.4)")
    ap.add_argument("--sigma", type=float, default=None, help="bearing noise, one standard deviation, degrees")
    ap.add_argument("--echo", type=float, default=None, help="chance a bearing is an echo (default 0.15)")
    ap.add_argument("--call-every", type=float, default=None, help="seconds between first calls (default 4)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    results = []
    for k in range(args.runs):
        opt = SimOptions(seed=args.seed + k, moe_deg=args.moe, second_call=not args.no_second_call,
                         throws=not args.no_throws)
        if args.drop is not None:
            opt.drop_p = args.drop
        if args.sigma is not None:
            opt.sigma_deg = args.sigma
        if args.echo is not None:
            opt.echo_p = args.echo
        if args.call_every is not None:
            opt.call_every_s = args.call_every
        sim = CourseSim(cfg, opt)
        res = sim.run()
        results.append(res)
        if args.runs == 1:
            for t, name in res["events"]:
                line = EV.LINES.get(name, "")
                print(f"  {t:6.1f} s  {name:16s} {line}")
        print(f"run {args.seed + k}: {'REACHED the cover' if res['reached'] else 'DID NOT: ' + res['state'] + ' ' + res['reason']}"
              f" in {res['time']:.0f} s, stopped at x {res['x']:.2f} m, {res['y']:+.2f} m off the line "
              f"(believed s {res['est_s']:.2f}); first step {res['first_move']} s, {res['steps']} steps; "
              f"{res['throws']} throws, {res['hits']} hits; {res['clear_cover']:.2f} m from the cover at the closest")
    if args.runs > 1:
        ok = sum(r["reached"] for r in results)
        off = sorted(abs(r["y"]) for r in results)
        throws, hits = sum(r["throws"] for r in results), sum(r["hits"] for r in results)
        moves = sorted(r["first_move"] if r["first_move"] is not None else float("inf") for r in results)
        print(f"\nFirst forward step: median {moves[len(moves) // 2]:.0f} s, slowest {moves[-1]:.0f} s. "
              f"Walked into the cover: {sum(r['touched_cover'] for r in results)}.")
        print(f"{ok} of {len(results)} runs ended in front of the cover. Sideways miss: median {off[len(off) // 2]:.2f} m, "
              f"worst {off[-1]:.2f} m. Balls: {hits} hits in {throws} throws. "
              f"Median time {sorted(r['time'] for r in results)[len(results) // 2]:.0f} s.")
        fixes = sorted(next((t for t, n in r["events"] if n == "fix"), float("inf")) for r in results)
        print(f"First fix after start: median {fixes[len(fixes) // 2]:.0f} s, slowest {fixes[-1]:.0f} s; "
              f"{sum(1 for r in results if any(n == 'no_sound' for _, n in r['events']))} runs said \"I can't hear anyone yet\".")


if __name__ == "__main__":
    main()
