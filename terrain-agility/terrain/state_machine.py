"""The terrain-agility state machine: walk around whatever is in the way. Pure Python;
robot/terrain_node.py feeds it and carries out what it asks for, and sim/avoid_sim.py drives
the same code in simulation.

    CRUISE -> (obstacle in the lane)  AVOID -> (way clear, back on heading)  CRUISE
    any state -> HOLD (stand still, report) when something is wrong

In CRUISE it is silent: whoever is driving (path navigation, Gemini) drives. It takes over the
velocity command only while it is going around an obstacle, and it needs to know where the
robot was going: the "intent" (the driver's own command) and the IMU heading at the moment it
took over.

(Stepping over low bars and scaling across slabs were removed for the final demo, 2026-11-28;
they are in git history before that date.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .steering import LocalMap, SteerConfig, path_clear, steer

CRUISE, AVOID, HOLD = "CRUISE", "AVOID", "HOLD"
REPORT = "REPORT"            # reported as the state while the mode is "report"

# What the mission layer lets it do (set_mode). The demo's path navigation switches between
# these by zone. "full" is accepted as another name for "avoid" (older callers).
FULL, AVOID_ONLY, REPORT_ONLY = "full", "avoid", "report"
MODES = (FULL, AVOID_ONLY, REPORT_ONLY)


@dataclass
class FsmConfig:
    corridor_half: float = 0.18        # m: half-width of the lane an obstacle must be in to matter
    engage_range: float = 1.2          # m from the body centre: start going around
    intent_timeout: float = 0.4        # s without a driver's command -> stop meddling
    intent_min_speed: float = 0.05     # m/s: slower than this the driver is not going anywhere
    hold_time: float = 2.0             # s to stand in HOLD before trying again
    avoid_timeout: float = 25.0
    stall_time: float = 6.0            # s of turning on the spot without finding a way -> hold
    steer: SteerConfig = field(default_factory=SteerConfig)


@dataclass
class Inputs:
    t: float
    yaw: float                               # rad, IMU heading (any fixed reference)
    level: bool = True                       # body tilt small, walking controller holding the legs
    obstacles: list = field(default_factory=list)    # scan.Obstacle
    points: np.ndarray = None                # (k, 2) scan points, body frame
    seen_sector: tuple = (-1.7, 1.7)         # rad, bearings the camera has just looked at
    scan_range: float = 2.5
    intent: tuple = None                     # (vx, vy, wz) the driver is commanding, or None
    dodge_event: bool = False                # the dodge reflex just moved the robot


@dataclass
class Outputs:
    cmd: tuple = None                        # (vx, vy, wz) to publish, or None = say nothing
    state: str = CRUISE
    event: str = ""                          # something worth publishing/logging


class TerrainFsm:
    def __init__(self, cfg: FsmConfig | None = None):
        self.cfg = cfg or FsmConfig()
        self.state = CRUISE
        self.map = LocalMap(self.cfg.steer)
        self.goal_yaw = 0.0
        self.side = 0
        self.t_state = 0.0
        self.t_last = None
        self.yaw_last = None
        self.last_cmd = (0.0, 0.0, 0.0)
        self.intent_t = -1e9
        self.intent = (0.0, 0.0, 0.0)
        self.hold_reason = ""
        self._t_progress = -1e9
        self.mode = AVOID_ONLY

    def set_mode(self, mode: str) -> bool:
        """avoid (or full): walk around anything in the way. report: look and report, never steer."""
        if mode not in MODES:
            return False
        self.mode = AVOID_ONLY if mode == FULL else mode
        return True

    # ------------------------------------------------------------------ helpers
    def _go(self, state, t):
        self.state = state
        self.t_state = t

    def _goal_heading(self, yaw):
        return (self.goal_yaw - yaw + math.pi) % (2 * math.pi) - math.pi

    def _blocking(self, obstacles, heading=0.0):
        """Nearest obstacle with any point inside the lane along ``heading``."""
        best = None
        c, s = math.cos(heading), math.sin(heading)
        for ob in obstacles:
            if ob.points is None or not len(ob.points):
                continue
            along = ob.points[:, 0] * c + ob.points[:, 1] * s
            across = -ob.points[:, 0] * s + ob.points[:, 1] * c
            inside = (along > 0.0) & (np.abs(across) < self.cfg.corridor_half)
            if inside.any():
                d = float(along[inside].min())
                if best is None or d < best[0]:
                    best = (d, ob)
        return best

    # ------------------------------------------------------------------ the tick
    def tick(self, inp: Inputs) -> Outputs:
        cfg = self.cfg
        t = inp.t
        dt = 0.0 if self.t_last is None else max(0.0, min(0.5, t - self.t_last))
        dyaw = 0.0 if self.yaw_last is None else (inp.yaw - self.yaw_last + math.pi) % (2 * math.pi) - math.pi
        self.t_last, self.yaw_last = t, inp.yaw
        out = Outputs(state=self.state)

        # where the robot has moved since the last tick (what it was told to do, and the IMU's yaw)
        vx, vy = (self.intent[0], self.intent[1]) if self.state == CRUISE else (self.last_cmd[0], self.last_cmd[1])
        k = cfg.steer.speed_scale
        self.map.move(vx * k * dt, vy * k * dt, dyaw)
        if inp.points is not None:
            self.map.add_scan(t, inp.points, inp.seen_sector[0], inp.seen_sector[1], inp.scan_range)

        if inp.intent is not None:
            self.intent, self.intent_t = inp.intent, t
        driving = (t - self.intent_t) < cfg.intent_timeout and (
            abs(self.intent[0]) > cfg.intent_min_speed or abs(self.intent[1]) > cfg.intent_min_speed)

        if inp.dodge_event and self.state == AVOID:
            # a dodge moved the robot: the remembered map is stale
            self.map.clear()
            self.side = 0
            self._go(CRUISE, t)
            out.event = "dodge: map dropped, re-assessing"

        if self.mode == REPORT_ONLY:
            # looking only: whatever it was doing is dropped, and nothing is published
            if self.state != CRUISE:
                self.side = 0
                self._go(CRUISE, t)
            self.last_cmd = (0.0, 0.0, 0.0)
            out.state = REPORT
            return out

        if self.state == HOLD:
            out.cmd = (0.0, 0.0, 0.0)
            if t - self.t_state > cfg.hold_time:
                self._go(CRUISE, t)
            out.state = self.state
            self.last_cmd = out.cmd
            return out

        if not inp.level and self.state != CRUISE:
            self.hold_reason = "robot not level"
            self._go(HOLD, t)
            out.cmd, out.state, out.event = (0.0, 0.0, 0.0), HOLD, "holding: robot not level"
            self.last_cmd = out.cmd
            return out

        if self.state == CRUISE:
            self.last_cmd = (0.0, 0.0, 0.0)
            if not driving or not inp.level:
                return out
            # the driver's direction of travel, as a heading in the body frame
            heading = math.atan2(self.intent[1], self.intent[0]) if abs(self.intent[0]) + abs(self.intent[1]) > 1e-6 else 0.0
            hit = self._blocking(inp.obstacles, heading)
            if hit is None or hit[0] >= cfg.engage_range:
                return out
            self.goal_yaw = inp.yaw + heading
            self.side = 0
            self._go(AVOID, t)
            out.event = f"obstacle ahead at {hit[0]:.2f} m: going around"

        if self.state == AVOID and not driving:
            # nobody is asking the robot to go anywhere any more: stop meddling
            self._go(CRUISE, t)
            out.cmd, out.state, out.event = (0.0, 0.0, 0.0), CRUISE, "driver stopped: standing down"
            self.last_cmd = out.cmd
            return out

        if self.state == AVOID:
            goal = self._goal_heading(inp.yaw)
            res = steer(self.map.points, goal, cfg.steer, self.side)
            if res.stuck:
                self.hold_reason = "blocked on both sides"
                self._go(HOLD, t)
                out.cmd, out.event = (0.0, 0.0, 0.0), "holding: no way round (blocked on both sides)"
            else:
                if res.blocked:
                    self.side = res.side
                out.cmd = (res.vx, 0.0, res.wz)
                if res.vx > 0.0:
                    self._t_progress = t
                clear_ahead = path_clear(self.map.points, goal, cfg.steer.clearance, cfg.steer.look_ahead)
                if clear_ahead and abs(goal) < cfg.steer.done_heading and not res.blocked:
                    self._go(CRUISE, t)
                    self.side = 0
                    out.cmd = None
                    out.event = "obstacle passed: back on the original heading"
                elif t - max(self.t_state, self._t_progress) > cfg.stall_time:
                    self.hold_reason = "no way round found"
                    self._go(HOLD, t)
                    out.cmd, out.event = (0.0, 0.0, 0.0), "holding: turned on the spot without finding a way round"
                elif t - self.t_state > cfg.avoid_timeout:
                    self.hold_reason = "avoidance took too long"
                    self._go(HOLD, t)
                    out.cmd, out.event = (0.0, 0.0, 0.0), "holding: could not get round in time"

        out.state = self.state
        if out.cmd is not None:
            self.last_cmd = out.cmd
        return out
