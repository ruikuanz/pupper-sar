"""Listen, turn, step, stop, listen again: the logic of the sound-navigation side demo (no ROS in here).

NOT PART OF THE SEARCH-AND-RESCUE DEMO. See README.md.

    LISTEN   stand still (zeros). After settle_s, take bearings from the sound module. As soon as
             `agree` of them agree within spread_deg, that is where the sound is.
    TURN     turn on the spot toward it (by the IMU's yaw); skipped when it is nearly straight ahead
    WALK     walk forward for walk_s, holding that heading
    BRAKE    zeros for brake_s, then LISTEN again

It never ends by itself: it goes round this loop until it is stopped (Ctrl+C, or stop.sh).
Bearings heard while Pupper moves are ignored: the legs are loud and the microphones move.

Bearings: degrees, 0 = Pupper's nose, POSITIVE TO THE RIGHT (the sound module's convention).
Yaw: radians, ROS convention, positive to the LEFT (counter-clockwise seen from above).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

LISTEN, TURN, WALK, BRAKE = "LISTEN", "TURN", "WALK", "BRAKE"
ZERO = (0.0, 0.0, 0.0)


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Settings:
    speed: float = 0.30             # m/s commanded. The one speed measured on the floor: about 0.16 m/s real
    walk_s: float = 3.0             # s of walking per step (about 0.5 m on the floor)
    settle_s: float = 1.0           # s standing still before a bearing counts (the legs stop, the room settles)
    agree: int = 1                  # bearings that must agree before Pupper goes (1 = the first good one)
    spread_deg: float = 20.0        # they agree if within this of each other
    min_confidence: float = 0.5     # the sound module's confidence; lower ones are ignored
    straight_deg: float = 10.0      # nearer the nose than this: no turn, just walk
    turn_rate: float = 0.8          # rad/s at most, on the spot
    min_rate: float = 0.25          # rad/s: slower than this the legs do not turn
    gain: float = 2.0               # 1/s
    done_deg: float = 6.0           # turned when within this
    turn_timeout_s: float = 8.0     # then walk anyway
    hold_gain: float = 1.5          # 1/s: holding the heading while walking
    max_hold_rate: float = 0.6      # rad/s
    brake_s: float = 0.5
    remind_s: float = 15.0          # "still listening" this often while nothing is heard


@dataclass
class Stepper:
    cfg: Settings = field(default_factory=Settings)
    state: str = LISTEN
    t_state: float = 0.0
    target: float | None = None     # yaw to walk along (rad)
    heard: list = field(default_factory=list)   # (t, bearing deg) taken in this listen
    steps: int = 0
    reminded: float = 0.0
    started: bool = False

    def _go(self, state: str, t: float) -> None:
        self.state, self.t_state = state, t
        if state == LISTEN:
            self.heard = []
            self.reminded = t

    def bearing(self, t: float, deg: float, confidence: float = 1.0) -> bool:
        """A bearing from the sound module. True if it was taken (standing, settled, confident enough)."""
        if self.state != LISTEN or t - self.t_state < self.cfg.settle_s or confidence < self.cfg.min_confidence:
            return False
        if not math.isfinite(deg):
            return False
        self.heard.append((t, ((deg + 180.0) % 360.0) - 180.0))
        return True

    def _decide(self) -> float | None:
        """The bearing to go to (deg), once `agree` taken bearings agree; the newest group wins."""
        need = max(1, int(self.cfg.agree))
        if len(self.heard) < need:
            return None
        if need == 1:
            return self.heard[-1][1]
        for _, b in reversed(self.heard):
            group = [x for _, x in self.heard if abs(((x - b + 180.0) % 360.0) - 180.0) <= self.cfg.spread_deg]
            if len(group) >= need:
                # the mean of the group, measured from b (so -179 and 179 average to 180, not 0)
                return b + sum(((x - b + 180.0) % 360.0) - 180.0 for x in group) / len(group)
        return None

    def tick(self, t: float, yaw: float):
        """Called about 20 times a second. Returns (cmd (vx, vy, wz), events [(name, details)])."""
        c, ev = self.cfg, []
        if not self.started:
            self.started = True
            self._go(LISTEN, t)
            ev.append(("listening", {}))
        if self.state == LISTEN:
            b = self._decide()
            if b is None:
                if t - self.reminded >= c.remind_s:
                    self.reminded = t
                    ev.append(("still_listening", {"for_s": round(t - self.t_state)}))
                return ZERO, ev
            self.target = wrap(yaw - math.radians(b))
            self.steps += 1
            turn = abs(b) > c.straight_deg
            ev.append(("heard", {"bearing_deg": round(b, 1), "bearings": len(self.heard), "step": self.steps,
                                 "turn": turn}))
            self._go(TURN if turn else WALK, t)
            if not turn:
                ev.append(("walking", {"for_s": c.walk_s}))
                return (c.speed, 0.0, 0.0), ev
        if self.state == TURN:
            err = wrap(self.target - yaw)
            if abs(err) <= math.radians(c.done_deg) or t - self.t_state > c.turn_timeout_s:
                if t - self.t_state > c.turn_timeout_s:
                    ev.append(("turn_timeout", {"left_deg": round(math.degrees(err), 1)}))
                ev.append(("walking", {"for_s": c.walk_s}))
                self._go(WALK, t)
            else:
                rate = max(-c.turn_rate, min(c.turn_rate, c.gain * err))
                if abs(rate) < c.min_rate:
                    rate = math.copysign(c.min_rate, err)
                return (0.0, 0.0, rate), ev
        if self.state == WALK:
            if t - self.t_state >= c.walk_s:
                self._go(BRAKE, t)
                ev.append(("stopped", {}))
                return ZERO, ev
            err = wrap(self.target - yaw)
            wz = max(-c.max_hold_rate, min(c.max_hold_rate, c.hold_gain * err))
            return (c.speed, 0.0, wz), ev
        if self.state == BRAKE:
            if t - self.t_state >= c.brake_s:
                self._go(LISTEN, t)
                ev.append(("listening", {}))
            return ZERO, ev
        return ZERO, ev
