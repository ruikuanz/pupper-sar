"""The demo mission: one state machine that strings the other components together.

    IDLE -> PREFLIGHT -> SEEK -> ORIENT <-> CONFIRM -> ZONE1 -> REFIX -> ZONE2 -> ARRIVE -> RESCUE -> DONE
                                 (step)     (listen)
    any active state <-> PAUSED (joystick, e-stop, fall, operator)     any active state -> HOLD (needs a person)
    any state of a run -> RESCUE (the operator's "found")              ARRIVE -> back to where it was (resume)

Until told (30 Nov evening, from the live demo: too many stages and stops to follow the voice; seek.until_told).
Pupper listens (SEEK, then CONFIRM after each step), turns fully to what it heard (seek.blend 1.0), walks
seek.step_m (ORIENT), and does it again for the whole run. A bearing more than seek.accept_deg off its way
counts only if it repeats. It never commits to a line by itself, so ZONE1 and REFIX (and their listening stops)
are not used. While dodging is armed it stands (gauntlet.stand_for_throws), then listens and steps again.
The operator's `straight` ends the stepping: it walks straight on in ZONE2, which stops for the cardboard.
What follows describes until_told false, the flow of the 30 Nov afternoon, still there for comparison.

Step and listen (2026-11-30). As soon as one usable bearing is heard Pupper turns toward it and walks a
short step (seek.step_m), stops, listens (CONFIRM, up to seek.listen_s), takes the new bearing into what
it believes (blended; one far from the estimate is an echo unless it repeats), and steps again. Once
sound.min_bearings agree within sound.spread_deg (or after seek.max_steps) it commits to its line and
walks on with the listening stops (relisten). Before 2026-11-30 it stood still until two bearings agreed
(or 12 s after one), then turned and listened once more before the first step: in the room two good
bearings in a row often never came, and it stood there.

Something tall in the lane in front, within gauntlet.obstacle_stop_range (or the cover within
arrive.stop_range): Pupper stands still where it is, in the stage it was in ("blocked"), and walks on by
itself once the lane has been clear for gauntlet.lane_clear_s. It never walks around anything and never
backs off. It never decides it has arrived: only the operator's "found" ends the search (comfort), and
dodging can be armed while it stands. (Until the 30 Nov evening such a stop was ARRIVE, "I'm here": in
the room a tall thing 0.56 m ahead stopped the first step for good, and dodging could not be armed.)
ARRIVE is now only reached by the operator's `goto ARRIVE`. There is no phrase detector in the mission any more.

It decides which zone Pupper is in, where the line is, and which reflexes are switched on. It never
decides a dodge or a footstep: projectile dodging and terrain agility sit above it in the velocity mux.

`tick(Inputs)` is called 20 times a second and returns the velocity to publish
(or None for nothing at all), the events that happened, and the settings it
wants for the two reflexes. Nothing in here knows about ROS.

Two rules of the mux shape the code:
  - any message, even zeros, takes the mux input. So during a run navigation
    publishes zeros whenever it has nothing else to say: that holds the legs
    against the inputs below it (Gemini's /llm_cmd_vel). Before 2026-11-29 a
    listening state published nothing, Gemini's own motion tools took the legs
    while the survivor called, and with the legs moving no bearing was trusted,
    so Pupper never turned to the voice;
  - terrain agility only reports now (it never steers in the demo), so nothing
    between navigation and the joystick takes the legs except a dodge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import events as EV
from .config import DemoConfig
from .heading import Fix, FixCollector, circular_mean, diff, wrap
from .reckon import Reckoner
from .steer import line_command, turn_command

IDLE, PREFLIGHT, SEEK, ORIENT, CONFIRM, ZONE1, REFIX, ZONE2, ARRIVE, RESCUE, DONE, PAUSED, HOLD = (
    "IDLE", "PREFLIGHT", "SEEK", "ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2", "ARRIVE", "RESCUE", "DONE",
    "PAUSED", "HOLD")

RUN_ORDER = [SEEK, ORIENT, CONFIRM, ZONE1, REFIX, ZONE2, ARRIVE, RESCUE]
ACTIVE = {PREFLIGHT, SEEK, ORIENT, CONFIRM, ZONE1, REFIX, ZONE2, ARRIVE}
LISTENING = {SEEK, CONFIRM, REFIX}
STEPPING = {ORIENT, CONFIRM}                    # step and listen: before Pupper commits to its line
WALKING = {ORIENT, ZONE1, ZONE2}                # states that walk (and stop for a tall thing in the lane)
TERRAIN_IDLE = {"", "CRUISE", "REPORT", "DISABLED", "OFF"}
JOYSTICK = ("/teleop_cmd_vel", "/joystick_cmd_vel")
ZERO = (0.0, 0.0, 0.0)


@dataclass
class Inputs:
    t: float                                    # seconds, any steady clock
    yaw: float = 0.0                            # rad, IMU heading (any fixed zero)
    imu_ok: bool = True
    tilt_deg: float = 0.0
    cmd_vel: tuple | None = None                # what the mux last sent to the legs; None if nothing lately
    mux_source: str = ""                        # the mux input that has the legs
    bearings: list = field(default_factory=list)    # new since the last tick: (rad from the nose, left positive, confidence)
    terrain: dict = field(default_factory=dict)     # {"alive", "state", "mode", "reason", "scan_fresh", "scan_age"}
    obstacles: list = field(default_factory=list)   # /terrain/obstacles, if fresh
    dodge: dict = field(default_factory=dict)       # {"alive", "state", "armed", "can_dodge"}
    dodge_events: list = field(default_factory=list)
    estop: bool = False                         # the gamepad e-stop was pressed since the last tick
    alive: dict = field(default_factory=dict)       # imu, walking, sound, terrain, dodge, voice -> bool
    walking: bool | None = None                 # the walking controller: True / False as last reported, None = no fresh report
    commands: list = field(default_factory=list)    # operator: start, start!, pause, resume, end, abort, found (phrase),
    #                                                 motion_on, motion_off, goto:<STATE>, bearing:<degrees>, throws_on|off


@dataclass
class Outputs:
    cmd: tuple | None = None                    # (vx, vy, wz) to publish on /nav_cmd_vel, or None = publish nothing
    events: list = field(default_factory=list)  # [(name, details dict)]
    arm_dodge: bool = False                     # what the dodge node should be
    terrain_mode: str = "off"                   # avoid | report | off
    state: str = IDLE


class Mission:
    def __init__(self, cfg: DemoConfig | None = None, motion: bool = False):
        self.cfg = cfg or DemoConfig()
        self.motion = bool(motion)              # False: dry run. Listens, reports, publishes no velocity
        r = self.cfg.reckon
        self.reck = Reckoner(r.forward_factor, r.sideways_factor, r.lag_s)
        self.state = IDLE
        self.t = 0.0
        self.t_state = 0.0
        self.t_run = None
        self._events: list = []
        self._reset_run()

    # ------------------------------------------------------------------ bookkeeping
    def _reset_run(self) -> None:
        s = self.cfg.sound
        self.collector = FixCollector(s.min_bearings, math.radians(s.spread_deg), s.window_s)
        self.heard: list = []                   # recent bearings, for the display: [t, heading, used]
        self.new_used: list = []                # headings taken in this tick (for step and listen)
        self.target = None                      # rad, start frame: where Pupper believes the cry is
        self.quiet_until = -1e9                 # Pupper is talking until then: do not listen
        self.still_since = None
        self.brake_until = -1e9
        self.listen_from = None
        self.no_sound_said = -1e9
        self.seek_turn = None
        self.operator_bearing = None
        # step and listen
        self.steps = 0                          # steps taken toward the voice
        self.support = 0                        # bearings that agree with the estimate
        self.taken = 0                          # bearings blended into the estimate
        self.step_from = 0.0                    # s where this step began
        self.echoes = 0
        # listening stops on the way (relisten)
        self.relisten_mark = 0.0                # s along the line at the last stop (or where walking began)
        self.relisten_until = None              # standing to listen until then
        self.relisten_from = 0.0                # when this stop began
        self.line_support = 0                   # bearings behind the line being walked (1: a weak line)
        self.terrain_prev = ""
        self.terrain_idle_since = None
        self.progress_mark = None               # (time, s): the last time it had clearly moved on
        # zone 2 and the lane
        self.dodges = 0
        self.cover_seen = False
        self.cover_range = None
        self.blind_noted = False                # "camera_quiet" noted once per run
        self.blind_since = None                 # walking with no fresh obstacle scan since then (standing still)
        self.imu_quiet_since = None             # no IMU reading since then: stand still, HOLD after safety.imu_hold_s
        self.lane_wait = False                  # standing still for something tall in the lane: walks on once it is gone
        self.blocked_why = ""                   # what it is standing still for ("" = nothing)
        self.blocked_since = None
        self.clear_since = None                 # the lane has been clear since then
        self.throws = False                     # the team has said projectiles are coming (team_signal)
        # arrive
        self.arrived_said = -1e9
        self.gave_up = False
        self.arrive_why = ""
        self.arrive_from = None                 # the walking state it stopped from (resume goes back there)
        # pause / hold
        self.resume_state = None
        self.reason = ""
        self.joystick_last = -1e9
        self.walking_noted = False
        self.missing: list = []
        self.checks: dict = {}
        self.would = None

    def _go(self, state: str) -> None:
        self.state = state
        self.t_state = self.t
        self.progress_mark = None
        self.listen_from = None
        if state not in WALKING:
            self.blind_since = None             # the wait for a scan starts again on the next walk
        if state in LISTENING or state in (ARRIVE, RESCUE, PAUSED, HOLD, DONE):
            self.brake_until = self.t + self.cfg.walk.brake_s
        if state in (SEEK, REFIX):
            self.collector.clear()              # step and listen (CONFIRM) keeps what it heard at the last stops
            self.operator_bearing = None

    def _say(self, name: str, **details) -> None:
        self._events.append((name, details))
        if EV.is_spoken(name):
            self.quiet_until = max(self.quiet_until, self.t + EV.speak_time(name))

    def _note(self, name: str, **details) -> None:
        self._events.append((name, details))

    @property
    def quiet(self) -> bool:
        """Pupper is speaking (or has only just stopped): the microphones cannot be trusted."""
        return self.t < self.quiet_until

    # ------------------------------------------------------------------ operator
    def _preflight(self, inp: Inputs) -> list:
        self.checks = {name: bool(inp.alive.get(name, False)) for name in
                       ["imu", "walking", "sound", "terrain", "dodge", "voice"]}
        return [n for n in self.cfg.safety.require if not self.checks.get(n, False)]

    def _command(self, text: str, inp: Inputs) -> None:
        text = text.strip()
        if text == "motion_on":
            self.motion = True
            self._note("motion", on=True)
        elif text == "motion_off":
            self.motion = False
            self._note("motion", on=False)
        elif text in ("start", "start!"):
            if self.state not in (IDLE, DONE):
                return
            self.missing = self._preflight(inp)
            blocking = [m for m in self.missing if m == "imu" or text == "start"]
            if blocking:
                self._note("preflight_failed", missing="+".join(blocking))
                return
            self._reset_run()
            self.missing = self._preflight(inp)
            self.reck.reset()
            self.t_run = self.t
            self._go(PREFLIGHT)
            self._say("start")
        elif text == "pause":
            if self.state in ACTIVE:
                self._pause("operator")
        elif text == "resume":
            if self.state in (PAUSED, HOLD) and self.resume_state:
                back, self.resume_state = self.resume_state, None
                self._go(back)
                self._note("resumed", state=back)
            elif self.state == ARRIVE and self.arrive_from:
                back, self.arrive_from = self.arrive_from, None
                self._go(back)
                self._note("resumed", state=back)
            elif self.state == RESCUE and self.resume_state:
                # "found" was pressed by mistake: back to where it was
                back, self.resume_state = self.resume_state, None
                self._go(back)
                self._note("resumed", state=back)
        elif text in ("end", "abort"):
            self.throws = False                 # End run also ends the team's projectiles (dodging disarmed)
            if self.state == RESCUE:
                self._note("stand_down")
                self._go(DONE)
            elif self.state not in (IDLE, DONE):
                self._say("cancelled")
                self._go(DONE)
        elif text in ("found", "phrase"):
            self._found()
        elif text == "straight":
            # Stop following the voice: walk straight on from here, the way it is heading (the gauntlet's walk,
            # which stops for the cover or anything in the lane). From seek, straight ahead of its nose.
            if self.state in STEPPING or self.state == SEEK:
                heading = self.target if self.state in STEPPING and self.target is not None else inp.yaw
                if self.state == SEEK:
                    self.reck.yaw = inp.yaw
                self._commit(heading, max(1, self.support), "straight")
        elif text in ("throws_on", "throws_off"):
            on = text == "throws_on"
            # On in a run, or outside one (idle: dodging alone, like projectile-dodging's `watch.sh arm`). Never
            # in comfort: the game has the legs there.
            if on != self.throws and (self.state != RESCUE or not on):
                self.throws = on
                self._note("throws_on" if on else "throws_off", s=round(self.reck.s, 1))
                if not on and self.cfg.gauntlet.stand_for_throws:
                    # it stood (and dodged) through the throws: listen once, right away, and turn to the voice
                    if self.state in STEPPING:
                        self._go(CONFIRM)
                    self.relisten_mark = self.reck.s - self.cfg.relisten.every_m
                    self.progress_mark = None
        elif text.startswith("bearing:"):
            try:
                self.operator_bearing = math.radians(float(text.split(":", 1)[1]))
            except ValueError:
                pass
        elif text.startswith("goto:"):
            self._jump(text.split(":", 1)[1].strip().upper(), inp)

    def _found(self) -> None:
        """The operator: the survivor is found. Ends whatever the run is doing and starts the comfort state."""
        if self.state in (IDLE, DONE, RESCUE):
            return
        self.resume_state = self.state if self.state not in (PAUSED, HOLD) else self.resume_state
        self.throws = False
        self._note("found", state=self.resume_state or self.state, s=round(self.reck.s, 1))
        self._go(RESCUE)
        self._say("saved", distance_m=int(round(self.reck.s)))

    def _jump(self, state: str, inp: Inputs) -> None:
        """Start the run from a later stage: Pupper has been placed there, facing along the line."""
        if state not in RUN_ORDER or self.state not in (IDLE, DONE):
            return                                  # only from idle, as the stage commands (tools/pupper goto) are
        c = self.cfg.course
        at = {SEEK: 0.0, ORIENT: 0.0, CONFIRM: 0.0, ZONE1: 0.0, REFIX: c.refix_at, ZONE2: c.refix_at,
              ARRIVE: c.length, RESCUE: c.length}[state]
        self._reset_run()
        self.reck.reset()
        self.reck.yaw = inp.yaw
        self.t_run = self.t
        if state not in (SEEK,):
            self.reck.set_line(inp.yaw, at)
            self.target = inp.yaw
            self.support = 1
        self.step_from = at
        self.relisten_mark = at
        self.line_support = 2                   # placed by hand, facing along the line: trusted like a fix
        self._note("jumped", state=state, s=at)
        self._go(state)
        if state == REFIX:
            self._say("refix")
        elif state == ARRIVE:
            self._say("arrived")
            self.arrived_said = self.t
        elif state == RESCUE:
            self._say("saved", distance_m=int(round(self.reck.s)))

    def _pause(self, why: str) -> None:
        if self.state in (PAUSED, HOLD):
            return
        self.resume_state, self.reason = self.state, why
        self._note("paused", why=why.replace(" ", "_")[:24])
        self._go(PAUSED)

    def _hold(self, why: str) -> None:
        if self.state == HOLD:
            return
        self.resume_state = self.state if self.state != PAUSED else self.resume_state
        self.reason = why
        self._go(HOLD)
        self._say("hold")

    # ------------------------------------------------------------------ the tick
    def tick(self, inp: Inputs) -> Outputs:
        self.t = inp.t
        self._events = []
        cfg = self.cfg

        # is Pupper standing still? (bearings count only then)
        moving = inp.cmd_vel is not None and (abs(inp.cmd_vel[0]) > 0.02 or abs(inp.cmd_vel[1]) > 0.02 or abs(inp.cmd_vel[2]) > 0.05)
        if moving:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = inp.t
        self.reck.update(inp.t, inp.cmd_vel, inp.yaw)

        for text in inp.commands:
            self._command(text, inp)

        # The IMU: robot recordings show it publishing steadily every 3.9 ms; what goes quiet is the reading of
        # it here, when this process is held up for a second on a busy Pi. Until 1 Dec any such second was HOLD.
        if inp.imu_ok:
            if self.imu_quiet_since is not None:
                self._note("imu_back", after=round(inp.t - self.imu_quiet_since, 2), state=self.state)
                self.imu_quiet_since = None
        elif self.imu_quiet_since is None and self.state in ACTIVE:
            self.imu_quiet_since = inp.t
            self._note("imu_quiet", state=self.state)

        # what stops an active run
        if inp.mux_source in JOYSTICK:
            self.joystick_last = inp.t
        if self.state in ACTIVE:
            if inp.estop:
                self._pause("e-stop pressed")
            elif inp.mux_source in JOYSTICK:
                self._pause("joystick")
            elif self.imu_quiet_since is not None and inp.t - self.imu_quiet_since > cfg.safety.imu_hold_s:
                # A short silence (navigation's own process held up on the busy Pi, which then reads the IMU
                # last) stands Pupper still and it carries on (below); only a lasting one needs a person.
                self.imu_quiet_since = None
                self._hold("the IMU has gone quiet for %.0f s" % cfg.safety.imu_hold_s)
            elif inp.tilt_deg > cfg.safety.tilt_deg:
                self._pause("not standing level (fallen or lifted)")
            elif self.state in WALKING and self.motion and inp.walking is False:
                # Only on a fresh report that no walking controller is active. Before 30 Nov a slow or missing
                # controller list (busy Pi) paused the run the moment Pupper had to move.
                self._pause("the walking controller is not active")
            elif self.state in WALKING and self.motion and inp.walking is None and not self.walking_noted:
                self.walking_noted = True
                self._note("walking_unknown")
        elif self.state == PAUSED and self.reason == "joystick":
            if inp.t - self.joystick_last > cfg.safety.joystick_release_s and self.resume_state:
                back, self.resume_state = self.resume_state, None
                self._go(back)
                self._note("resumed", state=back)

        handler = {PREFLIGHT: self._preflight_state, SEEK: self._seek, ORIENT: self._step, CONFIRM: self._confirm,
                   ZONE1: self._zone1, REFIX: self._refix, ZONE2: self._zone2, ARRIVE: self._arrive}.get(self.state)
        if self._standing_for_throws():
            cmd = self._stand_for_throws(inp)
        else:
            cmd = handler(inp) if handler else None
        if self.imu_quiet_since is not None and self.state in ACTIVE and cmd is not None:
            cmd = ZERO                          # no fresh heading: stand still until the IMU is read again
        if cmd is None and inp.t < self.brake_until and self.state != IDLE:
            cmd = ZERO                          # brake, then go silent
        if cmd is None and cfg.safety.hold_still and self.state in ACTIVE:
            cmd = ZERO                          # a run holds the legs: nothing below navigation (Gemini) may move them
        if self.state == DONE and inp.t - self.t_state > 2.0:
            self._go(IDLE)

        self.terrain_prev = str(inp.terrain.get("state", "") or "")
        self.would = cmd
        out = Outputs(cmd=cmd if self.motion else None, events=self._events, state=self.state)
        out.arm_dodge, out.terrain_mode = self._modes()
        return out

    def _modes(self) -> tuple[bool, str]:
        """What the two reflexes should be doing in this state. Terrain agility never steers: "report" while
        Pupper may walk (its obstacles are how Pupper sees the cover and anything in the lane), else "off"."""
        report = "report" if self.state in (ORIENT, CONFIRM, ZONE1, REFIX, ZONE2, ARRIVE) else "off"
        if not self.motion:
            return False, "report" if self.state in ACTIVE else "off"
        g = self.cfg.gauntlet
        if g.team_signal and self.throws and self.state in (IDLE, DONE):
            return bool(g.arm_dodge), "off"         # armed by hand outside a run: dodging only, nothing else moves
        if g.team_signal:
            # armed exactly while the team says projectiles are coming, wherever Pupper is on the way
            # Never at the cover (ARRIVE, or standing in front of it): a dodge there can push Pupper into the
            # cardboard (simulation, 30 Nov). Standing for anything narrower does not stop it.
            return bool(g.arm_dodge and self.throws and self.state in (ORIENT, CONFIRM, ZONE1, REFIX, ZONE2)
                        and not self._at_cover()), report
        return bool(g.arm_dodge) and self.state == ZONE2 and not self._at_cover(), report

    def _at_cover(self) -> bool:
        return self.lane_wait and self.blocked_why == "the cover is in front of me"

    def arm_blocked(self) -> str:
        """Why dodging is not armed although the team said projectiles ("" when it is, or nobody asked)."""
        if not self.throws:
            return ""
        if not self.motion:
            return "Allow motion is off"
        if self.state in (PAUSED, HOLD):
            return "the run is paused" if self.state == PAUSED else "Pupper has stopped (hold)"
        if self.state in (PREFLIGHT, SEEK):
            return "Pupper has not set off yet"
        if self.state == ARRIVE or self._at_cover():
            return "Pupper is at the cover: no dodging there (a dodge could push it into the cardboard)"
        return ""

    # ------------------------------------------------------------------ listening
    def _listen(self, inp: Inputs) -> bool:
        """Take in the bearings that can be trusted (also kept in new_used). True while Pupper is able to listen."""
        cfg = self.cfg.sound
        still = self.still_since is not None and inp.t - self.still_since >= cfg.still_s
        ok = still and not self.quiet
        if ok and self.listen_from is None:
            self.listen_from = inp.t
        self.new_used = []
        for b in inp.bearings:
            bearing, conf = float(b[0]), (float(b[1]) if len(b) > 1 else 1.0)
            # min_confidence 0 (the demo, 30 Nov evening): every bearing is used, whatever the dji checks said
            used = ok and (cfg.min_confidence <= 0.0 or conf >= cfg.min_confidence)
            heading = wrap(inp.yaw + bearing)
            self.heard.append([inp.t, heading, used])
            if used:
                self.collector.add(inp.t, heading)
                self.new_used.append(heading)
        self.heard = [h for h in self.heard if inp.t - h[0] < 30.0][-24:]
        return ok

    def _operator_fix(self, inp: Inputs) -> Fix | None:
        if self.operator_bearing is None:
            return None
        heading = wrap(inp.yaw + self.operator_bearing)
        self.operator_bearing = None
        self.heard.append([inp.t, heading, True])
        return Fix(heading, 99, 0.0, 0)

    # ------------------------------------------------------------------ states
    def _preflight_state(self, inp: Inputs):
        if not self.quiet:
            self._go(SEEK)
        return None

    def _seek(self, inp: Inputs):
        cfg = self.cfg.sound
        if self.seek_turn is not None:              # turning a quarter to listen from another angle
            err = diff(self.seek_turn, inp.yaw)
            if abs(err) < math.radians(self.cfg.orient.done_deg) or inp.t - self.t_state > self.cfg.orient.timeout_s:
                self.seek_turn = None
                self._go(SEEK)
                return ZERO
            return turn_command(err, self.cfg.orient)
        listening = self._listen(inp)
        op = self._operator_fix(inp)
        if op is not None:
            self._note("fix", bearing=round(math.degrees(diff(op.heading, inp.yaw))), count=1, spread=0.0)
            self._say("heard")
            if self.cfg.seek.until_told:
                self.target, self.support, self.taken = op.heading, 2, 1
                self._begin_step(inp)
            else:
                self._commit(op.heading, 2, "operator")
            return None
        if self.new_used:
            # One usable bearing is enough to set off: turn toward it and take a step, then listen again.
            heading = self.new_used[-1]
            self.target, self.support, self.taken = heading, 1, 1
            self._note("fix", bearing=round(math.degrees(diff(heading, inp.yaw))), count=1, spread=0.0)
            self._say("heard")
            self._begin_step(inp)
            return None
        if listening and self.listen_from is not None:
            waited = inp.t - self.listen_from
            if waited > cfg.turn_after_s:
                self.seek_turn = wrap(inp.yaw + math.pi / 2)
                self._note("turning_to_listen")
                self.t_state = inp.t
                self.listen_from = None
            elif waited > cfg.no_sound_after_s and inp.t - self.no_sound_said > cfg.no_sound_after_s:
                self.no_sound_said = inp.t
                self._say("no_sound")
        return None

    def _begin_step(self, inp: Inputs) -> None:
        """Draw the line toward what Pupper believes from where it stands, and walk seek.step_m along it."""
        if self.reck.line is None:
            self.reck.set_line(self.target, 0.0)
        else:
            self.reck.set_line(self.target)         # the distance covered so far is kept
        self.step_from = self.reck.s
        self.steps += 1
        self._note("step", n=self.steps, heading=round(math.degrees(diff(self.target, inp.yaw))),
                   support=self.support, s=round(self.reck.s, 2))
        self._go(ORIENT)

    def _step(self, inp: Inputs):
        """ORIENT: turn toward the estimate (on the spot if it is well off) and walk one short step."""
        self._listen(inp)                           # only to log what arrives; nothing is used while moving
        if self.motion and not inp.terrain.get("alive", False):
            self._hold("terrain agility has gone quiet")   # never step blind (as in zone 1): it would not see the cover
            return None
        if self._operator_line(inp):
            return None
        stop = self._blind(inp)
        if stop is not None or self.state != ORIENT:
            return stop
        stop = self._lane(inp)
        if stop is not None:
            return stop
        # The end of the floor, as in zone 2 (1 Dec: with seek.until_told the whole search is these steps, and
        # until then nothing stopped them at arrive.hard_stop). Measured straight from the start mark.
        if math.hypot(self.reck.x, self.reck.y) >= self.cfg.arrive.hard_stop:
            if self.blocked_why != "the end of the floor":
                self.blocked_why, self.blocked_since = "the end of the floor", inp.t
                self._note("end_of_floor", s=round(self.reck.s, 2))
            return ZERO                             # stands there until the operator: "found" or end
        walk = self.cfg.walk
        limit = self.cfg.orient.timeout_s + self.cfg.seek.step_m / max(0.05, walk.cruise * self.cfg.reckon.forward_factor)
        if self.reck.s - self.step_from >= self.cfg.seek.step_m or inp.t - self.t_state > limit:
            if inp.t - self.t_state > limit:
                self._note("step_timeout", s=round(self.reck.s, 2))
            self._go(CONFIRM)
            return ZERO
        return line_command(self.reck.d, self.reck.heading_error, walk.cruise, walk)

    def _confirm(self, inp: Inputs):
        """CONFIRM: stand still and listen after a step. The new bearing moves the estimate; enough that agree
        and Pupper commits to its line; otherwise it steps again."""
        sk, cfg = self.cfg.seek, self.cfg.sound
        self._listen(inp)
        if self._operator_line(inp):
            return None
        decided = False
        spread, accept = self.collector.spread, math.radians(sk.accept_deg)
        for h in self.new_used:
            self.collector.count(inp.t)             # forget what is older than sound.window_s
            heard = [x for _, x in self.collector.items]
            with_h = [x for x in heard if abs(diff(x, h)) <= spread]
            off = diff(h, self.target)
            if abs(off) > accept and len(with_h) >= 2 and len(with_h) >= self._agree(self.target):
                # far from what it believed, but heard before: that is the voice, not an echo
                self.target = circular_mean(with_h)
                self.support = self.taken = len(with_h)
                self._note("estimate", heading=round(math.degrees(diff(self.target, inp.yaw))), count=self.support,
                           off=round(math.degrees(off)), why="repeated")
                decided = True
            elif abs(off) > accept and self.support < 2 and not sk.until_told:
                # what it believed rests on one bearing: no better than this one. Turn to the newer
                self.target, self.support, self.taken = h, 1, 1
                self._note("estimate", heading=round(math.degrees(diff(self.target, inp.yaw))), count=1,
                           off=round(math.degrees(off)), why="newer")
                decided = True
            elif abs(off) <= accept:
                # a running mean of what it has taken in, the newest weighing at least seek.blend
                self.taken += 1
                self.target = wrap(self.target + max(sk.blend, 1.0 / self.taken) * off)
                self.support = max(1, self._agree(self.target))
                self._note("estimate", heading=round(math.degrees(diff(self.target, inp.yaw))), count=self.support,
                           off=round(math.degrees(off)))
                decided = True
            else:
                self.echoes += 1
                self._note("echo_ignored", off=round(math.degrees(off)))
        if decided and sk.until_told:
            self._begin_step(inp)                   # turn to it and step: no line until the team says so
            return None
        if decided:
            if self._agree(self.target) >= cfg.min_bearings:
                self._commit(self.target, self._agree(self.target), "agreed")
                return None
            if self.steps >= sk.max_steps:
                self._commit(self.target, self.support, "steps")
                return None
            self._begin_step(inp)
            return None
        heard_for = inp.t - self.listen_from if self.listen_from is not None else 0.0
        if heard_for >= sk.listen_s or inp.t - self.t_state > sk.listen_s + 15.0:
            # nothing (or only an echo) at this stop: carry on toward what it believes
            self._note("listen_quiet", s=round(self.reck.s, 2))
            if self.steps >= sk.max_steps and not sk.until_told:
                self._commit(self.target, self.support, "steps")
            else:
                self._begin_step(inp)
        return None

    def _agree(self, heading: float) -> int:
        """Bearings heard lately (sound.window_s) within sound.spread_deg of `heading`."""
        return sum(1 for _, x in self.collector.items if abs(diff(x, heading)) <= self.collector.spread)

    def _commit(self, heading: float, support: int, why: str) -> None:
        """Confident enough: this is the line. Walk it, with the listening stops on the way."""
        if self.reck.line is None:
            self.reck.set_line(heading, 0.0)
        else:
            self.reck.set_line(heading)
        self.target = heading
        self.relisten_mark, self.relisten_until = self.reck.s, None
        self.line_support = support
        self.collector.clear()
        self._note("line_set", heading=round(math.degrees(diff(heading, self.reck.yaw)), 1), count=support,
                   steps=self.steps, why=why)
        # until_told: the team said "straight". Walk on without listening (no relisten stops, no second listen):
        # the gauntlet's walk, which stops for the cover or anything in the lane.
        self._go(ZONE2 if self.cfg.seek.until_told else ZONE1)

    def _operator_line(self, inp: Inputs) -> bool:
        """A bearing given by hand (tools/pupper bearing) while Pupper steps or walks: it is the line now."""
        op = self._operator_fix(inp)
        if op is None:
            return False
        if self.state in STEPPING and self.cfg.seek.until_told:
            self.target, self.support, self.taken = op.heading, 2, 1
            self._begin_step(inp)                   # a direction given by hand: step that way, keep listening
        elif self.state in STEPPING:
            self._commit(op.heading, 2, "operator")
        else:
            self.reck.set_line(op.heading)
            self.target, self.line_support = op.heading, 2
            self.relisten_until = None
            self._note("line_redrawn", change=0.0, heard=round(math.degrees(diff(op.heading, inp.yaw)), 1),
                       count=1, at="operator", s=round(self.reck.s, 2))
        return True

    def _terrain_watch(self, inp: Inputs) -> str:
        """Follow terrain agility's state; returns it."""
        ts = str(inp.terrain.get("state", "") or "")
        if ts in TERRAIN_IDLE:
            if self.terrain_idle_since is None:
                self.terrain_idle_since = inp.t
        else:
            self.terrain_idle_since = None
        return ts

    def _stalled(self, inp: Inputs, limit_s: float = 25.0) -> bool:
        """Walking states only: True (and HOLD) if Pupper has not got 15 cm further in `limit_s`."""
        if self.progress_mark is None or not self.motion or self.reck.s - self.progress_mark[1] > 0.15 or self.lane_wait:
            self.progress_mark = (inp.t, self.reck.s)
            return False
        if inp.t - self.progress_mark[0] > limit_s:
            self.progress_mark = None
            self._hold("no progress along the line for %d s" % limit_s)
            return True
        return False

    def _zone1(self, inp: Inputs):
        cfg, c = self.cfg, self.cfg.course
        self._terrain_watch(inp)
        if self.motion and not inp.terrain.get("alive", False) and inp.t - self.t_state > 2.0:
            # without the camera it cannot see the cover or anything in the lane: never walk blind on the approach
            self._hold("terrain agility has gone quiet")
            return None
        stop = self._blind(inp)
        if stop is not None or self.state != ZONE1:
            return stop
        if self._stalled(inp):
            return None
        if self._operator_line(inp):
            return None
        lane = self._lane(inp)
        if lane is not None:
            self.relisten_until = None
            return lane
        if self.reck.s >= c.refix_at:
            if cfg.refix.enabled:
                self._go(REFIX)
                self._say("refix")
            else:
                self._go(ZONE2)
            return None
        stop = self._relisten(inp, may_start=self.reck.s < c.refix_at - 0.3)
        if stop is not None:
            return stop
        return line_command(self.reck.d, self.reck.heading_error, cfg.walk.cruise, cfg.walk)

    def _standing_for_throws(self) -> bool:
        g = self.cfg.gauntlet
        return bool(g.team_signal and g.stand_for_throws and self.throws and self.state in (ORIENT, CONFIRM, ZONE1, ZONE2))

    def _stand_for_throws(self, inp: Inputs):
        """Projectiles on: stand where it is and let the dodge node have the legs when a ball comes.
        Zeros rank below the dodge in the mux, so a dodge always gets through; afterwards Pupper stays
        where the dodge left it. Nothing about the walk is decided until "projectiles over"."""
        self._terrain_watch(inp)
        for e in inp.dodge_events:
            if e.get("event") == "dodge" and not e.get("dry_run"):
                self.dodges += 1
                self._note("dodged", n=self.dodges, s=round(self.reck.s, 1))
        self.relisten_until = None
        self.progress_mark = None                   # standing on purpose is not being stuck
        self.t_state = inp.t                        # nor is it time spent on a step or a listen
        return ZERO

    def _relisten(self, inp: Inputs, may_start: bool):
        """A listening stop on the way. ZERO while standing to listen, else None (walk on)."""
        cfg = self.cfg.relisten
        if self.relisten_until is not None:
            self._listen(inp)
            new = any(t >= self.relisten_from for t, _ in self.collector.items)   # heard at this stop
            best = self.collector.best(inp.t, prior=self.reck.line.heading)
            off = diff(best.heading, self.reck.line.heading) if best is not None else 0.0
            # Near the line one bearing will do. Further off (the line itself may be wrong) it takes two
            # that agree, heard at this stop or the ones before it (the collector keeps them for sound.window_s).
            # A line with one bearing behind it is as likely wrong as the new one.
            near = abs(off) <= math.radians(cfg.far_deg if self.line_support < 2 else cfg.accept_deg)
            enough = new and best is not None and (near or best.count >= 2)
            if inp.t < self.relisten_until and not enough:
                return ZERO
            self.relisten_until = None
            self.relisten_mark = self.reck.s
            if not new:
                self._note("relisten_quiet", s=round(self.reck.s, 2))
                return None
            if not near and (abs(off) > math.radians(cfg.far_deg) or best.count < 2):
                self._note("relisten_rejected", off=round(math.degrees(off)), count=best.count, s=round(self.reck.s, 2))
                return None
            limit = math.radians(cfg.max_change_deg)
            change = max(-limit, min(limit, (1.0 - cfg.keep) * off))
            old = self.reck.line.heading
            self.reck.set_line(wrap(old + change))
            self.target = self.reck.line.heading
            # a voice that agrees with the line backs it up; one that moved a weak line far replaces it
            agrees = abs(off) <= math.radians(cfg.accept_deg)
            self.line_support = self.line_support + best.count if agrees else best.count
            self.collector.clear()
            self._note("line_redrawn", change=round(math.degrees(change), 1), heard=round(math.degrees(off), 1),
                       count=best.count, at="relisten", s=round(self.reck.s, 2))
            return None
        if not (cfg.enabled and may_start) or self.reck.line is None or self.throws or self.cover_seen \
                or self.lane_wait or self.quiet or self.reck.s - self.relisten_mark < cfg.every_m:
            return None
        self.relisten_until = inp.t + cfg.stop_s
        self.relisten_from = inp.t
        self.listen_from = None
        self._note("relisten", s=round(self.reck.s, 2))
        return ZERO

    def _refix(self, inp: Inputs):
        cfg = self.cfg.refix
        self._listen(inp)
        if self.listen_from is None:
            return None
        fix = self._operator_fix(inp)
        decided = fix is not None
        # Where Pupper itself believes the voice is: along the line it drew from its own bearings.
        # Nothing about where the survivor really is (distance or direction) is known to navigation.
        expected = self.reck.line.heading
        if fix is None:
            best = self.collector.best(inp.t, prior=expected)
            first = self.collector.first_time()
            if best is not None and best.count >= cfg.min_bearings:
                if best.count >= cfg.min_bearings + 1 or inp.t - first >= cfg.gather_s:
                    fix, decided = best, True
        if decided:
            off = diff(fix.heading, expected)
            # an echo limit for a line with real support; a line set on one bearing takes the voice up to relisten.far_deg
            limit = cfg.accept_deg if self.line_support >= 2 else self.cfg.relisten.far_deg
            if abs(off) <= math.radians(limit) or fix.count >= 99:
                old = self.reck.line.heading
                self.reck.set_line(fix.heading)
                self.target = fix.heading
                agrees = abs(off) <= math.radians(cfg.accept_deg)
                self.line_support = self.line_support + min(fix.count, 9) if agrees else min(fix.count, 9)
                self._note("line_redrawn", change=round(math.degrees(diff(fix.heading, old)), 1),
                           off_line=round(self.reck.d, 2))
            else:
                self._note("refix_rejected", off=round(math.degrees(off)))
            self.relisten_mark = self.reck.s
            self.collector.clear()
            self._go(ZONE2)
        elif inp.t - self.listen_from > cfg.timeout_s:
            self._note("refix_timeout")
            self.relisten_mark = self.reck.s
            self.collector.clear()
            self._go(ZONE2)
        return None

    def _tall_ahead(self, inp: Inputs, cone_deg: float):
        """The nearest tall obstacle within the cone: (range from the lens, centre bearing rad, width, nearest
        point's bearing deg) or None."""
        best = None
        for ob in inp.obstacles:
            if not ob.get("tall") or ob.get("is_box"):
                continue
            left, right = float(ob.get("left_deg", 0.0)), float(ob.get("right_deg", 0.0))
            if right > cone_deg or left < -cone_deg:
                continue
            rng = float(ob.get("nearest", 9.9))
            if rng < self.cfg.gauntlet.min_obstacle_range:
                continue                            # part of Pupper in the camera's view
            if best is None or rng < best[0]:
                best = (rng, math.radians(0.5 * (left + right)), float(ob.get("width", 0.0)),
                        float(ob.get("bearing_deg", 0.0)))
        return best

    def _scan_ok(self, inp: Inputs) -> bool:
        """A fresh look at what is in front: /terrain/obstacles within safety.scan_stale_s (the board's
        scan_age), or its scan_fresh where no age is given."""
        age = inp.terrain.get("scan_age")
        if age is not None:
            return float(age) <= self.cfg.safety.scan_stale_s
        return bool(inp.terrain.get("scan_fresh", False))

    def _blind(self, inp: Inputs):
        """Walking states: ZERO (stand still) while there is no fresh obstacle scan, HOLD (None) once that has
        lasted safety.scan_hold_s, None while the scans are coming (walk on).

        An empty obstacle list from a scan that has stopped is not a clear lane. Before the 30 Nov afternoon change only terrain
        agility's /terrain/state was watched ("alive"); with the camera's scans gone and terrain still talking,
        Pupper stepped and walked on blind, through a carton on the first stretch and into the cover (soak
        seeds 128 and 262, scan_dropout)."""
        if not self.motion:
            return None                             # a dry run moves nothing
        sf = self.cfg.safety
        if self._scan_ok(inp):
            if self.blind_since is not None:
                self._note("scan_back", after=round(inp.t - self.blind_since, 1), s=round(self.reck.s, 2))
                self.blind_since = None
            return None
        if self.blind_since is None:
            self.blind_since = inp.t
            self._note("scan_stale", state=self.state, s=round(self.reck.s, 2))
        if inp.t - self.blind_since > sf.scan_hold_s:
            self.blind_since = None
            self._hold("no camera scan of what is in front for %d s" % sf.scan_hold_s)
            return None
        self.progress_mark = None                   # standing on purpose is not being stuck
        return ZERO

    def _lane(self, inp: Inputs):
        """Something tall in the lane in front, within gauntlet.obstacle_stop_range, or the cover within
        arrive.stop_range: stand still where it is (same stage) until the lane has been clear for
        gauntlet.lane_clear_s. ZERO, or None (walk on). Pupper never walks around anything (2026-11-30): it must
        never walk into the cardboard. It never takes this for arriving: only the operator's "found" does."""
        g, a = self.cfg.gauntlet, self.cfg.arrive
        why = ""
        hit = self._tall_ahead(inp, 25.0)
        if hit is not None and hit[0] <= g.obstacle_stop_range and \
                abs(hit[0] * math.sin(math.radians(hit[3]))) <= g.lane_half + 0.15:
            why = "the cover is in front of me" if hit[2] >= a.cover_min_width else "something tall is in my way"
        cover = self._tall_ahead(inp, a.cover_cone_deg)
        if not why and cover is not None and cover[2] >= a.cover_min_width and cover[0] <= a.stop_range:
            hit, why = cover, "the cover is in front of me"
        if not why:
            if self.lane_wait:
                if self.clear_since is None:
                    self.clear_since = inp.t
                if inp.t - self.clear_since < g.lane_clear_s:
                    return ZERO
                self._note("lane_clear", waited=round(inp.t - self.blocked_since, 1), s=round(self.reck.s, 2))
                self.lane_wait, self.blocked_why, self.blocked_since, self.clear_since = False, "", None, None
                self.t_state = inp.t                # a step's timer starts again
                self.progress_mark = None
            return None
        self.clear_since = None
        if not self.lane_wait:
            self.lane_wait, self.blocked_since = True, inp.t
            self._note("blocked", range=round(hit[0], 2), width=round(hit[2], 2), why=why, s=round(self.reck.s, 2))
        self.blocked_why = why
        self.progress_mark = None                   # standing on purpose is not being stuck
        return ZERO

    def _zone2(self, inp: Inputs):
        cfg = self.cfg
        self._terrain_watch(inp)
        s = self.reck.s

        for e in inp.dodge_events:
            if e.get("event") == "dodge" and not e.get("dry_run"):
                # Pupper's voice hears of it from /dodge/event itself; here it is only counted
                self.dodges += 1
                self._note("dodged", n=self.dodges, s=round(s, 1))

        # The end of the floor: a limit of the room, for safety, not where the survivor is. Measured straight
        # from the start mark: the steps before the line was set may have zig-zagged.
        if math.hypot(self.reck.x, self.reck.y) >= cfg.arrive.hard_stop:
            if self.blocked_why != "the end of the floor":
                self.blocked_why, self.blocked_since = "the end of the floor", inp.t
                self._note("end_of_floor", s=round(s, 2))
            self.relisten_until = None
            return ZERO                             # stands there until the operator: "found" or end
        if self._operator_line(inp):
            return None
        # Pupper is told nothing about where the survivor is. It finds the cover by seeing it: a tall
        # thing ahead, as wide as a board, at whatever distance it turns up. With the camera quiet it
        # cannot see the cover, so it stands still until the scans come back (HOLD if they do not). Before
        # the 30 Nov afternoon change it walked on blind until the operator's "found": in the soak it walked into the cardboard.
        if not self._scan_ok(inp) and not self.blind_noted:
            self.blind_noted = True
            self._note("camera_quiet", s=round(s, 2))
        stop = self._blind(inp)
        if stop is not None or self.state != ZONE2:
            return stop

        lane = self._lane(inp)
        if lane is not None:
            self.relisten_until = None
            return lane
        home = None
        ahead = self._tall_ahead(inp, cfg.arrive.cover_cone_deg)
        if ahead is not None and (self.cover_seen or ahead[2] >= cfg.arrive.cover_min_width):
            rng, centre, width, _ = ahead
            if not self.cover_seen:
                self.cover_seen = True
                self._note("cover_seen", range=round(rng, 2), s=round(s, 2))
            self.cover_range = rng
            if cfg.arrive.home_on_cover and rng > 0.8 and 0.5 <= width <= 2.5:
                # Steer the nose at the middle of the cover (at most home_max_deg off the nose at a time), not at
                # the line. Before 30 Nov the cover's bearing from the nose was taken as an angle from the line,
                # so Pupper turned only part of the way and walked past a cover it had seen.
                limit = math.radians(cfg.arrive.home_max_deg)
                home = self.reck.heading_error + max(-limit, min(limit, centre))

        if self.mux_dodging(inp):
            # the dodge has the legs; keep the wish alive so the mux hands straight back
            self.relisten_until = None
            return line_command(self.reck.d, self.reck.heading_error, cfg.walk.gauntlet, cfg.walk)
        # until_told: the team said "straight" (or jumped here): no more listening stops on the way
        stop = self._relisten(inp, may_start=not self.cfg.seek.until_told)
        if stop is not None:
            return stop
        if home is not None:
            return line_command(0.0, self.reck.heading_error, cfg.walk.gauntlet, cfg.walk, bias=home)
        return line_command(self.reck.d, self.reck.heading_error, cfg.walk.gauntlet, cfg.walk)

    @staticmethod
    def mux_dodging(inp: Inputs) -> bool:
        return inp.mux_source == "/dodge_cmd_vel"

    def _arrive(self, inp: Inputs):
        """Stopped in front of the cover (or something tall), and it stays stopped: the operator decides.
        "found" starts the comfort state; "resume" walks on once the lane is clear."""
        cfg = self.cfg.arrive
        waited = inp.t - self.t_state
        if not self.gave_up and waited > cfg.give_up_s:
            self.gave_up = True                     # nobody answered: tell the team, keep waiting
            self._note("no_answer", waited=int(waited))
            self._say("hold")
        elif not self.gave_up and not self.quiet and inp.t - self.arrived_said > cfg.repeat_s:
            self.arrived_said = inp.t
            self._say("arrived")
        return ZERO

    # ------------------------------------------------------------------ reporting
    def status(self) -> dict:
        r, c = self.reck, self.cfg.course
        x, y, yaw = r.course_pose()
        listening_state = self.state in LISTENING or self.state == ORIENT
        fix = self.collector.best(self.t, prior=self.target) if listening_state else None
        zone = {ORIENT: "turn and step", CONFIRM: "listen", ZONE1: "approach", REFIX: "second listen",
                ZONE2: "gauntlet", ARRIVE: "at the cover", RESCUE: "comfort"}.get(self.state, "")
        cue = EV.cue(self.state, quiet=self.quiet, s=r.s, course=c, reason=self.reason, motion=self.motion,
                     throws=self.throws if self.cfg.gauntlet.team_signal else None, arrive_why=self.arrive_why,
                     blocked=self.blocked_why if self.state in (ORIENT, CONFIRM, ZONE1, REFIX, ZONE2) else "")
        would = getattr(self, "would", None)
        return {
            "state": self.state, "in_state_s": round(self.t - self.t_state, 1),
            "run_s": round(self.t - self.t_run, 1) if self.t_run is not None and self.state != IDLE else 0.0,
            "motion": self.motion, "zone": zone,
            "s": round(r.s, 3), "d": round(r.d, 3), "heading_error_deg": round(math.degrees(r.heading_error), 1),
            "pose": [round(x, 3), round(y, 3), round(yaw, 4)], "line": r.course_line(),
            "has_line": r.line is not None, "walked_m": round(r.distance, 2),
            "listening": (self.state in LISTENING or self.relisten_until is not None) and not self.quiet
                         and self.listen_from is not None,
            "relisten": self.relisten_until is not None,
            "quiet": self.quiet, "quiet_for_s": round(max(0.0, self.quiet_until - self.t), 1),
            "bearings": [{"age": round(self.t - t, 1), "deg": round(math.degrees(diff(h, r.yaw)), 1), "used": u}
                         for t, h, u in self.heard],
            "fix": None if fix is None else {"deg": round(math.degrees(diff(fix.heading, r.yaw)), 1), "count": fix.count,
                                             "spread_deg": round(math.degrees(fix.spread), 1), "rejected": fix.rejected},
            "target_deg": None if self.target is None else round(math.degrees(diff(self.target, r.yaw)), 1),
            "steps": self.steps, "support": self.support, "echoes": self.echoes,
            "would_cmd": None if would is None else [round(v, 3) for v in would],
            "reason": self.reason if self.state in (PAUSED, HOLD) else "",
            "resume_state": self.resume_state, "arrive_why": self.arrive_why, "arrive_from": self.arrive_from,
            "lane_wait": self.lane_wait, "blocked": self.blocked_why,
            "checks": self.checks, "missing": self.missing,
            "cover_seen": self.cover_seen,
            "cover_range": self.cover_range, "dodges": self.dodges,
            "throws": self.throws, "team_signal": bool(self.cfg.gauntlet.team_signal),
            "arm_blocked": self.arm_blocked(),
            "cue": cue,
        }
