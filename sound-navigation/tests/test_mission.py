"""The mission logic, off the robot: angles, the position estimate, line following, and every
state of nav/mission.py driven with hand-made inputs. No ROS, no numpy."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nav import events as EV  # noqa: E402
from nav import mission as M  # noqa: E402
from nav.config import DemoConfig, apply, load_config  # noqa: E402
from nav.heading import FixCollector, circular_median, diff, wrap  # noqa: E402
from nav.reckon import Reckoner  # noqa: E402
from nav.steer import line_command  # noqa: E402

D = math.radians
ALIVE = {"imu": True, "walking": True, "sound": True, "terrain": True, "dodge": True, "voice": True}


# ------------------------------------------------------------------ angles
def test_angles_wrap():
    assert abs(diff(D(179), D(-179)) - D(-2)) < 1e-9
    assert abs(wrap(D(540)) - D(180)) < 1e-9


def test_median_ignores_an_echo():
    assert abs(circular_median([D(10), D(12), D(95)]) - D(12)) < 1e-9
    assert abs(circular_median([D(178), D(-179), D(-177)]) - D(-179)) < 1e-9


def test_a_fix_needs_bearings_that_agree():
    c = FixCollector(3, D(8), 14.0)
    c.add(0.0, D(20)); c.add(1.0, D(80))
    assert c.fix(1.0) is None
    c.add(2.0, D(23)); c.add(3.0, D(18))
    f = c.fix(3.0)
    assert f.count == 3 and f.rejected == 1 and abs(f.heading - D(20.33)) < D(0.1)
    assert c.fix(20.0) is None                      # old bearings are forgotten


def test_two_bearings_that_disagree_never_average():
    c = FixCollector(1, D(8), 14.0)
    c.add(0.0, D(0)); c.add(0.5, D(40))
    assert abs(c.best(1.0, prior=D(3)).heading - D(0)) < 1e-9       # the one nearer where the voice should be
    assert abs(c.best(1.0, prior=D(35)).heading - D(40)) < 1e-9


# ------------------------------------------------------------------ where Pupper is
def walk(r, seconds, cmd, yaw=0.0, t0=0.0):
    n = int(round(seconds * 20))
    for k in range(n + 1):
        r.update(t0 + 0.05 * k, cmd, yaw)
    return t0 + seconds


def test_reckoning_a_straight_walk():
    r = Reckoner(lag_s=0.0)
    r.update(0.0, None, 0.0)
    r.set_line(0.0, 0.0)
    walk(r, 4.0, (0.25, 0.0, 0.0))
    assert abs(r.s - 1.0) < 0.02 and abs(r.d) < 1e-6


def test_reckoning_uses_the_speed_factor_and_the_yaw():
    r = Reckoner(forward_factor=0.8, lag_s=0.0)
    r.update(0.0, None, D(90))
    r.set_line(D(90), 0.0)
    walk(r, 4.0, (0.25, 0.0, 0.0), yaw=D(90))
    assert abs(r.s - 0.8) < 0.02


def test_a_sideways_dodge_shows_as_offset_and_a_backward_one_as_lost_distance():
    r = Reckoner(lag_s=0.0)
    r.update(0.0, None, 0.0)
    r.set_line(0.0, 2.0)
    t = walk(r, 0.8, (0.0, 0.5, 0.0))
    assert abs(r.d - 0.4) < 0.03 and abs(r.s - 2.0) < 1e-6
    walk(r, 0.5, (-0.8, 0.0, 0.0), t0=t)
    assert abs(r.s - 1.6) < 0.05


def test_a_redrawn_line_keeps_the_distance():
    r = Reckoner(lag_s=0.0)
    r.update(0.0, None, 0.0)
    r.set_line(0.0, 0.0)
    walk(r, 1.0, (0.25, 0.0, 0.0))
    r.set_s(0.24)
    assert abs(r.s - 0.24) < 1e-9
    r.y += 0.3                                      # pushed off the line
    assert abs(r.d - 0.3) < 1e-9
    r.set_line(D(-5))
    assert abs(r.s - 0.24) < 1e-9 and abs(r.d) < 1e-9
    x, y, yaw = r.course_pose()
    assert abs(y - 0.3) < 1e-9 and abs(r.course_line()["heading"] - D(-5)) < 1e-9


# ------------------------------------------------------------------ line following
def test_steering_goes_back_to_the_line():
    w = DemoConfig().walk
    assert line_command(0.0, 0.0, 0.25, w) == (0.25, 0.0, 0.0)
    vx, vy, wz = line_command(0.3, 0.0, 0.25, w)    # left of the line: turn right
    assert wz < 0 and vy == 0.0 and 0.1 <= vx <= 0.25
    vx, _, wz = line_command(0.0, D(60), 0.25, w)   # facing well left: turn on the spot, to the right
    assert vx == 0.0 and wz == -w.max_yaw_rate
    _, _, wz = line_command(5.0, 0.0, 0.25, w)      # far off: never more than 25 degrees off the line
    assert abs(wz) <= w.max_yaw_rate


# ------------------------------------------------------------------ config and words
def test_config_refuses_names_it_does_not_know():
    with pytest.raises(KeyError):
        apply(DemoConfig(), {"course": {"lenght": 6.0}})
    with pytest.raises(KeyError):
        apply(DemoConfig(), {"corse": {}})
    assert apply(DemoConfig(), {"walk": {"cruise": "0.3"}}).walk.cruise == 0.3


def test_demo_yaml_matches_the_built_in_defaults():
    pytest.importorskip("yaml")
    cfg, base = load_config().to_dict(), DemoConfig().to_dict()
    cfg.pop("source"); base.pop("source")
    assert cfg == base, "config/demo.yaml and nav/config.py differ: change both, or say why in the README"


def test_the_lines_are_the_personalitys():
    assert set(EV.LINES) == set(EV.FALLBACK_LINES)
    if "callouts.py" in EV.LINES_SOURCE:
        assert EV.LINES == EV.FALLBACK_LINES, "personality/callouts.py changed a line: copy it into nav/events.py"
    assert EV.speak_time("refix") == 4.0 and EV.speak_time("fix") == 0.0
    for state in ("SEEK", "ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2", "ARRIVE", "RESCUE"):   # no phrase to say any more
        for throws in (None, True, False):
            assert "found me" not in EV.cue(state, throws=throws)["text"].lower(), state


# ------------------------------------------------------------------ the mission, state by state
# The step-and-listen of 30 Nov afternoon, which commits to a line (relisten stops, a second listen at 2 m).
# Most tests below were written for it and still check it; the demo now steps until told (seek.until_told),
# tested by the tests named "until told".
LINE = {"seek": {"until_told": False, "blend": 0.25, "accept_deg": 35.0}}


def line_cfg(**over):
    cfg = apply(DemoConfig(), LINE)
    return apply(cfg, over) if over else cfg


class Rig:
    """Feeds the mission by hand. The 'robot' stands wherever the test says it stands.
    cfg None: the 30 Nov afternoon flow (LINE). The demo's own flow: Rig(cfg=DemoConfig())."""

    def __init__(self, motion=True, cfg=None, alive=None, walking=True):
        self.m = M.Mission(cfg or line_cfg(), motion=motion)
        self.t = 100.0
        self.yaw = 0.0
        self.alive = dict(alive or ALIVE)
        self.walking = walking                      # the walking controller as last reported (None: no report)
        self.terrain = {"alive": True, "state": "REPORT", "mode": "report", "scan_fresh": True}
        self.dodge = {"alive": True, "state": "SEARCH", "armed": False}
        self.obstacles = []
        self.mux = "none"
        self.sent = None                            # the last command the mux passed to the legs
        self.events = []
        self.out = None

    def tick(self, seconds=0.05, **kw):
        n = max(1, int(round(seconds * 20)))
        for _ in range(n):
            self.t += 0.05
            inp = M.Inputs(t=self.t, yaw=self.yaw, cmd_vel=self.sent, mux_source=self.mux, terrain=dict(self.terrain),
                           obstacles=list(self.obstacles), dodge=dict(self.dodge), alive=dict(self.alive),
                           walking=self.walking, bearings=kw.pop("bearings", []),
                           commands=kw.pop("commands", []),
                           dodge_events=kw.pop("dodge_events", []), estop=kw.pop("estop", False),
                           imu_ok=kw.pop("imu_ok", True), tilt_deg=kw.pop("tilt_deg", 0.0))
            self.out = self.m.tick(inp)
            self.events += [name for name, _ in self.out.events]
            # the legs do what navigation asks unless something above it has the mux
            self.sent = self.out.cmd if self.mux in ("none", "/nav_cmd_vel") else self.sent
            if self.out.cmd is not None and self.mux == "none":
                self.yaw = wrap(self.yaw + self.out.cmd[2] * 0.05)
        return self.out

    def imu_silent(self, seconds):
        for _ in range(max(1, int(round(seconds * 20)))):
            self.tick(imu_ok=False)
        return self.out

    def cry(self, bearing_deg, n=3):
        for _ in range(n):
            self.tick(bearings=[(D(bearing_deg), 1.0)])
            self.tick(0.5)

    def to_seek(self):
        self.tick(commands=["start"])
        assert self.m.state == M.PREFLIGHT
        self.tick(8.0)
        assert self.m.state == M.SEEK
        self.tick(1.0)

    def until_listening(self, limit=600):
        """Through the step to the next stop, until Pupper stands still and listens (CONFIRM)."""
        for _ in range(limit):
            self.tick()
            if self.m.state == M.CONFIRM and self.m.status()["listening"]:
                return
        raise AssertionError(self.m.state)

    def to_zone1(self, bearing=0.0):
        """One bearing to set off on, then two more that agree, nose-on, at the next two stops."""
        self.to_seek()
        self.cry(bearing, n=1)
        assert self.m.state == M.ORIENT, self.m.state
        for _ in range(self.m.cfg.seek.max_steps):
            self.until_listening()
            self.cry(0.0, n=1)
            if self.m.state == M.ZONE1:
                return
        raise AssertionError(self.m.state)

    def to_zone2(self):
        self.tick(commands=["goto:ZONE2"])
        assert self.m.state == M.ZONE2
        self.tick(0.2)


def test_start_is_refused_until_everything_is_alive_and_can_be_forced():
    r = Rig(alive=dict(ALIVE, terrain=False))
    r.tick(commands=["start"])
    assert r.m.state == M.IDLE and r.events == ["preflight_failed"] and r.m.missing == ["terrain"]
    r.tick(commands=["start!"])
    assert r.m.state == M.PREFLIGHT and "start" in r.events
    no_imu = Rig(alive=dict(ALIVE, imu=False))
    no_imu.tick(commands=["start!"])
    assert no_imu.m.state == M.IDLE


def test_the_phrase_detector_is_not_part_of_the_mission():
    """30 Nov: "You found me, Pupper!" never worked. Nothing waits for the detector, and nothing it says ends a run."""
    assert "keyword" not in DemoConfig().safety.require
    assert not hasattr(M.Inputs(t=0.0), "keyword")
    r = Rig(alive={k: v for k, v in ALIVE.items() if k != "keyword"})
    r.tick(commands=["start"])
    assert r.m.state == M.PREFLIGHT and r.m.missing == []


def test_listening_states_hold_the_legs_so_gemini_cannot_walk_pupper_off():
    r = Rig()
    r.to_seek()
    assert r.out.cmd == M.ZERO and r.out.terrain_mode == "off" and r.out.arm_dodge is False
    quiet = Rig(cfg=apply(line_cfg(), {"safety": {"hold_still": False}}))
    quiet.to_seek()
    assert quiet.out.cmd is None                    # as before 29 Nov: nothing at all on the mux input


def test_the_sound_modules_right_is_pupper_s_right():
    """A cry the sound module puts 60 degrees to the RIGHT (demo.yaml: positive right) turns Pupper
    right, and the line it walks points right of where it started, never behind it."""
    from robot.sound_adapter import SoundAdapter
    import json
    adapter = SoundAdapter(DemoConfig().topics)
    left_rad = adapter.from_text(json.dumps({"bearing": 60.0}))[0]
    assert abs(math.degrees(left_rad) + 60.0) < 1e-6               # navigation: positive LEFT
    r = Rig()
    start = r.yaw
    r.to_seek()
    r.tick(bearings=[(left_rad, 1.0)])
    assert r.m.state == M.ORIENT                                    # one bearing is enough to set off
    r.tick(0.2)
    assert r.out.cmd[2] < 0 and r.out.cmd[0] == 0.0                 # turning right on the spot (ROS: positive is left)
    r.until_listening()
    assert abs(diff(r.yaw, start - D(60))) < D(8)
    assert abs(diff(r.m.reck.line.heading, start - D(60))) < D(1)
    x, y = r.m.reck.x, r.m.reck.y                                   # it stepped to the right of where it started
    assert math.hypot(x, y) > 0.2 and abs(diff(math.atan2(y, x), start - D(60))) < D(15)


def test_listening_states_hold_the_legs_still():
    """Zeros, not silence: silence handed the legs to Gemini's /llm_cmd_vel while the survivor called (29 Nov)."""
    r = Rig()
    r.to_seek()
    assert r.out.cmd == M.ZERO and r.out.terrain_mode == "off" and r.out.arm_dodge is False
    r.tick(5.0)
    assert r.out.cmd == M.ZERO
    dry = Rig(motion=False)
    dry.to_seek()
    assert dry.out.cmd is None                      # a dry run still publishes nothing at all


def test_it_turns_to_the_voice_even_if_gemini_tried_to_walk_it_somewhere():
    """29 Nov on the robot: "I hear you, I'm coming", and it never turned. With nothing from navigation
    on the mux, Gemini's motion tools had the legs; moving, no bearing counted, and no fix ever came."""
    r = Rig()
    r.to_seek()
    r.mux, r.sent = "/llm_cmd_vel", (-0.2, 0.0, 0.3)        # Gemini walks it backwards
    r.tick(0.1)
    assert r.out.cmd == M.ZERO                      # navigation is publishing, and it outranks /llm_cmd_vel...
    r.mux = "/nav_cmd_vel"; r.tick(0.1)             # ...so the mux gives it the legs and they stop
    assert r.sent == M.ZERO
    r.tick(1.0)
    r.cry(-60.0, n=1)
    assert r.m.state == M.ORIENT and "fix" in r.events


def test_bearings_do_not_count_while_pupper_is_talking_or_moving():
    r = Rig()
    r.tick(commands=["start"])
    for _ in range(4):                              # the opening line is still being said
        r.tick(bearings=[(D(30), 1.0)])
    r.tick(8.0)
    assert r.m.state == M.SEEK and r.m.collector.count(r.t) == 0
    r.sent = (0.3, 0.0, 0.0); r.mux = "/teleop_cmd_vel"     # being driven: not still
    r.tick(0.2)
    assert r.m.state == M.PAUSED


def test_one_bearing_and_it_sets_off_a_short_step_toward_it():
    """30 Nov: before, it stood until two bearings agreed (or 12 s after one); in the room two good ones
    in a row often never came. Now the first usable bearing turns it and it walks seek.step_m, then listens."""
    r = Rig()
    r.to_seek()
    r.tick(bearings=[(D(120), 1.0)])
    assert r.m.state == M.ORIENT and r.events[-3:] == ["fix", "heard", "step"]
    r.tick(0.5)
    assert r.out.cmd[2] > 0 and r.out.cmd[0] == 0.0  # the voice is to the left: turn left on the spot first
    walked = False
    for _ in range(300):
        r.tick()
        walked = walked or (r.out.cmd is not None and r.out.cmd[0] > 0.1)
        if r.m.state == M.CONFIRM:
            break
    assert walked and r.m.state == M.CONFIRM and r.out.cmd == M.ZERO        # stepped, then stands to listen
    assert abs(r.m.reck.s - r.m.cfg.seek.step_m) < 0.08 and abs(diff(r.yaw, D(120))) < D(10)
    assert r.out.terrain_mode == "report"           # its camera looks while it steps (the lane, the cover)


def test_it_steps_and_listens_until_the_bearings_agree_then_commits_to_its_line():
    r = Rig()
    r.to_seek()
    r.cry(40.0, n=1)
    r.until_listening()
    r.cry(4.0, n=1)                                 # agrees: the estimate moves a little, and it steps again
    assert "estimate" in r.events and r.m.state == M.ORIENT and r.m.steps == 2
    r.until_listening()
    r.cry(-2.0, n=1)                                # three that agree: this is the line
    assert r.m.state == M.ZONE1 and "line_set" in r.events and r.m.line_support == 3
    assert abs(diff(r.m.reck.line.heading, D(41))) < D(3)
    r.tick(1.0)
    assert r.out.cmd[0] > 0.2                       # and walks it


def test_a_far_bearing_is_an_echo_unless_it_repeats():
    r = Rig()
    r.to_seek()
    r.cry(0.0, n=1)
    r.until_listening()
    r.cry(0.0, n=1)                                 # two agree: the estimate is not a single bearing any more
    r.until_listening()
    heading = r.m.target
    r.cry(70.0, n=1)
    assert "echo_ignored" in r.events and r.m.state == M.CONFIRM and r.m.target == heading
    r.tick(r.m.cfg.seek.listen_s)                   # nothing else at this stop: it steps on toward what it believed
    assert "listen_quiet" in r.events and r.m.state == M.ORIENT
    r.until_listening()
    r.cry(70.0, n=1)                                # the same direction again: that is the voice
    assert abs(diff(r.m.target, heading + D(70))) < D(4) and r.m.state == M.ORIENT


def test_an_estimate_from_one_bearing_gives_way_to_the_next_one():
    r = Rig()
    r.to_seek()
    r.cry(0.0, n=1)
    r.until_listening()
    start = r.yaw
    r.cry(70.0, n=1)                                # one against one: the newer
    assert "echo_ignored" not in r.events and abs(diff(r.m.target, start + D(70))) < D(2)


def test_nothing_heard_at_its_stops_it_steps_on_and_commits_after_max_steps():
    r = Rig(cfg=apply(line_cfg(), {"seek": {"max_steps": 3}}))
    r.to_seek()
    r.cry(-30.0, n=1)
    for _ in range(400):
        r.tick(0.5)
        if r.m.state == M.ZONE1:
            break
    assert r.m.state == M.ZONE1 and r.m.steps == 3 and r.events.count("listen_quiet") == 3
    assert r.m.line_support == 1 and abs(diff(r.m.reck.line.heading, D(-30))) < D(1)


def test_no_sound_it_says_so_and_turns_a_quarter():
    r = Rig()
    r.to_seek()
    r.tick(21.0)
    assert "no_sound" in r.events and r.m.state == M.SEEK and r.out.cmd == M.ZERO
    for _ in range(1200):
        r.tick()
        if "turning_to_listen" in r.events:
            break
    r.tick(0.3)
    assert "turning_to_listen" in r.events and r.out.cmd[2] > 0
    r.tick(8.0)
    assert r.m.state == M.SEEK and abs(diff(r.yaw, D(90))) < D(6)


def test_orient_takes_the_short_way_round():
    r = Rig()
    r.yaw = D(170)
    r.to_seek()
    r.tick(bearings=[(D(30), 1.0)])                 # the voice is at 200 = -160 degrees
    assert r.m.state == M.ORIENT
    r.tick(0.3)
    assert r.out.cmd[2] > 0


def test_a_bearing_by_hand_is_the_line_at_once_while_stepping_or_walking():
    """A bearing given by hand (tools/pupper bearing): before 30 Nov a click while Pupper walked was dropped without a word."""
    r = Rig()
    r.to_seek()
    r.tick(commands=["bearing:25"])
    assert r.m.state == M.ZONE1 and r.m.line_support == 2 and abs(diff(r.m.reck.line.heading, D(25))) < D(1)
    w = Rig()
    w.to_zone2()
    w.tick(commands=["bearing:-20"])
    assert "line_redrawn" in w.events and abs(diff(w.m.reck.line.heading, D(-20))) < D(1)


def test_listening_stops_on_the_way_turn_the_line_toward_the_voice():
    # (the steps of the search already took it about 0.6 m along; the stops must come before the second listen at 2.1 m)
    r = Rig(cfg=apply(line_cfg(), {"relisten": {"every_m": 0.4}}))
    r.to_zone1()
    line0 = r.m.reck.line.heading
    r.m.reck.set_s(r.m.relisten_mark + 0.45); r.tick(0.1)
    assert "relisten" in r.events and r.out.cmd == M.ZERO          # stands, says nothing, listens
    r.tick(1.0)
    r.cry(20.0, n=1)                                                # the voice is 20 degrees left of the line
    assert "line_redrawn" in r.events                               # one good bearing ends the stop
    r.tick(0.5)
    assert r.out.cmd[0] > 0                                         # walks on, forward
    change = math.degrees(diff(r.m.reck.line.heading, line0))
    assert 12.0 < change < 16.0                                     # 0.7 of the way (keep 0.3)
    r.m.reck.set_s(r.m.relisten_mark + 0.45); r.tick(0.1); r.tick(6.5)
    assert r.events.count("relisten") == 2 and "relisten_quiet" in r.events   # heard nothing: line kept
    r.tick(0.2, commands=["throws_on"])
    r.m.reck.set_s(r.m.relisten_mark + 0.45); r.tick(1.0)
    assert r.events.count("relisten") == 2                          # never while the team throws


def test_far_off_at_a_stop_takes_two_that_agree_and_a_big_turn_is_capped():
    r = Rig(cfg=apply(line_cfg(), {"relisten": {"every_m": 0.3}}))
    r.to_zone1()                                                    # a line three bearings strong
    line0 = r.m.reck.line.heading
    r.m.reck.set_s(r.m.relisten_mark + 0.35); r.tick(1.5)
    r.cry(80.0, n=1); r.tick(6.0)
    assert "relisten_rejected" in r.events and abs(diff(r.m.reck.line.heading, line0)) < 1e-6
    r.m.reck.set_s(r.m.relisten_mark + 0.35); r.tick(1.5)
    r.cry(80.0, n=1)                                                # agrees with the one from the last stop
    assert "line_redrawn" in r.events
    assert abs(math.degrees(diff(r.m.reck.line.heading, line0)) - 45.0) < 0.5    # 0.7 x 80 = 56, capped at 45


def test_a_line_set_on_one_bearing_gives_way_to_the_next_one_heard():
    r = Rig(cfg=apply(line_cfg(), {"relisten": {"every_m": 0.3}, "seek": {"max_steps": 1}}))
    r.to_seek()
    r.cry(0.0, n=1)
    for _ in range(400):                                            # one step, nothing more heard: commits on it
        r.tick()
        if r.m.state == M.ZONE1:
            break
    assert r.m.state == M.ZONE1 and r.m.line_support == 1
    line0 = r.m.reck.line.heading
    r.m.reck.set_s(r.m.relisten_mark + 0.35); r.tick(1.5)
    r.cry(30.0, n=1)                                                # a strong line would call this an echo
    assert "line_redrawn" in r.events
    assert abs(math.degrees(diff(r.m.reck.line.heading, line0)) - 21.0) < 0.5


def test_dry_run_reports_but_never_moves_or_switches_a_reflex_on():
    r = Rig(motion=False)
    r.to_seek()
    r.cry(90.0, n=1)
    r.tick(2.0)
    assert r.m.state == M.ORIENT and r.out.cmd is None and r.m.status()["would_cmd"][2] > 0
    assert r.out.arm_dodge is False and r.out.terrain_mode == "report"


def test_a_tall_thing_in_the_lane_stops_it_until_it_is_gone_and_it_never_walks_around():
    """30 Nov: no walk-around, no back-off. Since the 30 Nov evening: something tall in the lane makes Pupper stand
    still in its stage (never "arrived"), and it walks on by itself once the lane has been clear for a second."""
    r = Rig()
    r.to_zone1()
    r.tick(0.5)
    assert r.out.terrain_mode == "report" and r.out.cmd[0] > 0.2
    r.obstacles = [cover(0.17, width=0.1)]          # part of Pupper in the camera's view: ignored
    r.tick(0.5)
    assert r.out.cmd[0] > 0.2 and "blocked" not in r.events
    r.obstacles = [cover(0.55, width=0.3)]          # a real thing in the lane
    r.tick(0.1)
    assert r.m.state == M.ZONE1 and "blocked" in r.events and r.out.cmd == M.ZERO and "arrived" not in r.events
    assert "tall" in r.m.blocked_why and r.m.status()["cue"]["who"] == "Operator"
    assert r.m.status()["blocked"] == r.m.blocked_why
    r.tick(60.0)
    assert r.m.state == M.ZONE1 and r.out.cmd == M.ZERO and r.out.terrain_mode == "report"   # stays stopped
    assert "hold" not in r.events and r.events.count("blocked") == 1   # standing on purpose is not being stuck
    r.obstacles = []                                # taken away: it walks on, a second later
    r.tick(0.5)
    assert r.out.cmd == M.ZERO and "lane_clear" not in r.events
    r.tick(0.7)
    assert "lane_clear" in r.events and r.out.cmd[0] > 0.2 and r.m.status()["blocked"] == ""
    seen = set()
    for state in M.RUN_ORDER:
        rr = Rig()
        rr.tick(commands=["goto:" + state]); rr.tick(0.5)
        seen.add(rr.out.terrain_mode)
    assert "avoid" not in seen                      # terrain agility never steers


def test_a_tall_thing_stops_a_step_too():
    r = Rig()
    r.to_seek()
    r.cry(0.0, n=1)
    r.tick(0.3)
    r.obstacles = [cover(0.5, width=1.2)]
    r.tick(0.1)
    assert r.m.state == M.ORIENT and "cover" in r.m.blocked_why and r.out.cmd == M.ZERO


def test_a_stop_on_the_first_step_is_not_arriving_and_dodging_can_be_armed():
    """The room, 30 Nov 15:46: 0.23 m into the first step a tall thing 0.26 m wide showed 0.56 m ahead. Pupper
    went to ARRIVE ("I'm here"), stayed there, and the operator's arm was refused (no dodging at the cover)."""
    r = Rig()
    r.to_seek()
    r.cry(-4.0, n=1)
    r.tick(0.5)
    assert r.m.state == M.ORIENT and r.out.cmd[0] > 0.2
    r.obstacles = [cover(0.56, width=0.26)]
    r.tick(0.2)
    assert r.m.state == M.ORIENT and r.out.cmd == M.ZERO and "arrived" not in r.events
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is True and r.m.status()["arm_blocked"] == ""
    r.tick(0.2, commands=["throws_off"])
    r.obstacles = []
    r.tick(3.0)
    assert r.m.state in (M.ORIENT, M.CONFIRM, M.ZONE1) and "arrived" not in r.events
    r.tick(commands=["found"])                      # only the operator ends the search
    assert r.m.state == M.RESCUE


def by_distance():
    """The behaviour before 2026-11-29: dodging armed by distance."""
    return apply(line_cfg(), {"gauntlet": {"team_signal": False}})


def test_second_listen_redraws_the_line():
    r = Rig(cfg=by_distance())
    r.to_zone1()
    r.m.reck.set_s(2.1); r.tick(0.1)
    assert r.m.state == M.REFIX and "refix" in r.events and r.out.terrain_mode == "report"
    r.sent = None
    r.tick(5.0)
    assert r.out.cmd == M.ZERO
    stood, s_there = r.yaw, r.m.reck.s
    r.cry(-6.0, n=2)
    assert r.m.state == M.ZONE2 and "line_redrawn" in r.events
    line = r.m.reck.line                            # drawn from where it stood, toward the voice, distance kept
    assert abs(diff(line.heading, stood + D(-6))) < D(1) and abs(line.s0 - s_there) < 0.02
    assert r.out.arm_dodge is True


def test_second_listen_rejects_an_echo_and_times_out():
    r = Rig()
    r.tick(commands=["goto:REFIX"]); r.tick(5.0)
    r.cry(60.0, n=1); r.tick(3.0)
    assert r.m.state == M.ZONE2 and "refix_rejected" in r.events
    r2 = Rig()
    r2.tick(commands=["goto:REFIX"]); r2.tick(12.0)
    assert r2.m.state == M.ZONE2 and "refix_timeout" in r2.events


def cover(rng, bearing=0.0, width=1.2):
    half = math.degrees(math.atan2(width / 2, max(rng, 0.2)))
    return {"nearest": rng, "bearing_deg": bearing, "left_deg": bearing + half, "right_deg": bearing - half,
            "width": width, "tall": True, "is_box": False}


def test_it_stops_at_the_cover_and_waits_for_the_operator():
    r = Rig(cfg=by_distance())
    r.to_zone2()
    r.obstacles = [cover(1.5)]                      # still only about 2 m along: the cover is wherever it is seen
    r.tick(0.3)
    assert "cover_seen" in r.events and r.m.state == M.ZONE2
    r.obstacles = [cover(0.55)]
    r.tick(0.2)
    # stands in front of it and never decides it has arrived: only the operator's "found" does (30 Nov evening)
    assert r.m.state == M.ZONE2 and "arrived" not in r.events and r.m.blocked_why == "the cover is in front of me"
    r.tick(1.0)
    assert r.out.cmd == M.ZERO                      # held still at the cover
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is False and "cover" in r.m.status()["arm_blocked"]   # a dodge could push it in
    r.tick(0.2, commands=["throws_off"])
    r.tick(40.0)
    assert r.m.state == M.ZONE2 and r.out.cmd == M.ZERO and "hold" not in r.events
    r.tick(commands=["found"])                      # the operator: it is the survivor
    assert r.m.state == M.RESCUE and "saved" in r.events and "found" in r.events


def test_it_homes_on_the_middle_of_the_cover_once_seen():
    """30 Nov: the cover's bearing from the nose was taken as an angle from the line, so Pupper turned only part
    of the way toward a cover it had seen, and walked past it."""
    r = Rig(cfg=apply(line_cfg(), {"relisten": {"enabled": False}}))
    r.to_zone2()
    r.yaw = D(-10)                                  # 10 degrees right of its line
    r.obstacles = [cover(2.0, bearing=15.0)]        # the cover 15 degrees left of the nose
    r.tick(0.1)
    assert r.out.cmd[2] > 1.5 * D(15) - 1e-6 or r.out.cmd[2] == r.m.cfg.walk.max_yaw_rate


def test_projectiles_on_it_stands_and_dodges_and_after_it_listens_and_walks_on():
    """29 Nov, the team's choice: stand still for the throws, then pick up the voice again."""
    r = Rig()
    r.to_zone2()
    r.m.reck.set_s(2.5); r.tick(0.5)                            # (a listening stop is due at 3.0)
    assert r.out.cmd[0] > 0                                     # walking to the voice
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is True and r.out.cmd == M.ZERO      # stops where it is, dodging armed
    assert "Pupper stands still" in r.m.status()["cue"]["text"]
    r.mux, r.sent = "/dodge_cmd_vel", (0.0, 0.4, 0.0)           # a ball: the dodge has the legs
    r.tick(0.5, dodge_events=[{"event": "dodge"}])
    r.mux = "none"
    r.tick(40.0)                                                # as long as the team throws: no HOLD for standing
    assert r.m.state == M.ZONE2 and r.out.cmd == M.ZERO and r.m.dodges == 1
    line0 = r.m.reck.line.heading
    r.tick(0.2, commands=["throws_off"])
    assert r.out.arm_dodge is False and "relisten" in r.events and r.out.cmd == M.ZERO   # listens first
    r.tick(1.0)
    r.cry(10.0, n=1)                                            # the voice, a little to the left now
    assert "line_redrawn" in r.events
    assert math.degrees(diff(r.m.reck.line.heading, line0)) > 5
    r.tick(0.5)
    assert r.out.cmd[0] > 0                                     # and walks on toward it


def test_projectiles_while_it_steps_it_stands_then_listens():
    r = Rig()
    r.to_seek()
    r.cry(0.0, n=1)
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is True and r.out.cmd == M.ZERO
    r.tick(30.0)
    assert r.m.state == M.ORIENT and r.out.cmd == M.ZERO
    r.tick(0.2, commands=["throws_off"])
    assert r.m.state == M.CONFIRM and r.out.arm_dodge is False


def test_the_team_arms_and_disarms_dodging_wherever_pupper_is():
    """With stand_for_throws off: it keeps walking to the voice while dodging (before 29 Nov evening)."""
    r = Rig(cfg=apply(line_cfg(), {"gauntlet": {"stand_for_throws": False}}))
    r.to_zone1()
    assert r.out.arm_dodge is False and r.out.terrain_mode == "report"
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is True and r.out.terrain_mode == "report" and "throws_on" in r.events
    assert r.m.status()["throws"] is True and r.m.status()["cue"]["who"] == "Throwers"
    assert r.out.cmd is not None and r.out.cmd[0] > 0           # still walking toward the voice
    r.m.reck.set_s(2.1); r.tick(1.0)
    assert r.m.state == M.REFIX and r.out.arm_dodge is True     # listening again, still armed
    r.tick(5.0); r.cry(-4.0, n=2)
    assert r.m.state == M.ZONE2 and r.out.arm_dodge is True
    r.tick(0.2, commands=["throws_off"])
    assert r.out.arm_dodge is False and "throws_off" in r.events
    assert r.out.cmd is not None and r.out.cmd[0] > 0           # and carries on to the survivor


def test_without_the_signal_dodging_stays_off_all_the_way():
    r = Rig()
    r.to_zone2()
    r.m.reck.set_s(4.0); r.tick(1.0)
    assert r.out.arm_dodge is False
    r.tick(commands=["throws_off"])                             # off when already off: nothing happens
    assert "throws_off" not in r.events


def test_why_dodging_is_not_armed_is_said():
    r = Rig(motion=False)
    r.to_zone2()
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is False and r.m.status()["arm_blocked"] == "Allow motion is off"
    r.tick(0.2, commands=["motion_on"])
    assert r.out.arm_dodge is True and r.m.status()["arm_blocked"] == ""
    r.tick(commands=["pause"])
    assert r.out.arm_dodge is False and "paused" in r.m.status()["arm_blocked"]


def test_found_ends_the_search_from_any_state_of_a_run():
    """30 Nov: one operator command, from anywhere in a run (paused and held too), and comfort starts."""
    for stage in ("SEEK", "ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2", "ARRIVE"):
        r = Rig()
        r.tick(commands=["goto:" + stage]); r.tick(0.5)
        r.tick(0.2, commands=["throws_on"])
        r.tick(commands=["found"])
        assert r.m.state == M.RESCUE and "saved" in r.events and "found" in r.events, stage
        assert r.out.arm_dodge is False and r.out.terrain_mode == "off" and r.m.throws is False
        assert r.m.status()["zone"] == "comfort"
        r.tick(1.0)
        assert r.out.cmd is None                                # stands still: nothing on the legs from navigation
    r = Rig()
    r.to_seek()
    r.tick(commands=["phrase"])                                 # the old word still works
    assert r.m.state == M.RESCUE
    r = Rig()
    r.to_zone2()
    r.tick(commands=["pause"])
    r.tick(commands=["found"])                                  # paused, and still it ends the search
    assert r.m.state == M.RESCUE
    r.tick(commands=["resume"])                                 # pressed by mistake: back to where it was paused from
    assert r.m.state == M.ZONE2
    r.imu_silent(3.5)                                           # a lasting silence: HOLD
    assert r.m.state == M.HOLD
    r.tick(commands=["found"])
    assert r.m.state == M.RESCUE
    idle = Rig()
    idle.tick(commands=["found"])
    assert idle.m.state == M.IDLE                               # nothing to end


def test_the_end_of_the_floor_and_a_quiet_camera():
    r = Rig()
    r.to_zone2()
    r.m.reck.x = 7.25; r.tick(0.1)                             # straight from the start mark
    assert r.m.state == M.ZONE2 and "floor" in r.m.blocked_why and r.out.cmd == M.ZERO   # a room limit: it waits
    assert "end_of_floor" in r.events and "arrived" not in r.events
    r.tick(5.0)
    assert r.out.cmd == M.ZERO and r.events.count("end_of_floor") == 1
    r2 = Rig(cfg=apply(line_cfg(), {"relisten": {"enabled": False}}))
    r2.to_zone2()
    r2.terrain["scan_fresh"] = False                # blind: it cannot see the cover, so it stands still
    r2.m.reck.set_s(6.05); r2.tick(0.5)
    assert r2.m.state == M.ZONE2 and r2.events.count("camera_quiet") == 1 and r2.out.cmd == M.ZERO
    r2.tick(commands=["found"])                     # the operator stops it
    assert r2.m.state == M.RESCUE


def test_a_stale_scan_stops_the_walk_even_with_terrain_alive():
    """Soak seeds 128 and 262 (30 Nov): the camera's scans stopped while /terrain/state kept coming, and Pupper
    walked on with an empty obstacle list, through a carton and into the cover. Now it stands still until a
    fresh scan comes, walks on when one does, and says HOLD if none comes within safety.scan_hold_s."""
    sf = DemoConfig().safety
    for stage in ("ZONE1", "ZONE2"):
        r = Rig(cfg=apply(line_cfg(), {"relisten": {"enabled": False}}))
        r.terrain["scan_age"] = 0.1
        r.tick(commands=["goto:" + stage]); r.tick(0.5)
        assert r.m.state == stage and r.out.cmd[0] > 0
        r.terrain["scan_age"] = sf.scan_stale_s + 0.05    # just stale: alive, scan_fresh still True, no obstacles
        r.tick(0.1)
        assert r.m.state == stage and r.out.cmd == M.ZERO and "scan_stale" in r.events
        r.terrain["scan_age"] = 0.1
        r.tick(0.2)
        assert r.out.cmd[0] > 0 and "scan_back" in r.events
        r.terrain["scan_age"] = 5.0
        r.tick(sf.scan_hold_s - 1.0)
        assert r.m.state == stage and r.out.cmd == M.ZERO
        r.tick(2.0)
        assert r.m.state == M.HOLD and "camera scan" in r.m.reason
        r.terrain["scan_age"] = 0.1
        r.tick(commands=["resume"]); r.tick(0.2)
        assert r.m.state == stage and r.out.cmd[0] > 0
    # stepping toward the voice (ORIENT) stands still the same way
    r = Rig()
    r.terrain["scan_age"] = 0.1
    r.to_seek()
    r.cry(0.0, n=1)
    assert r.m.state == M.ORIENT
    r.terrain["scan_age"] = 2.0
    r.tick(0.2)
    assert r.m.state == M.ORIENT and r.out.cmd == M.ZERO


def test_navigation_is_never_told_where_the_survivor_is():
    """The same run, with the survivor's place in the config moved from 3 m to 9 m: navigation does
    exactly the same, command for command. It only finds the survivor by sound and sight."""
    def run(cover_near):
        r = Rig(cfg=apply(line_cfg(), {"course": {"cover_near": cover_near, "length": cover_near - 0.4}}))
        r.to_zone1(bearing=40.0)
        trace = []
        for k in range(400):
            if k == 60:
                r.m.reck.set_s(2.1)
            if 120 <= k < 125:
                r.tick(bearings=[(D(-4.0), 1.0)])
            r.obstacles = [cover(1.2)] if k > 300 else []
            r.tick(0.1)
            trace.append((r.m.state, r.out.cmd and tuple(round(v, 6) for v in r.out.cmd), round(r.m.reck.line.heading, 6)))
        return trace, r.events
    near, far = run(3.0), run(9.0)
    assert near == far
    assert "line_redrawn" in near[1] and "cover_seen" in near[1]


def test_dodges_are_counted_but_not_announced_twice():
    r = Rig()
    r.to_zone2()
    r.tick(dodge_events=[{"event": "dodge", "dry_run": False}])
    r.tick(dodge_events=[{"event": "dodge", "dry_run": True}, {"event": "throw_seen"}])
    assert r.m.dodges == 1 and "dodged" in r.events and "dodge" not in r.events


def test_joystick_pauses_and_lets_go_estop_needs_resume():
    r = Rig()
    r.to_zone2()
    r.mux = "/teleop_cmd_vel"; r.sent = (0.0, 0.3, 0.0)
    r.tick(1.0)
    assert r.m.state == M.PAUSED and r.out.arm_dodge is False
    moved = 0.3 * r.m.cfg.reckon.sideways_factor    # a second at 0.3 m/s commanded, at the legs' measured speed
    assert abs(r.m.reck.d - moved) < 0.05           # the nudge is counted
    r.mux = "none"; r.sent = None
    r.tick(1.5)
    assert r.m.state == M.ZONE2
    r.tick(estop=True)
    assert r.m.state == M.PAUSED
    r.tick(3.0)
    assert r.m.state == M.PAUSED
    r.tick(commands=["resume"])
    assert r.m.state == M.ZONE2


def test_it_pauses_for_the_walking_controller_only_on_a_fresh_report_that_none_is_active():
    """30 Nov: a slow or missing controller list (a busy Pi) paused the run the moment Pupper had to move."""
    r = Rig(walking=None)
    r.to_seek()
    r.cry(30.0, n=1)
    r.tick(1.0)
    assert r.m.state == M.ORIENT and "walking_unknown" in r.events
    r.walking = False
    r.tick(0.1)
    assert r.m.state == M.PAUSED and "walking controller" in r.m.reason


def test_no_progress_for_long_it_holds_and_never_walks_backwards():
    r = Rig()
    r.to_zone1()
    r.mux, r.sent = "/dodge_cmd_vel", M.ZERO        # something above navigation holds the legs
    for _ in range(60):
        r.tick(0.5)
        assert r.out.cmd is None or r.out.cmd[0] >= 0
    assert r.m.state == M.HOLD and "no progress" in r.m.reason


def test_end_run_and_starting_from_a_stage():
    r = Rig()
    r.to_zone2()
    r.tick(0.2, commands=["throws_on"])
    r.tick(commands=["end"])
    assert r.m.state == M.DONE and "cancelled" in r.events and r.m.throws is False     # End also disarms
    r.tick(3.0)
    assert r.m.state == M.IDLE and r.out.arm_dodge is False
    r.tick(commands=["goto:ARRIVE"])
    assert r.m.state == M.ARRIVE and abs(r.m.reck.s - r.m.cfg.course.length) < 1e-6 and "arrived" in r.events
    r.tick(commands=["goto:ZONE1"])                 # not while a run is going
    assert r.m.state == M.ARRIVE


def test_status_is_json_and_carries_a_cue():
    import json
    r = Rig()
    r.to_seek()
    st = json.loads(json.dumps(r.m.status()))
    assert st["state"] == "SEEK" and st["cue"]["who"] == "Survivor" and "Help" in st["cue"]["text"]


def test_a_stage_cannot_be_jumped_to_from_pause_hold_or_rescue():
    r = Rig()
    r.to_zone2()
    r.tick(commands=["pause"])
    r.tick(commands=["goto:ZONE1"])
    assert r.m.state == M.PAUSED and abs(r.m.reck.s - r.m.cfg.course.refix_at) < 0.5
    r.tick(commands=["resume"])
    r.imu_silent(3.5)                                           # a lasting silence: HOLD
    assert r.m.state == M.HOLD
    r.tick(commands=["goto:ZONE1"])
    assert r.m.state == M.HOLD
    r.tick(commands=["end"])
    r.tick(3.0)
    r.tick(commands=["goto:ARRIVE"])                            # from idle it is allowed
    r.tick(commands=["found"])
    assert r.m.state == M.RESCUE
    r.tick(commands=["goto:ZONE1"])
    assert r.m.state == M.RESCUE


def test_dodging_can_be_armed_by_hand_outside_a_run_but_never_in_comfort():
    """Like projectile-dodging's `robot/watch.sh arm`, but through navigation (which keeps the dodge node's
    arm in step every second, so an arm sent around it would be undone)."""
    r = Rig()
    r.tick(0.2)
    assert r.m.state == M.IDLE and r.out.arm_dodge is False
    r.tick(0.2, commands=["throws_on"])
    assert r.out.arm_dodge is True and r.out.cmd is None and r.out.terrain_mode == "off"   # dodging only
    r.tick(0.2, commands=["throws_off"])
    assert r.out.arm_dodge is False
    dry = Rig(motion=False)
    dry.tick(0.2, commands=["throws_on"])
    assert dry.out.arm_dodge is False                               # Allow motion off: never armed
    c = Rig()
    c.tick(commands=["goto:RESCUE"]); c.tick(0.5)
    c.tick(0.2, commands=["throws_on"])
    assert c.m.throws is False and c.out.arm_dodge is False          # the game has the legs in comfort


# ------------------------------------------------------------------ until told (the demo since 30 Nov evening)
def test_until_told_it_listens_turns_and_steps_and_never_commits_by_itself():
    """From the live demo: too many stages and stops to follow the voice. Now: listen, turn to it, walk
    seek.step_m, again, for as long as the run lasts. No line, no listening stops, no second listen."""
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    r.cry(0.0, n=1)
    seen = set()
    for _ in range(r.m.cfg.seek.max_steps + 3):     # agreeing bearings, more than ever committed before
        r.until_listening()
        seen.add(r.m.state)
        r.cry(0.0, n=1)
        seen.add(r.m.state)
    assert seen <= {M.ORIENT, M.CONFIRM} and r.m.steps > r.m.cfg.seek.max_steps
    assert "line_set" not in r.events and "relisten" not in r.events and "refix" not in r.events
    assert abs(r.m.reck.s - r.m.steps * r.m.cfg.seek.step_m) < 0.1 * r.m.steps     # about 0.3 m a step


def test_until_told_it_turns_fully_to_what_it_just_heard():
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    r.cry(0.0, n=1)
    r.until_listening()
    facing = r.yaw
    r.cry(30.0, n=1)                                # 30 degrees to the left now
    assert r.m.state == M.ORIENT and abs(diff(r.m.target, facing + D(30))) < D(1)
    r.tick(0.3)
    assert r.out.cmd[2] > 0                         # turning left toward it
    r.until_listening()
    r.cry(-100.0, n=1)                              # far behind it, once: an echo, it keeps its way
    assert "echo_ignored" in r.events and r.m.state == M.CONFIRM


def test_until_told_nothing_heard_it_steps_on_the_way_it_was_going():
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    r.cry(-20.0, n=1)
    heading = r.m.target
    r.until_listening()
    r.tick(r.m.cfg.seek.listen_s + 0.2)
    assert "listen_quiet" in r.events and r.m.state == M.ORIENT and r.m.target == heading


def test_dodge_arm_stops_the_stepping_and_disarm_listens_and_steps_again():
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    r.cry(0.0, n=1)
    r.tick(0.5)
    r.tick(0.2, commands=["throws_on"])
    s = r.m.reck.s
    r.tick(5.0)
    assert r.out.cmd == M.ZERO and r.out.arm_dodge is True and abs(r.m.reck.s - s) < 0.02    # stands and dodges
    r.tick(0.2, commands=["throws_off"])
    assert r.m.state == M.CONFIRM and r.out.arm_dodge is False                  # listens first
    r.until_listening()
    r.cry(10.0, n=1)
    assert r.m.state == M.ORIENT                                                # and steps toward it again


def test_straight_ends_the_stepping_and_walks_on_without_stopping_to_listen():
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    r.cry(25.0, n=1)
    r.until_listening()
    heading = r.m.target
    r.tick(0.2, commands=["straight"])
    assert r.m.state == M.ZONE2 and "line_set" in r.events
    assert abs(diff(r.m.reck.line.heading, heading)) < D(1)
    r.tick(20.0)
    assert r.m.state == M.ZONE2 and r.out.cmd[0] > 0.2                          # still walking, forward
    assert "relisten" not in r.events and "refix" not in r.events
    r.obstacles = [cover(0.4)]
    r.tick(0.5)
    assert r.out.cmd == M.ZERO and "blocked" in r.events                        # stops at the cardboard
    r.tick(commands=["found"])
    assert r.m.state == M.RESCUE


def test_straight_from_seek_walks_the_way_its_nose_points():
    r = Rig(cfg=DemoConfig())
    r.yaw = D(50)
    r.to_seek()
    r.tick(0.2, commands=["straight"])
    assert r.m.state == M.ZONE2 and abs(diff(r.m.reck.line.heading, D(50))) < D(1)


def test_every_bearing_above_the_threshold_is_acted_on_whatever_its_check():
    """30 Nov evening, the team's decision: sound.min_confidence 0. A bearing the dji checks marked
    inconsistent (confidence 0) or off in fit (0.3) still turns Pupper and starts a step in the stripped run."""
    assert DemoConfig().sound.min_confidence == 0.0
    for conf in (0.0, 0.3):
        r = Rig(cfg=DemoConfig())                                           # the stripped run's own settings
        r.to_seek()
        r.tick(bearings=[(D(40.0), conf)])
        r.tick(0.5)
        assert r.m.state == M.ORIENT and "heard" in r.events, conf
        assert r.m.heard and r.m.heard[-1][2] is True                         # marked used
    # the old rule still works when asked for (config): a confidence-0 bearing is then only logged
    r = Rig(cfg=apply(DemoConfig(), {"sound": {"min_confidence": 0.5}}))
    r.to_seek()
    r.tick(bearings=[(D(40.0), 0.0)])
    r.tick(0.5)
    assert r.m.state == M.SEEK and r.m.heard[-1][2] is False


def test_a_short_imu_silence_stands_pupper_still_and_it_carries_on():
    """1 Dec: navigation's process held up on a busy Pi reads the IMU late (robot recordings: the IMU itself
    publishes every 3.9 ms). A second of silence stands Pupper still in its stage; it carries on by itself."""
    r = Rig()
    r.to_zone2()
    hold = r.m.cfg.safety.imu_hold_s
    r.imu_silent(hold - 0.5)
    assert r.m.state == M.ZONE2 and r.out.cmd == M.ZERO and "imu_quiet" in r.events and "hold" not in r.events
    r.tick(0.5)
    assert r.m.state == M.ZONE2 and "imu_back" in r.events and r.out.cmd[0] > 0      # walking again
    r.imu_silent(hold + 0.2)
    assert r.m.state == M.HOLD and "IMU" in r.m.reason
    idle = Rig()
    idle.imu_silent(5.0)
    assert idle.m.state == M.IDLE and "imu_quiet" not in idle.events                # nothing to stop when idle


def test_the_end_of_the_floor_stops_the_steps_too():
    """1 Dec: in the demo's flow (seek.until_told) the whole search is listen, turn, step; arrive.hard_stop
    stopped only zone 2, so nothing stopped the steps at the end of the floor."""
    r = Rig(cfg=DemoConfig())
    r.to_seek()
    for _ in range(200):
        r.tick(bearings=[(D(0.0), 1.0)])
        if r.m.state == M.ORIENT:
            break
    assert r.m.state == M.ORIENT
    r.m.reck.x, r.m.reck.y = r.m.cfg.arrive.hard_stop + 0.05, 0.0
    r.tick(0.5)
    assert r.m.state == M.ORIENT and r.out.cmd == M.ZERO and "end_of_floor" in r.events
    assert "floor" in r.m.blocked_why and "arrived" not in r.events
    r.tick(5.0)
    assert r.out.cmd == M.ZERO and r.events.count("end_of_floor") == 1
    r.tick(commands=["found"])
    assert r.m.state == M.RESCUE
