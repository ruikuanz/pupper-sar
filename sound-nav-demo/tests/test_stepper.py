"""The sound-navigation side demo's logic (stepper.py) and its simulated room (room_sim.py).
NOT PART OF THE SEARCH-AND-RESCUE DEMO.   python3 -m pytest sound-nav-demo/tests -q"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import room_sim as sim  # noqa: E402
from stepper import BRAKE, LISTEN, TURN, WALK, ZERO, Settings, Stepper  # noqa: E402


class Rig:
    """Ticks the stepper at 20 Hz; yaw follows the commanded turn exactly."""
    def __init__(self, **kw):
        self.s = Stepper(Settings(**kw))
        self.t, self.yaw, self.cmd, self.events = 0.0, 0.0, ZERO, []

    def run(self, seconds):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.cmd, ev = self.s.tick(self.t, self.yaw)
            self.events += [n for n, _ in ev]
            self.yaw += self.cmd[2] * 0.05
            self.t += 0.05
        return self


def test_it_stands_and_listens_and_ignores_bearings_while_settling():
    r = Rig().run(0.5)
    assert r.s.state == LISTEN and r.cmd == ZERO and "listening" in r.events
    assert not r.s.bearing(r.t, 40.0)                  # still settling
    r.run(1.0)
    assert not r.s.bearing(r.t, 40.0, confidence=0.2)  # not sure enough
    r.run(30.0)
    assert r.s.state == LISTEN and r.cmd == ZERO and "still_listening" in r.events   # nothing heard: waits


def test_a_bearing_to_the_right_turns_it_right_then_it_walks_steps_and_stops():
    r = Rig().run(1.5)
    assert r.s.bearing(r.t, 60.0)                      # 60 degrees to the right
    r.run(0.1)
    assert r.s.state == TURN and r.cmd[2] < 0          # right = negative yaw rate (ROS)
    r.run(2.0)                                         # about 1.5 s to turn 60 degrees at 0.8 rad/s
    assert r.s.state == WALK and abs(math.degrees(r.yaw) + 60.0) < 7.0
    assert r.cmd[0] == 0.3
    assert not r.s.bearing(r.t, -90.0)                 # heard while moving: ignored
    r.run(3.0)
    assert r.s.state in (BRAKE, LISTEN) and r.cmd == ZERO
    r.run(1.0)
    assert r.s.state == LISTEN and r.events.count("listening") == 2


def test_nearly_straight_ahead_it_walks_without_turning_and_keeps_going_round():
    r = Rig().run(1.5)
    r.s.bearing(r.t, 4.0)
    r.run(0.1)
    assert r.s.state == WALK and "walking" in r.events
    for k in range(5):                                 # it never ends by itself
        r.run(5.0)
        r.s.bearing(r.t, -3.0)
    assert r.s.steps >= 5 and r.s.state in (WALK, BRAKE, LISTEN)


def test_agree_two_waits_for_two_bearings_that_agree():
    r = Rig(agree=2).run(1.5)
    r.s.bearing(r.t, 30.0); r.s.bearing(r.t + 0.1, -70.0)
    r.run(0.2)
    assert r.s.state == LISTEN                         # they disagree
    r.s.bearing(r.t, 36.0)
    r.run(0.1)
    assert r.s.state == TURN and abs(math.degrees(r.s.target) + 33.0) < 1.0   # the mean of 30 and 36
    r2 = Rig(agree=2).run(1.5)
    r2.s.bearing(r2.t, 178.0); r2.s.bearing(r2.t, -176.0)
    r2.run(0.1)
    assert r2.s.state == TURN and abs(abs(math.degrees(r2.s.target)) - 179.0) < 1.0   # behind, not ahead


def test_the_speed_and_step_are_what_was_asked():
    r = Rig(speed=0.2, walk_s=1.0).run(1.5)
    r.s.bearing(r.t, 0.0)
    r.run(0.1)
    assert r.cmd[0] == 0.2
    r.run(1.0)
    assert r.s.state == BRAKE


def test_in_a_simulated_room_it_follows_a_source_that_moves():
    """A source jumping to a new place every 60 s, noisy bearings and echoes: Pupper gets near each place."""
    d = [x for k in range(20) for x in sim.run(k)["dist_before_move"]]
    assert statistics.median(d) < 0.6 and sum(x <= 1.0 for x in d) / len(d) > 0.7, sorted(d)
