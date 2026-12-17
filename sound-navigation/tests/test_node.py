"""robot/nav_node.py and robot/sound_adapter.py off the robot: the real node code on a fake ROS."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "robot"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ros  # noqa: E402
from nav.config import Topics  # noqa: E402
from sound_adapter import SoundAdapter  # noqa: E402

D = math.radians


# ------------------------------------------------------------------ the sound module's convention
def test_adapter_default_is_the_modules_convention_degrees_right_positive_in_json():
    # sound-localization/localize_angle.py prints 0 = nose, positive to the RIGHT; navigation is left positive
    a = SoundAdapter(Topics())
    assert a.from_text('{"bearing": 30, "confidence": 0.7}') == (pytest.approx(D(-30)), 0.7)
    assert a.from_text("-45")[0] == pytest.approx(D(45))
    assert a.from_text('{"azimuth_deg": 10}')[0] == pytest.approx(D(-10))     # other common names are understood
    left = SoundAdapter(Topics(sound_positive="left"))
    assert left.from_text('{"bearing": 30}')[0] == pytest.approx(D(30))
    assert a.from_text("help") is None and a.from_text('{"bearing": "left"}') is None and a.from_text("true") is None


def test_adapter_compass_convention_and_offset_and_radians():
    compass = SoundAdapter(Topics(sound_positive="right"))
    assert compass.convert(30) == pytest.approx(D(-30))
    turned = SoundAdapter(Topics(sound_zero_deg=90.0, sound_positive="left"))          # the module's zero is Pupper's left side
    assert turned.convert(0) == pytest.approx(D(90)) and turned.convert(-90) == pytest.approx(0.0)
    rad = SoundAdapter(Topics(sound_units="rad", sound_type="float32", sound_positive="left"))
    assert rad.parse(fake_ros.Float32(data=math.pi / 2))[0] == pytest.approx(math.pi / 2)
    wraps = SoundAdapter(Topics(sound_positive="left"))
    assert wraps.convert(350) == pytest.approx(D(-10))
    vec = SoundAdapter(Topics(sound_type="vector3", sound_positive="left"))
    assert vec.parse(fake_ros.Vector3Stamped(vector=fake_ros.Vector3(x=0.0, y=1.0)))[0] == pytest.approx(D(90))
    with pytest.raises(ValueError):
        SoundAdapter(Topics(sound_type="morse"))


def test_fake_sound_tool_inverts_the_adapter():
    sys.path.insert(0, str(ROOT / "tools"))
    import fake_sound
    for topics in (Topics(), Topics(sound_positive="right", sound_zero_deg=90.0), Topics(sound_units="rad")):
        a = SoundAdapter(topics)
        for left in (-120.0, -5.0, 0.0, 33.0, 170.0):
            assert a.convert(fake_sound.to_module(a, left)) == pytest.approx(D(left))


# ------------------------------------------------------------------ the node
class Rig:
    def __init__(self, motion, tmp_path):
        self.bus = fake_ros.install({"motion": motion, "log": False})
        sys.modules.pop("nav_node", None)
        import nav_node
        self.t = 500.0
        nav_node.NavNode.now = lambda *_: self.t
        nav_node.NavNode._voice_watch = lambda self_: None        # no HTTP in tests
        self.node = nav_node.NavNode()
        self.node.cfg.comfort.command = ""                         # never the real game from a test
        self.tick = self.node.timers[0][1]
        self.bus.publishers.add("/sound/bearing")

    def watch(self):
        """tools/pupper starts listening."""
        self.bus.subs.setdefault("/nav/telemetry", []).append(lambda _m: None)

    def run(self, seconds, **topics):
        for _ in range(int(round(seconds * 20))):
            self.t += 0.05
            self.bus.publish("/imu_sensor_broadcaster/imu", fake_ros.Imu())
            self.bus.publish("/keyword/status", fake_ros.String(data='{"alive": true, "level_db": [-40]}'))
            self.bus.publish("/terrain/state", fake_ros.String(data='{"state": "CRUISE", "mode": "off"}'))
            self.bus.publish("/terrain/obstacles", fake_ros.String(data="[]"))   # every scan, as terrain_node.py does
            self.bus.publish("/dodge/state", fake_ros.String(data=json.dumps({"state": "SEARCH", "armed": self.armed()})))
            for topic, text in topics.items():
                self.bus.publish(topic, fake_ros.String(data=text))
            self.tick()

    def armed(self):
        calls = [r.data for name, r in self.bus.calls if name == "/dodge/arm"]
        return calls[-1] if calls else False

    def cmd(self, text):
        self.bus.publish("/nav/command", fake_ros.String(data=text))

    def events(self):
        return [json.loads(m.data) for m in self.bus.sent.get("/nav/event", [])]

    def sent(self, topic):
        return self.bus.sent.get(topic, [])


def test_dry_run_node_listens_reports_and_publishes_no_velocity(tmp_path):
    r = Rig(False, tmp_path)
    r.run(1.5)
    assert r.sent("/nav/telemetry") == []                           # nobody is watching: nothing is built or sent
    r.watch()
    r.cmd("start")
    r.run(8.0)
    assert 30 <= len(r.sent("/nav/telemetry")) <= 45                # five a second, not twenty
    for _ in range(3):
        r.bus.publish("/sound/bearing", fake_ros.String(data='{"bearing": -90}'))   # localize_angle.py: -90 is left
        r.run(0.6)
    names = [e["event"] for e in r.events()]
    assert names[:3] == ["start", "fix", "heard"], names
    assert all(e.get("dry_run") is True for e in r.events())        # so Pupper does not say it is coming
    assert r.sent("/nav_cmd_vel") == []
    state = json.loads(r.sent("/nav/state")[-1].data)
    assert state["state"] == "ORIENT" and state["would_cmd"][2] > 0 and state["motion"] is False
    assert r.sent("/terrain/mode")[-1].data == "report"
    snap = json.loads(r.sent("/nav/telemetry")[-1].data)
    assert snap["mode"] == "robot" and snap["alive"]["sound"] and snap["alive"]["walking"] and snap["nav"]["target_deg"] > 80


def test_node_with_motion_turns_walks_and_arms_the_dodge_on_the_teams_signal(tmp_path):
    r = Rig(True, tmp_path)
    r.run(1.5)
    r.cmd("start")
    r.run(8.0)
    held = list(r.sent("/nav_cmd_vel"))                             # zeros while it listens: they hold the mux
    assert len(held) > 100 and all(m.linear.x == 0 and m.angular.z == 0 for m in held)
    r.run(1.0)
    assert len(r.sent("/nav_cmd_vel")) > len(held) + 15             # ...the whole time, so Gemini cannot walk it
    states = []
    for _ in range(80):                                             # the survivor keeps calling, straight ahead
        r.bus.publish("/sound/bearing", fake_ros.String(data='{"bearing": 0}'))
        r.run(0.6)
        states.append(json.loads(r.sent("/nav/state")[-1].data)["state"])
        if "CONFIRM" in states and states[-1] == "ORIENT":
            break                                                   # listened, and stepping again
    # stepped toward it, stopped, listened, stepped again: never a line of its own (seek.until_told)
    assert "ORIENT" in states and "CONFIRM" in states and not {"ZONE1", "REFIX", "ZONE2"} & set(states)
    r.cmd("straight"); r.run(1.0)                                   # the team: walk straight on
    state = json.loads(r.sent("/nav/state")[-1].data)
    assert state["state"] == "ZONE2" and r.sent("/nav_cmd_vel")[-1].linear.x > 0.2
    assert r.sent("/terrain/mode")[-1].data == "report" and r.armed() is False
    assert not any(e.get("dry_run") for e in r.events())
    r.cmd("end"); r.run(3.0)
    r.cmd("goto:ZONE2"); r.run(2.0)
    assert r.armed() is False                                       # nobody has signalled projectiles yet
    r.cmd("throws_on"); r.run(2.0)
    assert r.armed() is True and r.sent("/terrain/mode")[-1].data == "report"
    r.cmd("throws_off"); r.run(2.0)
    assert r.armed() is False
    r.cmd("throws_on"); r.run(2.0)
    assert r.sent("/mission/mode")[-1].data == "search"
    r.bus.publish("/keyword/detected", fake_ros.String(data='{"phrase": "YOU_FOUND_ME_PUPPER", "channel": 0}'))
    r.run(1.5)
    assert json.loads(r.sent("/nav/state")[-1].data)["state"] == "ZONE2"      # the phrase detector ends nothing now
    r.cmd("found"); r.run(1.5)
    assert json.loads(r.sent("/nav/state")[-1].data)["state"] == "RESCUE"     # the operator ends the search mid-gauntlet
    assert r.armed() is False and r.sent("/mission/mode")[-1].data == "comfort"
    r.cmd("end"); r.run(3.0)
    assert r.armed() is False and r.sent("/mission/mode")[-1].data == "idle"
    r.cmd("goto:ARRIVE"); r.run(1.0)
    r.cmd("phrase"); r.run(1.5)                                     # the old word for Found
    assert json.loads(r.sent("/nav/state")[-1].data)["state"] == "RESCUE" and r.armed() is False
    saved = [e for e in r.events() if e["event"] == "saved"]
    from nav.config import DemoConfig
    assert saved and saved[-1]["distance_m"] == round(DemoConfig().course.length)    # where goto:ARRIVE puts it


def test_estop_message_pauses_the_run(tmp_path):
    r = Rig(True, tmp_path)
    r.run(1.0)
    r.cmd("goto:ZONE2"); r.run(0.5)
    r.bus.publish("/emergency_stop", fake_ros.Empty())
    r.run(0.2)
    assert json.loads(r.sent("/nav/state")[-1].data)["state"] == "PAUSED"


def test_comfort_runs_the_configured_command_once(tmp_path, monkeypatch):
    started = []

    class FakeProc:
        pid = 4242

        def poll(self):
            return None                                             # still running

    def fake_popen(argv, **kw):
        started.append((argv, kw.get("cwd")))
        return FakeProc()

    r = Rig(True, tmp_path)
    import nav_node
    monkeypatch.setattr(nav_node.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(nav_node, "ROOT", tmp_path)
    r.node.cfg.comfort.command = "python3 play.py --level 1"
    r.node.cfg.comfort.cwd = str(tmp_path)
    r.run(1.0)
    r.cmd("goto:ZONE2"); r.run(1.0)
    assert started == []
    r.cmd("phrase"); r.run(1.0)
    assert started == [(["python3", "play.py", "--level", "1"], str(tmp_path))]
    r.cmd("resume"); r.run(1.0)                                     # "not the phrase", then the real one
    r.cmd("phrase"); r.run(1.0)
    assert len(started) == 1                                        # the game is still running: not started twice


def test_comfort_starts_the_game_from_path_navigation_and_then_leaves_the_legs_to_it(tmp_path, monkeypatch):
    from nav.config import DemoConfig
    assert DemoConfig().comfort.command == ""                       # the operator starts it (29 Nov)
    assert (Path(__file__).resolve().parent.parent / "robot" / "start_game.sh").is_file()
    started = []

    class FakeProc:
        pid = 4243

        def poll(self):
            return None

    r = Rig(True, tmp_path)
    import nav_node
    monkeypatch.setattr(nav_node.subprocess, "Popen", lambda argv, **kw: started.append((argv, kw.get("cwd"))) or FakeProc())
    monkeypatch.setattr(nav_node, "ROOT", tmp_path)                # stands in for sound-navigation/ (logs go there too)
    r.node.cfg.comfort.command = "bash robot/start_game.sh"        # the setting that starts it by itself
    r.run(1.0)
    r.cmd("goto:ZONE2"); r.run(1.0)
    assert r.sent("/nav_cmd_vel"), "navigation walks in zone 2"
    r.cmd("phrase"); r.run(1.0)                                     # the brake: half a second of zeros
    assert started == [(["bash", "robot/start_game.sh"], str(tmp_path))]
    n = len(r.sent("/nav_cmd_vel"))
    r.run(3.0)
    assert len(r.sent("/nav_cmd_vel")) == n                         # then silence: /llm_cmd_vel (the game) gets the legs


def test_a_held_up_node_reads_what_waited_before_it_decides(tmp_path):
    """1 Dec: the node held up 1.2 s (busy Pi). ROS runs the timer first, before the IMU readings that waited;
    that tick is skipped, so the run neither holds nor stops for an IMU that was publishing all along."""
    r = Rig(True, tmp_path)
    r.run(1.5)
    r.cmd("start")
    r.run(10.0)
    state = r.node.mission.state
    assert state not in ("IDLE", "HOLD")
    r.t += 1.2                                    # the process was held up: no callback ran
    r.tick()                                      # the timer comes first and is skipped
    assert r.node.stalls == 1 and r.node.mission.state == state
    r.run(1.0)                                    # the readings that waited arrive, then ticks as usual
    assert r.node.mission.state not in ("HOLD", "IDLE") and r.node.stalls == 1
    assert not [e for e in r.events() if e["event"] in ("hold", "imu_quiet")]
