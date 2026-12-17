"""tools/pupper, the terminal tool, against the real robot/nav_node.py on the fake ROS (tests/fake_ros.py).

It reads /nav/telemetry and sends
/nav/command. Here every spin of its node also ticks the navigation node, as the robot's executor would."""
import importlib.machinery
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "robot"))
sys.path.insert(0, str(ROOT / "tests"))

import fake_ros  # noqa: E402


def load_cli():
    loader = importlib.machinery.SourceFileLoader("pupper_cli", str(ROOT / "tools" / "pupper"))
    spec = importlib.util.spec_from_loader("pupper_cli", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class Rig:
    """The navigation node (dry run unless motion) with a dodge node, terrain and an IMU that report."""

    def __init__(self, navigation=True):
        self.bus = fake_ros.install({"motion": False, "log": False})
        self.t = 500.0
        self.node = None
        if navigation:
            sys.modules.pop("nav_node", None)
            import nav_node
            nav_node.NavNode.now = lambda *_: self.t
            nav_node.NavNode._voice_watch = lambda self_: None
            self.node = nav_node.NavNode()
            self.node.cfg.comfort.command = ""
            self.tick = self.node.timers[0][1]
            self.bus.publishers.add("/sound/bearing")
        rclpy = sys.modules["rclpy"]
        rclpy.spin_once = lambda node, timeout_sec=None: self.step(timeout_sec)
        self.cli = load_cli()

    def armed(self):
        calls = [r.data for name, r in self.bus.calls if name == "/dodge/arm"]
        return calls[-1] if calls else False

    def step(self, timeout_sec=None):
        time.sleep(min(timeout_sec or 0.01, 0.01))
        if self.node is None:
            return
        self.t += 0.05
        self.bus.publish("/imu_sensor_broadcaster/imu", fake_ros.Imu())
        self.bus.publish("/terrain/state", fake_ros.String(data='{"state": "CRUISE", "mode": "off"}'))
        self.bus.publish("/terrain/obstacles", fake_ros.String(data="[]"))   # every scan, as terrain_node.py does
        self.bus.publish("/dodge/state", fake_ros.String(data=json.dumps({"state": "SEARCH", "armed": self.armed()})))
        self.tick()

    def run(self, *words):
        return self.cli.main(list(words), link=self.cli.Link())

    def sent(self):
        return [m.data for m in self.bus.sent.get("/nav/command", [])]


def test_status_shows_the_snapshot(capsys):
    r = Rig()
    assert r.run("status") == 0
    out = capsys.readouterr().out
    assert "Pupper" in out and "IDLE" in out and "sound" in out and "terrain" in out and "dodge" in out


def test_commands_reach_navigation_and_it_answers(capsys):
    r = Rig()
    assert r.run("start") == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "sent. Pupper:" in out
    assert r.sent() == ["start"] and r.node.mission.state != "IDLE"
    assert r.run("pause") == 0 and r.node.mission.state == "PAUSED"
    assert r.run("found") == 0
    assert r.node.mission.state == "RESCUE"
    assert r.run("end") == 0 and r.sent()[-1] == "end"


def test_motion_on_asks_first_and_yes_skips_the_question(capsys):
    r = Rig()
    assert r.run("motion", "on") == 1                       # pytest's stdin is no terminal: not asked, not sent
    assert "add --yes" in capsys.readouterr().out and r.sent() == [] and not r.node.mission.motion
    assert r.run("--yes", "motion", "on") == 0 and r.node.mission.motion
    assert r.run("motion", "off") == 0 and not r.node.mission.motion


def test_bad_words_send_nothing(capsys):
    r = Rig()
    for words in (["goto", "nowhere"], ["bearing", "400"], ["bearing", "left"], ["nudge"], ["dance"], ["stand", "now"]):
        assert r.run(*words) == 1, words
    assert r.sent() == []


def test_goto_and_bearing_are_sent_in_the_nodes_form(capsys):
    r = Rig()
    assert r.run("bearing", "30") == 1 and r.sent() == []              # idle: Pupper is not listening for one
    assert "not looking for a direction" in capsys.readouterr().out
    assert r.run("goto", "gauntlet") == 0 and r.sent()[-1] == "goto:ZONE2"
    assert r.run("bearing", "-30") == 0 and r.sent()[-1] == "bearing:-30"
    assert r.run("start", "--anyway") == 0 and r.sent()[-1] == "start!"


def test_without_navigation_it_says_so(capsys):
    r = Rig(navigation=False)
    assert r.run("status") == 1
    assert "No word from navigation" in capsys.readouterr().out
    t0 = time.monotonic()
    assert r.run("pause") == 1
    assert "NOT SENT" in capsys.readouterr().out and time.monotonic() - t0 < 6


def test_dodge_arm_does_every_step(monkeypatch, capsys):
    r = Rig()
    stood = []
    monkeypatch.setattr(r.cli, "run_script", lambda name, *a: stood.append(name) or 0)
    assert r.run("dodge", "arm") == 1                       # asks first: no terminal here, so nothing changes
    assert r.sent() == [] and stood == []
    rc = r.run("--yes", "dodge", "arm")
    out = capsys.readouterr().out
    assert r.node.mission.motion and "throws_on" in r.sent()
    assert r.sent().index("motion_on") < r.sent().index("throws_on")
    assert rc == 0 and ("ARMED" in out or "REQUESTED" in out), out
    assert r.run("dodge", "disarm") == 0 and r.sent()[-1] == "throws_off"


def test_dodge_arm_refuses_without_the_dodge_node(monkeypatch, capsys):
    r = Rig()
    r.step = lambda timeout_sec=None: (time.sleep(0.01), setattr(r, "t", r.t + 0.05), r.tick())   # no /dodge/state
    sys.modules["rclpy"].spin_once = lambda node, timeout_sec=None: r.step(timeout_sec)
    monkeypatch.setattr(r.cli, "run_script", lambda name, *a: pytest.fail("must not stand up"))
    assert r.run("--yes", "dodge", "arm") == 1
    assert "dodge node is not running" in capsys.readouterr().out and r.sent() == []


def test_stand_relax_and_game_run_the_robot_scripts(monkeypatch, capsys):
    r = Rig()
    ran = []
    monkeypatch.setattr(r.cli, "run_script", lambda name, *a: ran.append(name) or 0)
    assert r.run("relax") == 0 and ran == ["relax.sh"]
    assert r.run("stand") == 1 and ran == ["relax.sh"]                 # asks first
    assert r.run("--yes", "stand") == 0 and ran[-1] == "stand_up.sh"
    assert r.run("game", "start") == 1 and "only in comfort" in capsys.readouterr().out
    assert ran[-1] == "stand_up.sh"
    assert r.run("game", "stop") == 0 and ran[-1] == "stop_game.sh"


def test_log_shows_commands_from_other_terminals_and_the_missions_events(capsys):
    r = Rig()
    link = r.cli.Link(hear_commands=True)
    log = r.cli.Log()
    log.update(link.state(), link.heard)                                 # IDLE: the backlog only
    r.bus.publish("/nav/command", fake_ros.String(data="start"))          # another terminal
    link.spin(0.3)
    log.update(link.state(newer_than=time.monotonic()), link.heard)
    texts = [(x["src"], x["kind"], x["text"]) for x in log.lines]
    assert ("command", "cmd", "pupper start") in texts
    assert any(k == "state" and t.startswith("IDLE -> ") for _s, k, t in texts), texts
    r.bus.publish("/nav/command", fake_ros.String(data="pause"))
    assert r.cli.follow(link, live=False, rounds=3) == 0
    out = capsys.readouterr().out
    assert "pupper pause" in out and "earlier" in out                    # a fresh log starts with what came before


def test_the_scripts_it_runs_exist():
    for name in ("stand_up.sh", "relax.sh", "start_game.sh", "stop_game.sh", "env.sh"):
        assert (ROOT / "robot" / name).is_file(), name


def test_on_a_mac_it_says_where_to_run_and_runs_nothing(monkeypatch, capsys):
    cli = load_cli()
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli, "run_script", lambda name, *a: pytest.fail("ran robot/%s on a Mac" % name))
    for words in (["watch"], ["relax"], ["game", "stop"], ["--yes", "stand"]):
        with pytest.raises(SystemExit) as e:
            cli.main(words)
        assert e.value.code == 2 and "ON THE PUPPER" in capsys.readouterr().out


def test_a_watch_listening_is_not_navigation(capsys):
    """29 Nov lesson in a new form: T4's watch also subscribes to /nav/command; it must not pass for navigation."""
    r = Rig(navigation=False)
    watch = r.cli.Link(hear_commands=True)                              # T4, open the whole take
    assert r.run("pause") == 1
    assert "NOT SENT" in capsys.readouterr().out and r.sent() == []
    watch.close()


def test_no_answer_after_a_send_is_a_failure(capsys):
    r = Rig()
    r.node.board.snapshot = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("telemetry broken"))
    rig_tick = r.tick

    def tick():
        try:
            rig_tick()
        except RuntimeError:
            pass
    r.tick = tick
    assert r.run("pause") == 1
    assert "SENT, BUT NO ANSWER" in capsys.readouterr().out


def test_straight_is_a_command():
    cli = load_cli()
    assert cli.to_command(["straight"]) == "straight" and cli.valid_command("straight")
    assert cli.cli_form("straight") == "pupper straight"
