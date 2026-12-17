"""The sound localisation (sound-localization/) as navigation uses it.

The script runs unchanged, as a child process, on synthetic four-channel calls from known
directions (tests/dji_synth.py), through a stand-in for the sounddevice package
(tests/fake_sounddevice/). These tests check the joins: its sign convention, the bridge's
parsing and checks, and the node.
They say nothing about real microphones, a real room or the DJI radio link.
"""
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "robot"))
sys.path.insert(0, str(ROOT / "tests"))

import dji_bearing  # noqa: E402
import fake_ros  # noqa: E402
from dji_bearing import Localizer, expected_delays, parse_line  # noqa: E402
from dji_synth import recording  # noqa: E402
from nav.board import Board  # noqa: E402
from nav.config import DemoConfig, Dji, Topics  # noqa: E402
from sound_adapter import SoundAdapter  # noqa: E402

SOUND = ROOT / "sound-localization"
FAKE_SD = ROOT / "tests" / "fake_sounddevice"


def err(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def run_script(tmp_path, audio, dji=None, timeout=60):
    """localize_angle.py on `audio` via the bridge; the readings it produced, and the Localizer."""
    path = tmp_path / "calls.npy"
    np.save(path, audio)
    # named like the PipeWire device demo.yaml opens (dji.device "pulse"), which reports far more than four channels
    env = dict(os.environ, PYTHONPATH=str(FAKE_SD), FAKE_SD_AUDIO=str(path), FAKE_SD_SPEED="60", FAKE_SD_NAME="pulse")
    got = []
    loc = Localizer(dji or Dji(), on_reading=lambda r, t: got.append(r), python=sys.executable, env=env)
    loc.start()
    loc.proc.wait(timeout)
    loc.reader.join(5)
    return got, loc


# ------------------------------------------------------------------ parsing its output
LINE = ("RMS=0.0312 | delays vs CH1: CH2=  -3.21, CH3= +31.90, CH4= +28.70 samples | bearing=+11.2° | "
        "fit magnitude=0.98")


def test_parse_his_estimate_line():
    r = parse_line(LINE)
    assert r["bearing"] == pytest.approx(11.2) and r["rms"] == pytest.approx(0.0312)
    assert r["delays"] == pytest.approx([-3.21, 31.90, 28.70]) and r["fit"] == pytest.approx(0.98)
    assert r["residual"] == pytest.approx(0.01, abs=1e-6) and r["check"] == "ok" and r["confidence"] == 1.0


def test_uncertain_lines_give_no_bearing_and_other_lines_are_not_estimates():
    near = LINE.replace("bearing=+11.2°", "bearing=uncertain near 0° (angle would be +3.4°)")
    zero = LINE.replace("bearing=+11.2°", "bearing=uncertain (near-zero delays)")
    for line in (near, zero):
        r = parse_line(line)
        assert r["bearing"] is None and r["uncertain"] and r["confidence"] == 0.0
    for line in ("  Delay pattern exceeds the ideal planar-wave geometry; treat bearing cautiously.",
                 "Selected [3] Wireless Mic Rx with 4 input channel(s).", "", "Stopped angle localization."):
        assert parse_line(line) is None
    assert dji_bearing.parse_selected("Selected [3] Wireless Mic Rx: USB Audio (hw:3,0) with 4 input channel(s).") \
        == (3, "Wireless Mic Rx: USB Audio (hw:3,0)", 4)


def test_checks_on_his_numbers():
    inconsistent = LINE.replace("CH4= +28.70", "CH4=  +0.19")                # one pair locked onto a wrong peak
    assert parse_line(inconsistent)["check"] == "inconsistent" and parse_line(inconsistent)["confidence"] == 0.0
    low_fit = LINE.replace("fit magnitude=0.98", "fit magnitude=0.22")
    high_fit = LINE.replace("fit magnitude=0.98", "fit magnitude=1.40")
    for line in (low_fit, high_fit):
        assert parse_line(line)["check"] == "fit" and parse_line(line)["confidence"] == pytest.approx(0.3)
    assert parse_line(LINE, Dji(max_residual_samples=0.001))["check"] == "inconsistent"


def test_expected_delays_are_his_geometry():
    assert expected_delays(0) == pytest.approx([0.0, 32.75, 32.75], abs=0.01)       # back mics hear later
    assert expected_delays(90) == pytest.approx([-16.79, 0.0, -16.79], abs=0.01)    # right mics hear first
    for b in (-150, -40, 0, 25, 90):                                                # a rectangle: CH4 = CH2 + CH3
        d2, d3, d4 = expected_delays(b)
        assert d4 == pytest.approx(d2 + d3, abs=1e-9)


def test_command_line_passes_every_setting():
    cmd = dji_bearing.command(Dji(device="Wireless Mic Rx", threshold=0.02), python="python3")
    assert cmd[:3] == ["python3", "-u", str(SOUND / "localize_angle.py")]
    assert cmd[cmd.index("--threshold") + 1] == "0.02" and cmd[cmd.index("--device") + 1] == "Wireless Mic Rx"
    assert "--device" not in dji_bearing.command(Dji(device=""))                    # "" leaves its auto-select
    assert dji_bearing.command(Dji())[dji_bearing.command(Dji()).index("--device") + 1] == "pulse"  # the demo: shared via PipeWire


# ------------------------------------------------------------------ the script, end to end
def test_his_script_end_to_end_sign_convention_and_accuracy(tmp_path):
    """Calls from known directions through the script, the bridge and the adapter."""
    truth = [-90.0, -30.0, -8.0, 0.0, 12.0, 40.0, 135.0, 180.0]
    audio = np.concatenate([recording(b, range_m=6.0, calls=1, seed=i, noise=0.002) for i, b in enumerate(truth)])
    got, loc = run_script(tmp_path, audio)
    assert len(got) == len(truth), [r["text"] for r in got]
    assert loc.device is not None and loc.device[2] == 4
    adapter = SoundAdapter(Topics())                                   # demo.yaml: deg, positive right
    for b, r in zip(truth, got):
        assert r["check"] == "ok", r
        assert abs(err(r["bearing"], b)) < 6.0, (b, r["text"])
        nav_left_rad = adapter.from_text(json.dumps({"bearing": r["bearing"]}))[0]
        assert abs(err(math.degrees(nav_left_rad), -b)) < 6.0         # navigation: positive LEFT


def test_near_field_and_a_survivor_standing_at_two_metres(tmp_path):
    """The second call comes from about 2 m, a mouth about 1.35 m above the microphones (elevation 34 deg)."""
    truth = [-20.0, 0.0, 15.0]
    audio = np.concatenate([recording(b, range_m=2.0, elevation_deg=34.0, calls=1, seed=10 + i, noise=0.002)
                            for i, b in enumerate(truth)])
    got, _ = run_script(tmp_path, audio)
    assert len(got) == len(truth)
    for b, r in zip(truth, got):
        assert abs(err(r["bearing"], b)) < 6.0 and 0.75 < r["fit"] < 0.9 and r["check"] == "ok", (b, r)


def test_one_bearing_per_call(tmp_path):
    """The script locates a sound once, then waits for quiet: the survivor must pause between calls."""
    got, _ = run_script(tmp_path, recording(10.0, range_m=6.0, calls=3, gap_s=1.2, seed=3, noise=0.002))
    assert len(got) == 3


def test_quiet_room_calls_are_located(tmp_path):
    """Low background noise: without the voice-band limit, GCC-PHAT locked one pair onto a
    zero-lag peak in these recordings and the bridge's checks threw those bearings away.
    With it, every call passes the checks and is within 6 deg."""
    audio = np.concatenate([recording(25.0, range_m=6.0, calls=3, seed=s, noise=0.0005) for s in (100, 101, 102)])
    got, _ = run_script(tmp_path, audio)
    assert len(got) == 9
    for r in got:
        assert r["check"] == "ok" and abs(err(r["bearing"], 25.0)) < 6.0, r


def test_script_that_cannot_open_four_channels_is_not_alive_and_is_restarted(tmp_path):
    stereo = recording(0.0, calls=1)[:, :2]
    clock = [0.0]
    path = tmp_path / "stereo.npy"
    np.save(path, stereo)
    env = dict(os.environ, PYTHONPATH=str(FAKE_SD), FAKE_SD_AUDIO=str(path), FAKE_SD_NAME="pulse")
    loc = Localizer(Dji(restart_s=3.0), python=sys.executable, env=env, clock=lambda: clock[0])
    loc.start()
    loc.proc.wait(30)
    loc.reader.join(5)
    status = loc.status()
    assert status["alive"] is False and status["exit_code"] == 1
    assert "Four-channel localization needs four USB capture channels" in status["last_message"] or \
        any("Four-channel" in line for line in loc.log)
    assert loc.poll() is False                     # not before restart_s
    clock[0] = 3.5
    assert loc.poll() is True and loc.restarts == 1
    loc.proc.wait(30)
    loc.stop()



def test_a_stream_that_never_started_is_not_alive_and_is_restarted(tmp_path):
    """29 Nov on the Pupper, through "pulse": PortAudio could not start the stream, and the script
    then waited for audio for ever, ignoring Ctrl+C. Not listening; ended and started again."""
    hang = tmp_path / "hang.py"
    hang.write_text(
        "import signal, sys, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "print('Selected [6] pulse with 32 input channel(s).', flush=True)\n"
        "print(\"Expression 'AlsaStart( stream, 0 )' failed in 'src/hostapi/alsa/pa_linux_alsa.c', line: 4244\", flush=True)\n"
        "time.sleep(600)\n")
    clock = [0.0]
    loc = Localizer(Dji(script=str(hang), restart_s=3.0), python=sys.executable, clock=lambda: clock[0])
    loc.start()
    for _ in range(100):
        if loc.stream_failed:
            break
        time.sleep(0.05)
    status = loc.status()
    assert status["running"] and not status["alive"] and "AlsaStart" in status["stream_failed"]
    assert not loc.listening()
    first = loc.proc
    clock[0] = 3.5
    restarted = loc.poll() or (loc.reader.join(5) or loc.poll())
    assert restarted and first.poll() is not None and loc.restarts == 1
    assert loc.proc is not first
    loc.proc.kill(); loc.proc.wait(5)


def test_a_stream_that_started_is_left_alone():
    loc = Localizer(Dji(), python=sys.executable)
    loc.feed("Selected [6] pulse with 32 input channel(s).")
    assert loc.stream_failed is None and loc.status()["stream_failed"] is None

# ------------------------------------------------------------------ liveness and the node
def test_a_heartbeat_saying_not_alive_does_not_count():
    board = Board(DemoConfig())
    board.sound_alive(10.0, {"alive": False, "last_message": "Four-channel localization needs ..."})
    assert board.alive(10.5)["sound"] is False and board.sound_status["last_message"].startswith("Four")
    board.sound_alive(11.0, {"alive": True})
    assert board.alive(11.5)["sound"] is True


def test_sound_node_publishes_bearings_and_status(monkeypatch):
    bus = fake_ros.install()
    monkeypatch.setattr(dji_bearing.Localizer, "start", lambda self: None)
    sys.modules.pop("sound_node", None)
    sound_node = importlib.import_module("sound_node")
    node = sound_node.SoundNode()
    node.localizer.feed("Selected [3] Wireless Mic Rx with 4 input channel(s).")
    node.localizer.feed(LINE)
    node.localizer.feed(LINE.replace("bearing=+11.2°", "bearing=uncertain (near-zero delays)"))
    sent = [json.loads(m.data) for m in bus.sent.get("/sound/bearing", [])]
    assert len(sent) == 1 and sent[0]["bearing"] == pytest.approx(11.2) and sent[0]["check"] == "ok"
    node.timers[0][1]()
    assert any("listening on Wireless Mic Rx with 4 input channel(s)" in m for m in bus.logged("info")), bus.logged()
    status = json.loads(bus.sent["/sound/status"][-1].data)
    assert status["bearings"] == 1 and status["uncertain"] == 1 and status["device"] == "Wireless Mic Rx"
    assert status["alive"] is False                 # no process is running in this test
    assert SoundAdapter(Topics()).from_text(bus.sent["/sound/bearing"][0].data)[0] == pytest.approx(math.radians(-11.2))


def test_an_inconsistent_bearing_reaches_navigation_and_is_used(monkeypatch):
    """30 Nov evening: sound.min_confidence 0. A call above the threshold whose delays do not add up (check
    "inconsistent", confidence 0) is published by the sound node with its check, and navigation acts on it."""
    from nav import mission as M
    bus = fake_ros.install()
    monkeypatch.setattr(dji_bearing.Localizer, "start", lambda self: None)
    sys.modules.pop("sound_node", None)
    sound_node = importlib.import_module("sound_node")
    node = sound_node.SoundNode()
    node.localizer.feed(LINE.replace("CH4= +28.70", "CH4=  +0.19"))
    sent = [json.loads(m.data) for m in bus.sent.get("/sound/bearing", [])]
    assert len(sent) == 1 and sent[0]["check"] == "inconsistent" and sent[0]["confidence"] == 0.0
    rad, conf = SoundAdapter(Topics()).from_text(bus.sent["/sound/bearing"][0].data)
    m = M.Mission(DemoConfig())
    inp = dict(yaw=0.0, cmd_vel=(0.0, 0.0, 0.0), mux_source="/nav_cmd_vel", terrain={"alive": True},
               obstacles=[], dodge={}, alive={"imu": True, "walking": True, "sound": True, "terrain": True},
               walking=True)
    m.motion = True
    m.state, m.still_since, m.quiet_until = M.SEEK, 0.0, -1e9
    m.t_state = 0.0
    m._listen(M.Inputs(t=5.0, bearings=[(rad, conf)], **inp))
    assert m.heard[-1][2] is True and m.new_used                   # used, not only logged
