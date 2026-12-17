"""robot/terrain_node.py off the robot: real node code, fake ROS, synthetic fisheye frames
sent through JPEG the way the camera node delivers them."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
cv2 = pytest.importorskip("cv2")

import fake_ros  # noqa: E402
from sim.render_fisheye import BROWN, WHITE, Cuboid, Scene, render  # noqa: E402
from terrain.camera_model import CameraPose, DoubleSphere  # noqa: E402

MODEL = DoubleSphere()
POSE = CameraPose()          # the defaults in terrain.yaml


def jpeg(scene):
    rgb = render(scene, MODEL, POSE)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


class Rig:
    def __init__(self, tmp_path):
        self.bus = fake_ros.install()
        sys.modules.pop("terrain_node", None)
        sys.path.insert(0, str(ROOT / "robot"))
        import terrain_node
        from terrain.config import TerrainConfig

        cfg_path = tmp_path / "terrain.yaml"
        cfg_path.write_text((ROOT / "config" / "terrain.yaml").read_text())     # no floor model next to it
        self.t = 50.0
        terrain_node.TerrainNode.now = lambda *_: self.t
        self.node = terrain_node.TerrainNode(TerrainConfig(cfg_path))
        self.p = self.node.perception
        self.p.running = False                     # frames are pushed through by hand, synchronously
        self.tick = self.node.timers[0][1]
        self.bus.publish("/imu_sensor_broadcaster/imu", fake_ros.Imu())

    def frame(self, data):
        self.p._scan(data, np.eye(3), self.t)

    def run(self, seconds, data=None, drive=0.3):
        """Tick at 20 Hz; a new frame every 0.1 s; the test driver commanding ``drive`` m/s."""
        n = int(round(seconds * 20))
        for k in range(n):
            self.t += 0.05
            self.bus.publish("/imu_sensor_broadcaster/imu", fake_ros.Imu())
            if drive:
                self.bus.publish("/terrain_test_cmd_vel", fake_ros.Twist(linear=fake_ros.Vector3(x=drive)))
            if data is not None and k % 2 == 0:
                self.frame(data)
            self.tick()

    def sent(self, topic):
        return self.bus.sent.get(topic, [])

    def state(self):
        return json.loads(self.sent("/terrain/state")[-1].data)["state"]


def test_silent_on_clear_floor(tmp_path):
    rig = Rig(tmp_path)
    rig.run(1.5, jpeg(Scene(seed=1)))
    assert rig.state() == "CRUISE"
    assert not rig.sent("/terrain_cmd_vel"), "must not publish while nothing is in the way (the mux would give it control)"
    assert json.loads(rig.sent("/terrain/obstacles")[-1].data) == []


def test_tall_obstacle_takes_over_and_steers(tmp_path):
    rig = Rig(tmp_path)
    rig.run(0.5, jpeg(Scene(seed=1)))                                          # learns the floor on clear ground
    rig.run(1.0, jpeg(Scene(boxes=[Cuboid(0.75, 0.0, 0.3, 0.35, 0.30, side=BROWN, top=BROWN)], seed=2)))
    assert rig.state() == "AVOID"
    cmds = rig.sent("/terrain_cmd_vel")
    assert cmds and any(abs(c.angular.z) > 0.2 for c in cmds), "it turns away from the obstacle"
    assert any("going around" in m.data for m in rig.sent("/terrain/event"))
    # the driver stops: terrain agility lets go again
    blocked = jpeg(Scene(boxes=[Cuboid(0.75, 0.0, 0.3, 0.35, 0.30, side=BROWN, top=BROWN)], seed=2))
    n = len(cmds)
    rig.run(1.2, blocked, drive=0.0)
    assert rig.state() == "CRUISE"
    assert len(rig.sent("/terrain_cmd_vel")) <= n + 22, "it lets go within about a second of the driver going quiet"
    n = len(rig.sent("/terrain_cmd_vel"))
    rig.run(1.0, blocked, drive=0.0)
    assert len(rig.sent("/terrain_cmd_vel")) == n, "and stays silent"


def test_disable_makes_it_silent(tmp_path):
    rig = Rig(tmp_path)
    rig.run(0.5, jpeg(Scene(seed=1)))
    rig.bus.publish("/terrain/enable", fake_ros.Bool(data=False))
    rig.run(1.0, jpeg(Scene(boxes=[Cuboid(0.75, 0.0, 0.3, 0.35, 0.30, side=BROWN, top=BROWN)], seed=2)))
    assert rig.state() == "DISABLED" and not rig.sent("/terrain_cmd_vel")


def test_low_bar_is_walked_around_without_stopping(tmp_path):
    """A low flat bar: walked around like anything else, never stopped at and measured."""
    rig = Rig(tmp_path)
    rig.run(0.5, jpeg(Scene(seed=1)))
    rig.run(1.0, jpeg(Scene(boxes=[Cuboid(0.70, 0.0, 0.089, 0.6, 0.019)], seed=3)))
    assert rig.state() == "AVOID"
    assert json.loads(rig.sent("/terrain/state")[-1].data).get("kind") == "go_around"
    assert any(c.linear.x > 0.0 or abs(c.angular.z) > 0.2 for c in rig.sent("/terrain_cmd_vel"))


def test_carton_is_walked_around_without_a_closer_look(tmp_path):
    """White all over and lower than the camera: walked around from a metre away, no stop."""
    rig = Rig(tmp_path)
    rig.run(0.5, jpeg(Scene(seed=1)))
    rig.run(1.0, jpeg(Scene(boxes=[Cuboid(1.0, 0.0, 0.348, 0.455, 0.13, side=WHITE, top=WHITE, side_shade=0.8)], seed=2)))
    states = {json.loads(m.data)["state"] for m in rig.sent("/terrain/state")}
    assert rig.state() == "AVOID" and states <= {"CRUISE", "AVOID"}
    assert any("going around" in m.data for m in rig.sent("/terrain/event"))

