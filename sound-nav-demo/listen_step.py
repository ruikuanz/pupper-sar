#!/usr/bin/env python3
"""Sound-navigation side demo on the Pupper: listen, turn to the sound, walk a step, stop, listen again,
until stopped. NOT PART OF THE SEARCH-AND-RESCUE DEMO (README.md).

    bash ~/sar-pupper/sound-nav-demo/run.sh            dry run: prints what it hears and would do, moves nothing
    bash ~/sar-pupper/sound-nav-demo/run.sh --move     Pupper moves (someone beside it, the stop ready)
    Ctrl+C, or bash ~/sar-pupper/sound-nav-demo/stop.sh: zeros for half a second, then it exits

Needs the sound-navigation stack running (bash start.sh --no-game in ~/sar-pupper/sound-navigation: robot stack,
the sound module, navigation left idle) and Pupper standing (robot/stand_up.sh). It reads:
    /sound/bearing                  the sound module (JSON: bearing deg, 0 = nose, positive right; confidence)
    /imu_sensor_broadcaster/imu     yaw, to turn by the right amount
    /nav/state                      navigation's state: while a navigation run is on, this moves nothing
and publishes geometry_msgs/Twist on /nav_cmd_vel (navigation's input to the velocity mux, which navigation
leaves silent while it is idle). The joystick and the dodge node still rank above it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stepper import ZERO, Settings, Stepper  # noqa: E402

PIDFILE = "/tmp/sound-nav-demo.pid"
NAV_IDLE = ("IDLE", "DONE", "")


def parse(argv=None):
    s = Settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", action="store_true", help="really move Pupper (default: dry run, nothing published)")
    ap.add_argument("--speed", type=float, default=s.speed, help="m/s commanded while walking (%(default)s)")
    ap.add_argument("--walk-s", type=float, default=s.walk_s, help="s of walking per step (%(default)s)")
    ap.add_argument("--agree", type=int, default=s.agree, help="bearings that must agree before it goes (%(default)s)")
    ap.add_argument("--settle-s", type=float, default=s.settle_s, help="s standing before bearings count (%(default)s)")
    ap.add_argument("--min-confidence", type=float, default=s.min_confidence, help="(%(default)s)")
    ap.add_argument("--topic", default="/nav_cmd_vel", help="velocity topic (%(default)s)")
    a = ap.parse_args(argv)
    if not 0.0 < a.speed <= 0.3:
        ap.error("--speed must be above 0 and at most 0.3 m/s (the demo's own walking speed)")
    if not 0.5 <= a.walk_s <= 8.0:
        ap.error("--walk-s must be 0.5 to 8 s")
    s.speed, s.walk_s, s.agree, s.settle_s, s.min_confidence = a.speed, a.walk_s, max(1, a.agree), a.settle_s, \
        a.min_confidence
    return a, s


def yaw_of(o) -> float | None:
    if o.w == 0.0 and o.x == 0.0 and o.y == 0.0 and o.z == 0.0:
        return None
    return math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


def main(argv=None) -> int:
    args, settings = parse(argv)
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from sensor_msgs.msg import Imu
    from std_msgs.msg import String

    class ListenStep(Node):
        def __init__(self):
            super().__init__("sound_nav_demo")
            self.stepper = Stepper(settings)
            self.pub = self.create_publisher(Twist, args.topic, 10)
            self.yaw, self.imu_t = None, -1e9
            self.nav_state, self.nav_noted = "", False
            self.last_bearing_t = None
            self.create_subscription(String, "/sound/bearing", self.on_bearing, 20)
            self.create_subscription(Imu, "/imu_sensor_broadcaster/imu", self.on_imu, 20)
            self.create_subscription(String, "/nav/state", self.on_nav, 5)
            self.create_timer(0.05, self.tick)
            self.t0 = time.monotonic()
            self.imu_warned = 0.0
            say("%s. Velocity on %s. Ctrl+C (or stop.sh) stops it." % (
                "MOVING: Pupper walks toward the sound" if args.move else "DRY RUN: nothing is published, Pupper does not move",
                args.topic))

        def now(self) -> float:
            return time.monotonic() - self.t0

        def on_bearing(self, msg):
            try:
                d = json.loads(msg.data)
                deg, conf = float(d["bearing"]), float(d.get("confidence", 1.0))
            except (ValueError, KeyError, TypeError):
                return
            self.last_bearing_t = self.now()
            took = self.stepper.bearing(self.now(), deg, conf)
            say("  heard %+6.1f deg (confidence %.2f)%s" % (deg, conf, "" if took else
                "  ignored: " + ("moving" if self.stepper.state != "LISTEN" else
                                 "low confidence" if conf < settings.min_confidence else "settling")))

        def on_imu(self, msg):
            y = yaw_of(msg.orientation)
            if y is not None:
                self.yaw, self.imu_t = y, self.now()

        def on_nav(self, msg):
            try:
                self.nav_state = str(json.loads(msg.data).get("state", ""))
            except (ValueError, AttributeError):
                self.nav_state = ""

        def send(self, cmd):
            if not args.move:
                return
            m = Twist()
            m.linear.x, m.linear.y, m.angular.z = float(cmd[0]), float(cmd[1]), float(cmd[2])
            self.pub.publish(m)

        def tick(self):
            t = self.now()
            if self.nav_state not in NAV_IDLE:
                if not self.nav_noted:
                    self.nav_noted = True
                    say("a navigation run is on (%s): this sends nothing until it ends" % self.nav_state)
                return
            if self.nav_noted:
                self.nav_noted = False
                say("navigation is idle again: carrying on")
            if self.yaw is None or t - self.imu_t > 1.0:
                if t - self.imu_warned > 5.0:
                    self.imu_warned = t
                    say("no IMU yaw (/imu_sensor_broadcaster/imu): standing still. Is the robot stack running?")
                self.send(ZERO)
                return
            cmd, events = self.stepper.tick(t, self.yaw)
            for name, det in events:
                if name == "still_listening" and (self.last_bearing_t is None or t - self.last_bearing_t > 10):
                    det = dict(det, hint="no bearings from /sound/bearing: is the sound module running?")
                say("%-15s %s" % (name.upper(), " ".join("%s=%s" % kv for kv in det.items())))
            self.send(cmd)

    def say(text: str) -> None:
        print(time.strftime("%H:%M:%S"), text, flush=True)

    rclpy.init()
    node = ListenStep()
    stop = {"now": False}

    def on_signal(_sig, _frame):
        stop["now"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    Path(PIDFILE).write_text(str(os.getpid()))
    try:
        while rclpy.ok() and not stop["now"]:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        for _ in range(10):                         # half a second of zeros, so the mux hands the legs on standing still
            node.send(ZERO)
            time.sleep(0.05)
        say("stopped after %d steps" % node.stepper.steps)
        try:
            if Path(PIDFILE).read_text().strip() == str(os.getpid()):
                Path(PIDFILE).unlink()
        except OSError:
            pass
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
