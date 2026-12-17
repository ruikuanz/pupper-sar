#!/bin/bash
# Pupper's legs through the controller manager itself: which walking controller holds them, load it, stand, relax.
# robot/stand_up.sh and robot/relax.sh use this when the lab's robot server (port 8000) does not answer, and
# robot/start_demo.sh uses it to make sure the walking controller is loaded and to say whether it is active.
#
#   bash robot/legs.sh status          one line: the walking controller's state (exit 0 active, 1 loaded but not
#                                      active, 2 not loaded, 3 no controller manager)
#   bash robot/legs.sh load            load and configure the walking controller (inactive) if it is not already
#   bash robot/legs.sh stand [--again] STAND UP: the walking controller on, every other leg controller off
#   bash robot/legs.sh relax           every leg controller off: Pupper settles onto the floor
#   bash robot/legs.sh wait active|relaxed SECONDS   wait until the legs are in that state (exit 0) or time runs out
#
# It does what the lab's robot server does for /walking/activate and /walking/deactivate
# (gemini_pupper/robot/robot_api.py, switch_to): one STRICT switch that activates the walking controller and
# deactivates every other active leg controller, so exactly one policy (or none) drives the legs; a controller the
# launch missed is loaded first with the same spawner and parameter file; standing up waits until the body is level
# (tilt under 20 degrees) and still (under 0.5 rad/s for 1 s), the server's after-a-fall check, here every time.
# "Leg controller" = any controller of type neural_controller/NeuralController (the course's, gemini_walk, the
# trick controllers and the subway-surfers player's sar_walk), so nothing else (the IMU, the joint states) is touched.
#
# The walking controller is gemini_walk (what the lab's server stands up in). PUPPER_WALKER=<name> picks another,
# e.g. PUPPER_WALKER=neural_controller_default when ~/gemini_pupper is not there.
HERE=$(cd "$(dirname "$0")" && pwd); export HERE
case "${1:-}" in -h|--help|help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
# shellcheck disable=SC1091
source "$HERE/env.sh" 2>/dev/null || { echo "could not load the ROS environment (robot/env.sh)"; exit 3; }
exec python3 -u - "$@" <<'PY'
import math
import os
import re
import subprocess
import sys
import time

WALKER = os.environ.get("PUPPER_WALKER", "gemini_walk")
PARAM_FILE = "/tmp/gemini-pupper/trick_controllers.yaml"   # written by gemini_pupper.launch.py's gemini_controllers()
LEG_TYPE = "neural_controller/NeuralController"
IMU_TOPIC = "/imu_sensor_broadcaster/imu"
LOADED = ("inactive", "active")
SAFE_TILT_DEG, SAFE_GYRO_RAD_S, SAFE_STILL_S, SAFE_WAIT_S = 20.0, 0.5, 1.0, 4.0   # robot_api.py's values
WALK_READY_S = 4.2          # gemini_walk eases to standing (2 s) and fades its policy in (2 s): tricks.py's value

try:
    import rclpy
    from controller_manager_msgs.srv import ListControllers, SwitchController
    from rclpy.node import Node
    from sensor_msgs.msg import Imu
except ImportError as exc:
    print("ROS is not available here (%s): run this on the Pupper" % exc)
    sys.exit(3)


class Legs(Node):
    def __init__(self):
        super().__init__("sar_legs_%d" % os.getpid())
        self.list_client = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self.switch_client = self.create_client(SwitchController, "/controller_manager/switch_controller")
        self.imu = []
        self.create_subscription(Imu, IMU_TOPIC, self._on_imu, 50)

    def _on_imu(self, msg):
        q, w = msg.orientation, msg.angular_velocity
        up = max(-1.0, min(1.0, 1.0 - 2.0 * (q.x * q.x + q.y * q.y)))   # the lab's tilt: body up vs world up
        now = time.monotonic()
        self.imu.append((now, math.degrees(math.acos(up)), math.sqrt(w.x * w.x + w.y * w.y + w.z * w.z)))
        self.imu = [s for s in self.imu if s[0] >= now - SAFE_STILL_S - 0.5]

    def call(self, client, request, timeout=10.0):
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result() if future.done() else None

    def controllers(self):
        """{name: (type, state)}, or None when there is no controller manager."""
        res = self.call(self.list_client, ListControllers.Request())
        return None if res is None else {c.name: (c.type, c.state) for c in res.controller}

    @staticmethod
    def legs_active(ctl):
        return sorted(n for n, (kind, state) in ctl.items() if state == "active" and kind == LEG_TYPE)

    def switch(self, activate, deactivate, strict=True):
        req = SwitchController.Request()
        req.activate_controllers = list(activate)
        req.deactivate_controllers = list(deactivate)
        req.strictness = SwitchController.Request.STRICT if strict else SwitchController.Request.BEST_EFFORT
        res = self.call(self.switch_client, req)
        if res is None:
            return False, "no answer from the controller manager"
        return bool(res.ok), ("ok" if res.ok else "refused by the controller manager")

    def upright(self):
        """(ok, why): level and still for SAFE_STILL_S, waiting up to SAFE_WAIT_S for it."""
        start = time.monotonic()
        why = "no IMU readings on %s" % IMU_TOPIC
        while time.monotonic() < start + SAFE_STILL_S + SAFE_WAIT_S:
            rclpy.spin_once(self, timeout_sec=0.05)
            now = time.monotonic()
            if now < start + SAFE_STILL_S:
                continue
            window = [s for s in self.imu if s[0] >= now - SAFE_STILL_S]
            if not window:
                continue
            tilt, gyro = max(s[1] for s in window), max(s[2] for s in window)
            if tilt <= SAFE_TILT_DEG and gyro <= SAFE_GYRO_RAD_S:
                return True, "level (%.0f deg) and still" % tilt
            why = ("tilted %.0f deg (more than %.0f): Pupper is on its side or on a slope" % (tilt, SAFE_TILT_DEG)
                   if tilt > SAFE_TILT_DEG else
                   "moving (%.1f rad/s): someone is holding or carrying it" % gyro)
        return False, why


def spawn(name):
    """Load and configure one controller inactive, the way gemini_pupper's spawn_controllers.py does."""
    cmd = ["ros2", "run", "controller_manager", "spawner", name, "--controller-manager", "/controller_manager",
           "--controller-manager-timeout", "60", "--service-call-timeout", "60", "--inactive"]
    try:
        with open(PARAM_FILE) as f:
            if re.search(r"^%s:" % re.escape(name), f.read(), re.M):
                cmd += ["--param-file", PARAM_FILE]
    except OSError:
        pass                      # a course controller: its parameters are already in the controller manager
    print("loading %s (spawner, inactive) ..." % name, flush=True)
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=180).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("the spawner did not run: %s" % exc, flush=True)
        return False


def describe(ctl):
    """(exit code, one line) for `status`."""
    if ctl is None:
        return 3, "walking controller: NO CONTROLLER MANAGER (is the robot stack running?)"
    kind, state = ctl.get(WALKER, ("", "not loaded"))
    others = [n for n in Legs.legs_active(ctl) if n != WALKER]
    held = ("; the legs are held by %s" % ", ".join(others)) if others else ""
    if state == "active":
        return 0, "walking controller %s: ACTIVE (Pupper is standing)%s" % (WALKER, held)
    if state == "inactive":
        return 1, ("walking controller %s: loaded and ready, NOT active (Pupper is lying down%s). "
                   "Stand up: bash %s/stand_up.sh" % (WALKER, held or ", motors relaxed", os.environ["HERE"]))
    return 2, "walking controller %s: NOT LOADED (%s)%s. Load it: bash %s/legs.sh load" % (
        WALKER, state, held, os.environ["HERE"])


def ensure_loaded(node, ctl):
    if ctl.get(WALKER, ("", ""))[1] in LOADED:
        return ctl, True
    for attempt in range(2):                                  # twice: a spawner gives up on a slow load
        if attempt:
            time.sleep(2.0)
        spawn(WALKER)
        ctl = node.controllers() or {}
        if ctl.get(WALKER, ("", ""))[1] in LOADED:
            return ctl, True
    return ctl, False


def main(argv):
    verb = argv[0] if argv else "status"
    rclpy.init()
    node = Legs()
    try:
        ctl = node.controllers()
        if verb == "status":
            code, line = describe(ctl)
            print(line)
            return code
        if ctl is None:
            print(describe(ctl)[1])
            return 3
        if verb == "wait":
            want = argv[1] if len(argv) > 1 else "active"
            deadline = time.monotonic() + float(argv[2] if len(argv) > 2 else 10)
            while True:
                ctl = node.controllers()
                if ctl is None:
                    done = False
                elif want == "active":
                    done = ctl.get(WALKER, ("", ""))[1] == "active"
                else:
                    done = not node.legs_active(ctl)
                if done or time.monotonic() > deadline:
                    return 0 if done else 1
                time.sleep(0.5)
        if verb == "load":
            ctl, ok = ensure_loaded(node, ctl)
            print(describe(ctl)[1])
            return 0 if ok else 2
        if verb == "relax":
            active = node.legs_active(ctl)
            if not active:
                print("relax: no leg controller is active: Pupper is already relaxed")
                return 0
            ok, why = node.switch([], active)
            if not ok:                                        # never leave the legs held because of strictness
                ok, why = node.switch([], active, strict=False)
            left = node.legs_active(node.controllers() or {})
            if left:
                print("relax: FAILED (%s); still active: %s" % (why, ", ".join(left)))
                return 1
            print("relax: switched off %s: Pupper is settling onto the floor" % ", ".join(active))
            return 0
        if verb == "stand":
            again = "--again" in argv[1:]
            ctl, ok = ensure_loaded(node, ctl)
            if not ok:
                print("stand: FAILED: %s could not be loaded (state: %s). See /tmp/sar-demo/robot.log; or "
                      "PUPPER_WALKER=neural_controller_default bash %s/stand_up.sh"
                      % (WALKER, ctl.get(WALKER, ("", "not loaded"))[1], os.environ["HERE"]))
                return 2
            if ctl[WALKER][1] == "active" and not again:
                print("stand: %s is already active. If Pupper is lying limp anyway (it fell and its controller "
                      "latched its e-stop), use  stand_up.sh --again" % WALKER)
                return 0
            ok, why = node.upright()
            if not ok:
                print("stand: REFUSED, Pupper is not safe to stand up: %s. Set it on its feet or belly on the floor, "
                      "let go, and try again." % why)
                return 4
            if again and ctl[WALKER][1] == "active":            # the lab's fall recovery: relax the latched one first
                node.switch([], [WALKER], strict=False)
                ctl = node.controllers() or ctl
            others = [n for n in node.legs_active(ctl) if n != WALKER]
            ok, why = node.switch([WALKER], others)
            if not ok:
                print("stand: FAILED: the switch to %s was %s" % (WALKER, why))
                return 1
            time.sleep(WALK_READY_S)
            state = (node.controllers() or {}).get(WALKER, ("", "unknown"))[1]
            if state != "active":
                print("stand: FAILED: %s is %s after the switch" % (WALKER, state))
                return 1
            print("stand: %s is active%s: Pupper is standing" % (
                WALKER, (" (switched off %s)" % ", ".join(others)) if others else ""))
            return 0
        print("unknown command %r (status, load, stand [--again], relax, wait active|relaxed SECONDS)" % verb)
        return 2
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


sys.exit(main(sys.argv[1:]))
PY
