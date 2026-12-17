"""robot/stop_demo.sh: the legs relax, then everything is killed at once. Real processes, a pretend robot.

They are started the way start_demo.sh starts the launch (in the background of a script), so they ignore SIGINT as
the real launch does: before 2 Dec the script waited 20 s for exactly that. `ps` is replaced by one that lists only
these processes, so nothing else on this machine can be touched.
"""
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROBOT = Path(__file__).resolve().parent.parent / "robot"
LAUNCH = "/usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch /home/pi/sar-pupper/sound-navigation/robot/demo.launch.py"
CONTROL = "/opt/ros/jazzy/lib/controller_manager/ros2_control_node --ros-args"
OTHERS = ["python3 -u /home/pi/sar-pupper/sound-navigation/robot/nav_node.py",
          "python3 -u localize_angle.py --device pulse",
          "python3 -u /home/pi/sar-pupper/personality/run.py server"]
BYSTANDER = "nano notes.txt"
IGNORE = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"


class Robot:
    def __init__(self, tmp):
        self.tmp, self.procs = tmp, {}
        (tmp / "robot").mkdir()
        (tmp / "bin").mkdir()
        shutil.copy(ROBOT / "stop_demo.sh", tmp / "robot" / "stop_demo.sh")
        self.script("robot/stop_game.sh", "echo the player was not running")
        self.relax(0)
        self.script("bin/uname", "echo Linux")
        self.script("bin/sudo", "exit 0")
        self.script("bin/ss", "exit 0")
        self.script("bin/curl", "printf 000; exit 7")
        self.script("bin/timeout", 'shift; exec "$@"')
        self.script("bin/ps", r'''
if [ "$1" = -o ]; then pid=$4; grep "^$pid " "%s/table"; exit 0; fi
while read -r pid args; do
  case "$(/bin/ps -o stat= -p "$pid" 2>/dev/null)" in ""|Z*) ;; *) echo "$pid $args" ;; esac
done < "%s/table"''' % (tmp, tmp))

    def script(self, name, body):
        path = self.tmp / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)

    def relax(self, code):
        # what it writes shows that the controller manager was still there when the legs were relaxed
        self.script("robot/relax.sh", 'kill -0 "$(cat %s/control)" && touch %s/relaxed_while_up; exit %d'
                    % (self.tmp, self.tmp, code))

    def start(self, args, code=IGNORE):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                             preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
        p.stdout.readline()
        self.procs[args] = p
        with open(self.tmp / "table", "a") as f:
            f.write("%d %s\n" % (p.pid, args))
        if args == CONTROL:
            (self.tmp / "control").write_text(str(p.pid))
        return p

    def stop(self):
        env = dict(os.environ, PATH="%s:%s" % (self.tmp / "bin", os.environ["PATH"]))
        began = time.monotonic()
        r = subprocess.run(["bash", str(self.tmp / "robot" / "stop_demo.sh")], env=env, capture_output=True, text=True,
                           timeout=60)
        return r, time.monotonic() - began


@pytest.fixture
def robot(tmp_path):
    r = Robot(tmp_path)
    (tmp_path / "table").write_text("")
    yield r
    for p in r.procs.values():
        p.kill()
        p.wait()


def test_programs_that_ignore_the_quit_signals_are_killed_at_once(robot):
    for args in [LAUNCH, CONTROL, *OTHERS, BYSTANDER]:
        robot.start(args)
    r, took = robot.stop()
    assert r.returncode == 0 and "4/4 all stopped" in r.stdout, r.stdout + r.stderr
    assert took < 5.0, took                            # it was 20 s and more
    assert (robot.tmp / "relaxed_while_up").exists()   # the legs first
    for args, p in robot.procs.items():
        if args == BYSTANDER:
            assert p.poll() is None
        else:
            assert p.wait(2) == -signal.SIGKILL, args


def test_legs_that_do_not_relax_are_said_and_the_controller_manager_may_switch_off_itself(robot):
    robot.relax(1)
    for args in [LAUNCH, *OTHERS]:
        robot.start(args)
    control = robot.start(CONTROL, "import time; print('up', flush=True); time.sleep(60)")    # SIGTERM ends it
    r, took = robot.stop()
    assert r.returncode == 0 and "DID NOT RELAX: hold Pupper" in r.stdout and took < 8.0
    assert control.wait(2) == -signal.SIGTERM          # its own exit, not kill -9
    assert all(p.wait(2) == -signal.SIGKILL for args, p in robot.procs.items() if args != CONTROL)


def test_nothing_running_is_quick_and_fine(robot):
    r, took = robot.stop()
    assert r.returncode == 0 and "nothing to kill" in r.stdout and "4/4 all stopped" in r.stdout and took < 5.0


def test_something_that_cannot_be_killed_is_listed(robot):
    robot.start(LAUNCH)
    robot.script("bin/ps", 'if [ "$1" = -o ]; then echo "99999999 %s"; exit 0; fi; echo "99999999 %s"' % (LAUNCH, LAUNCH))
    r, took = robot.stop()
    assert r.returncode == 1 and "4/4 NOT everything stopped" in r.stdout and "99999999" in r.stdout and took < 10.0
