#!/bin/bash
# Stop sound navigation on the Pupper: everything start.sh started (robot/stop_demo.sh does the work). The motors
# relax first, so Pupper settles onto the floor (no relax.sh needed before it); then everything is killed at once:
# the launch and its nodes, the sound script, Pupper's voice, the robot server, any Gemini kiosk, the game, the
# views. It prints each step and ends with a check of every process the demo can start: "all stopped" (exit 0), or
# exactly what is still running (exit 1). Expected 5-10 s (not yet timed on the robot).
#
#   bash stop.sh
HERE=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "stop.sh takes no options (only --help): nothing stopped"; exit 2 ;;
esac
# These scripts stop processes by name: on a laptop they would kill the laptop's own copies. They belong on the Pupper.
if [ "$(uname -s)" = "Darwin" ]; then echo "$(basename "$0") runs on the Pupper, not on this Mac: ssh to the Pupper first"; exit 2; fi
exec bash "$HERE/robot/stop_demo.sh"
