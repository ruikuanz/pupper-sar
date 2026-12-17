#!/bin/bash
# Stop everything robot/start_demo.sh (and start.sh) started. The motors relax first: Pupper settles onto the floor.
# Prints each step as it goes, then a final check of every process the demo can start: exit 0 only when none is left.
#
#   bash robot/stop_demo.sh            (bash stop.sh runs this)
#
# The steps (2 Dec: nothing is asked to quit and waited for any more; before, step 3 waited 20 s for the launch and
# then killed it anyway. The launch cannot hear SIGINT: start_demo.sh starts it in the background of a script, where
# SIGINT is ignored, and ros2 launch never turns it back on):
#   1. the subway-surfers player lets go of the legs;
#   2. the legs relax (robot/relax.sh --now, at most 25 s), while the controller manager is still there to ask. This
#      is the one thing waited for: a killed controller manager may leave the motors on their last command, and
#      after this step that command is "relaxed". If it fails, hold Pupper: the controller manager gets 2 s to
#      switch the motors off itself;
#   3. kill -9, at once: the launches first (or they would start navigation and the sound node again), then every
#      process the demo can start, inside the launch or outside it;
#   4. the final check; then the robot's own screen app (pupper-gui) back on, as the lab's stop does.
HERE=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "stop_demo.sh takes no options: nothing stopped"; exit 2 ;;
esac
# These scripts stop processes by name: on a laptop they would kill the laptop's own copies. They belong on the Pupper.
if [ "$(uname -s)" = "Darwin" ]; then echo "$(basename "$0") runs on the Pupper, not on this Mac: ssh to the Pupper first"; exit 2; fi

# Everything the demo can leave running, as extended regular expressions over the command line.
LAUNCHES='demo\.launch\.py|sar_dodge\.launch\.py|gemini_pupper\.launch\.py'
OUTSIDE='localize_angle\.py|personality/(run|event_bridge|mission_feed)\.py|robot/(server|kiosk)\.py|gemini-pupper-kiosk|surfer/server\.py|tools/dodging_view\.py|sound-nav-demo/listen_step\.py|follow_service\.py'
NODES='robot/(nav_node|sound_node|keyword_node|terrain_node|dodge_node|fast_mux|estop_guard|spawn_controllers)\.py'
STACK='/opt/ros/jazzy/lib/|/home/pi/pupperv3-monorepo/ros2_ws/install/|multiprocessing\.(spawn|resource_tracker) import|ros2 param set /camera'
EVERYTHING="$LAUNCHES|$OUTSIDE|$NODES|$STACK"

say() { echo "[stop] $*"; }
# The pids whose command line matches $1. Never this script or its parent (the ssh session or terminal that ran
# it). The pattern goes to awk through the environment, so no command line ever contains it (awk's own included).
pids_of() {
  ps -eo pid=,args= | SAR_RE="$1" SAR_ME="$$" SAR_PARENT="$PPID" awk '
    { pid = $1; line = $0; sub(/^ *[0-9]+ +/, "", line) }
    pid == ENVIRON["SAR_ME"] || pid == ENVIRON["SAR_PARENT"] { next }
    line ~ ENVIRON["SAR_RE"] { print pid }'
}
list_of() {
  local p; for p in $(pids_of "$1"); do ps -o pid=,args= -p "$p" 2>/dev/null | cut -c1-110; done
}
signal_all() {  # signal_all SIGNAL REGEX
  local pids; pids=$(pids_of "$2"); [ -n "$pids" ] && kill -s "$1" $pids 2>/dev/null; return 0
}
wait_gone() {  # wait_gone REGEX TENTHS: 0 as soon as nothing matches
  local i
  for i in $(seq 1 "$2"); do
    [ -z "$(pids_of "$1")" ] && return 0
    sleep 0.1
  done
  [ -z "$(pids_of "$1")" ]
}
START=$SECONDS

# 1. The subway-surfers player: it lets go of the legs if its controller holds them.
say "1/4 the subway-surfers player"
bash "$HERE/stop_game.sh" 2>&1 | sed 's/^/       /'

# 2. The legs relax while the controller manager can still be asked.
RELAXED=true
if [ -n "$(pids_of 'ros2_control_node')" ]; then
  say "2/4 relaxing the legs (robot/relax.sh --now)"
  timeout 25 bash "$HERE/relax.sh" --now 2>&1 | sed 's/^/       /'
  RC=${PIPESTATUS[0]}
  if [ "$RC" != 0 ]; then
    RELAXED=false
    [ "$RC" = 124 ] && say "   relax took more than 25 s"
    say "   THE LEGS DID NOT RELAX: hold Pupper by its body. Stopping everything anyway"
  fi
else
  say "2/4 no robot stack running: nothing to relax"
fi

# 3. Everything, at once. The launches first, so that nothing is started again.
FOUND=$(pids_of "$EVERYTHING" | wc -l | tr -d ' ')
if [ "$FOUND" != 0 ]; then
  say "3/4 kill -9: $FOUND processes"
  signal_all KILL "$LAUNCHES"
  if [ $RELAXED = false ]; then             # its own exit switches the motors off, a kill -9 does not
    signal_all TERM 'ros2_control_node'
    wait_gone 'ros2_control_node' 20
  fi
  if [ -n "$(pids_of 'follow_service\.py')" ]; then   # not part of the demo; killed outright it keeps the Hailo
    signal_all TERM 'follow_service\.py'
    wait_gone 'follow_service\.py' 20
  fi
  signal_all KILL "$EVERYTHING"
  wait_gone "$EVERYTHING" 20 || signal_all KILL "$EVERYTHING"      # started in between: once more
  wait_gone "$EVERYTHING" 5
else
  say "3/4 nothing running: nothing to kill"
fi
PORT_PIDS=$(ss -ltnpH "sport = :8000" 2>/dev/null | grep -o "pid=[0-9]*" | cut -d= -f2 | sort -u)   # an older robot server
[ -n "$PORT_PIDS" ] && kill -s KILL $PORT_PIDS 2>/dev/null && sleep 0.3

# 4. The final check.
LEFT=$(list_of "$EVERYTHING")
PORT=$(curl -s -m 2 -o /dev/null -w '%{http_code}' localhost:8000/health 2>/dev/null)
sudo -n systemctl start pupper-gui 2>/dev/null          # the robot's own screen app, as the lab's stop does
if [ -z "$LEFT" ] && { [ -z "$PORT" ] || [ "$PORT" = 000 ]; }; then
  say "4/4 all stopped: nothing of the demo is running ($((SECONDS - START)) s)"
  exit 0
fi
say "4/4 NOT everything stopped:"
[ -n "$LEFT" ] && echo "$LEFT" | sed 's/^/       /'
[ -n "$PORT" ] && [ "$PORT" != 000 ] && echo "       something still answers on port 8000: ss -ltnp 'sport = :8000'"
echo "       Run this again; if it stays, reboot the Pupper (sudo reboot) with Pupper lying down."
exit 1
