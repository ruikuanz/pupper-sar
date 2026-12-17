#!/bin/bash
# Start everything the demo needs, on the Pupper. Then run the demo from a terminal: python3 tools/pupper (see
# ../RUNNING.md at the top of the repository).
# (For sound navigation on its own, ../start.sh runs this with the right flags: see RUNNING.md.)
#
#   robot/start_demo.sh                 everything; NOTHING may move the robot until you allow it (tools/pupper motion on)
#   robot/start_demo.sh --motion        navigation may walk as soon as a run is started (someone at the e-stop!)
#   robot/start_demo.sh --stand         at the end, stand Pupper up (robot/stand_up.sh). PUPPER STANDS UP
#   robot/start_demo.sh --no-voice      no robot server, no Gemini, no kiosk (Pupper's lines are only shown in tools/pupper watch)
#   robot/start_demo.sh --no-kiosk      Pupper's scripted voice (robot server, mission feed, call-outs) but no Gemini app
#   robot/start_demo.sh --gemini        the Gemini app on Pupper's screen (the kiosk; the default here). --voice: voice on
#   robot/start_demo.sh --keyword       start the phrase detector (off by default: the operator's `found` ends the search)
#   robot/start_demo.sh --no-terrain    no terrain agility (open-floor tests)
#   robot/start_demo.sh --no-dodge      no dodge node (and no Pupper Dodging View)
#   robot/start_demo.sh --no-sound      do not start the sound module (bearings by hand: tools/pupper bearing 30)
#   robot/start_demo.sh --sound "<cmd>" start another sound module with this shell command instead
#   robot/start_demo.sh --no-view       do not start Pupper Dodging View (port 8077)
#   robot/start_demo.sh --no-game       comfort does not start the subway-surfers player (robot/start_game.sh)
#   robot/start_demo.sh --game "<args>" the player's arguments, e.g. --game "--game real" for the real Subway Surfers
#   (by default robot/sound_node.py runs sound-localization/localize_angle.py)
#
# Then, in a terminal on the Pupper:  python3 tools/pupper watch   (the live view; commands: tools/pupper --help)
# Stop everything with robot/stop_demo.sh. Logs are in /tmp/sar-demo/.
#
# The walking controller (gemini_walk) is loaded INACTIVE: Pupper lies still until something stands it up
# (robot/stand_up.sh, tools/pupper stand, or --stand). The last lines say whether it is loaded and active.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$(dirname "$HERE")")
GEMINI_DIR=${GEMINI_PUPPER_DIR:-$HOME/gemini_pupper}
LOG=/tmp/sar-demo; mkdir -p $LOG /tmp/gemini-pupper
HOMING=$REPO/projectile-dodging/robot/homing_report.py
MOTION=false; VOICE=1; KIOSK="--kiosk"; KEYWORD=false; TERRAIN=true; DODGE=true; SOUND=${PUPPER_SOUND_CMD:-dji}
VIEW=true; STAND=false
while [ $# -gt 0 ]; do
  case "$1" in
    --motion) MOTION=true ;;
    --stand) STAND=true ;;
    --voice) VOICE=1 ;;
    --no-voice) VOICE=0 ;;
    --no-kiosk) KIOSK="" ;;
    --gemini|--kiosk) VOICE=1; KIOSK="--kiosk" ;;
    --keyword) KEYWORD=true ;;
    --no-keyword) KEYWORD=false ;;
    --terrain) TERRAIN=true ;;
    --no-terrain) TERRAIN=false ;;
    --dodge) DODGE=true ;;
    --no-dodge) DODGE=false ;;
    --sound) shift; SOUND=${1:-} ;;
    --no-sound) SOUND=none ;;
    --no-view) VIEW=false ;;
    --no-game) export PUPPER_GAME=off ;;
    --game) shift; export PUPPER_GAME_ARGS=${1:-} ;;
    -h|--help) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (--help lists them)"; exit 1 ;;
  esac
  shift
done
ROS="source /opt/ros/jazzy/setup.bash; source $HOME/pupperv3-monorepo/ros2_ws/install/local_setup.bash; export ROS_LOCALHOST_ONLY=1"
KIOSK_PROCS="[g]emini-pupper-kiosk|[p]ersonality/run.py kiosk|[r]obot/kiosk.py"

# Pieces of an earlier start whose launch has gone (killed, crashed) keep running on their own: a second velocity
# mux, a second terrain node, a camera node holding the cameras, an old robot server on port 8000 or a kiosk still
# connected to Gemini. Clear them first.
if ! pgrep -f "[r]os2_control_node" >/dev/null; then
  LEFT=$(pgrep -fa "[f]ast_mux.py|[d]odge_node.py|[t]errain_node.py|[r]obot/nav_node.py|[k]eyword_node.py|[r]obot/sound_node.py|[c]amera_node|[s]pawn_controllers.py|[p]ersonality/run.py|[r]obot/server.py|[p]ersonality/event_bridge.py|$KIOSK_PROCS" | cut -c1-110)
  if [ -n "$LEFT" ]; then
    echo "Left over from an earlier start (they would run twice and fight over the cameras and port 8000):"
    echo "$LEFT" | sed 's/^/      /'
    echo "      stopping them first (robot/stop_demo.sh)"
    bash "$HERE/stop_demo.sh" 2>&1 | sed 's/^/      /'
  fi
fi

if pgrep -f "[r]os2_control_node" >/dev/null; then
  echo "A robot stack is already running. Stop it first (robot/stop_demo.sh): the demo needs its own mux order."
  exit 1
fi

# Other things that take processor time (and the camera pictures). Not stopped here: say so, and how
# (as projectile-dodging/robot/start.sh does).
for unit in llm-agent; do
  if systemctl is-active --quiet $unit 2>/dev/null; then
    echo "note: the '$unit' service is running and uses the processor and the camera pictures too."
    echo "      For the demo, stop it first:  sudo systemctl stop $unit"
  fi
done
# The motors find their zero by driving every leg joint against its end stop the moment the stack starts. A leg held
# back (floor, mat, cable, Pupper on its side) or a battery too low for the motors leaves that leg's zero wrong, and
# Pupper then cannot stand up evenly, or at all.
[ -f "$HOMING" ] && python3 "$HOMING" --battery-only | sed 's/^/      /'
echo "HOMING: the legs are about to move to their end stops. Hold Pupper off the floor by its body, or put it on"
echo "        its stand, so that no leg touches anything, until this prints \"homing finished in ... s\" and"
echo "        \"Look at the legs now\" (a minute or more). Then lay it on the floor."

STEP1="robot stack, navigation (motion: $MOTION)"
[ $DODGE = true ] && STEP1="$STEP1, dodging (not armed)"
[ $TERRAIN = true ] && STEP1="$STEP1, terrain agility"
[ $KEYWORD = true ] && STEP1="$STEP1, phrase detector"
case "$SOUND" in ""|none) ;; *) STEP1="$STEP1, sound module" ;; esac
echo "[1/4] $STEP1"
echo "      log $LOG/robot.log"
rm -f /tmp/gemini-pupper/controllers_ready
export PUPPER_SOUND_CMD="$SOUND"
setsid nohup bash -c "$ROS; exec ros2 launch $HERE/demo.launch.py motion:=$MOTION keyword:=$KEYWORD terrain:=$TERRAIN dodge:=$DODGE gemini_dir:=$GEMINI_DIR" \
  > $LOG/robot.log 2>&1 < /dev/null &
if [ -d "$GEMINI_DIR" ]; then
  for i in $(seq 1 240); do [ -f /tmp/gemini-pupper/controllers_ready ] && break; sleep 1; done
  if [ -f /tmp/gemini-pupper/controllers_ready ]; then echo "      $(cat /tmp/gemini-pupper/controllers_ready)"
  else echo "      controllers still loading after 4 min; see $LOG/robot.log"; fi
else
  echo "      $GEMINI_DIR not found: gemini_walk is not loaded (PUPPER_WALKER=neural_controller_default for stand_up.sh)"
  sleep 20
fi
[ -f "$HOMING" ] && python3 "$HOMING" --log $LOG/robot.log | sed 's/^/      /'
echo "      Look at the legs now: all four should be folded the same way. If one sits further forward, home again"
echo "      (robot/stop_demo.sh, then this with the legs free): it cannot be corrected while running."
# The walking controller: spawn_controllers.py loads it, but gives up after its retries on a slow start (all the
# nodes above start at once and fill the Pi's four cores). Load it here if it is still missing.
if [ -d "$GEMINI_DIR" ] || [ -n "${PUPPER_WALKER:-}" ]; then
  bash "$HERE/legs.sh" load 2>&1 | sed 's/^/      /'
fi
CHECKS="path navigation up"
[ $DODGE = true ] && CHECKS="$CHECKS|dodge node up"
[ $TERRAIN = true ] && CHECKS="$CHECKS|terrain agility ready"
[ "$SOUND" = dji ] && CHECKS="$CHECKS|starting the sound module|with 4 or more input channels"
IFS='|' read -r -a NAMES <<< "$CHECKS"
for name in "${NAMES[@]}"; do
  # "pulse" (PipeWire, shared with Gemini) reports 32 channels; the raw receiver reports 4
  if [ "$name" = "with 4 or more input channels" ]; then
    grep -Eq "with ([4-9]|[1-9][0-9]+) input channel" $LOG/robot.log && found=1 || found=0
  else
    grep -q "$name" $LOG/robot.log && found=1 || found=0
  fi
  if [ $found = 1 ]; then echo "      ok: $name"; else echo "      NOT YET: $name (see $LOG/robot.log)"; fi
done
case "$SOUND" in
  ""|none) echo "      the sound module was not started here (--no-sound): start it now, or give bearings by hand: tools/pupper bearing 30" ;;
  dji) grep -q "Four-channel localization needs\|Could not start four-channel input\|Could not uniquely select\|More than one input matches" $LOG/robot.log \
         && echo "      SOUND MODULE PROBLEM: $(grep -m1 "Four-channel localization needs\|Could not start four-channel input\|Could not uniquely select\|More than one input matches" $LOG/robot.log)" ;;
esac

if [ $VOICE = 1 ]; then
  if [ -z "$KIOSK" ]; then
    # No Gemini this time: a kiosk left from an earlier start would reconnect to the new server and bring Gemini back.
    if pgrep -f "$KIOSK_PROCS" >/dev/null; then
      echo "      closing the Gemini kiosk left from an earlier start (--no-kiosk: Gemini stays off)"
      pkill -f "$KIOSK_PROCS" 2>/dev/null; sleep 1
    fi
    echo "[2/4] Pupper's scripted voice (the robot server, the mission feed, the event bridge); Gemini off"
  else
    echo "[2/4] Pupper's voice with Gemini (the robot server, the mission prompt, the event bridge, the kiosk)"
  fi
  bash "$REPO/personality/start.sh" $KIOSK 2>&1 | sed 's/^/      /' \
    || echo "      the voice did not start; the run works without it (lines are shown in tools/pupper watch)"
  # Who listens to the mission feed: the Gemini app counts as a listener; 0 means Gemini is off.
  LISTENERS=$(curl -s -m 3 localhost:8000/mission/recent 2>/dev/null | python3 -c 'import json,sys
try:
    print(int(json.load(sys.stdin).get("listeners", 0) or 0))
except Exception:
    print("?")' 2>/dev/null)
  case "$LISTENERS" in
    0) echo "      Gemini: off (no app connected to the mission feed)" ;;
    "?"|"") echo "      Gemini: unknown (the robot server's mission feed did not answer)" ;;
    *) if [ -z "$KIOSK" ]; then echo "      Gemini: $LISTENERS app(s) STILL CONNECTED although Gemini should be off: a browser on :8000 (a laptop through a tunnel?). Close it."
       else echo "      Gemini: on ($LISTENERS app(s) connected)"; fi ;;
  esac
else
  pgrep -f "$KIOSK_PROCS" >/dev/null && { echo "      closing a Gemini kiosk left from an earlier start"; pkill -f "$KIOSK_PROCS" 2>/dev/null; }
  echo "[2/4] no voice (--no-voice): no robot server on :8000; stand_up.sh and relax.sh go to the controller manager"
fi

echo "[3/4] Pupper Dodging View"
if [ $DODGE = true ] && [ $VIEW = true ] && ! pgrep -f "[t]ools/dodging_view.py" >/dev/null \
   && [ -f "$REPO/projectile-dodging/tools/dodging_view.py" ]; then
  setsid nohup bash -c "$ROS; exec python3 -u $REPO/projectile-dodging/tools/dodging_view.py" > $LOG/dodging_view.log 2>&1 < /dev/null &
fi
sleep 2

echo "[4/4] ready."
[ $DODGE = true ] && [ $VIEW = true ] && echo "      Pupper Dodging View:  http://$(hostname).local:8077"
echo "      Live view:            python3 $(dirname "$HERE")/tools/pupper watch      (commands: tools/pupper --help)"
echo "      Stand up / relax:     bash $HERE/stand_up.sh      bash $HERE/relax.sh"
echo "      Subway surfers:       after the run, stop this stack (stop.sh), then on the laptop: tools/play_game.sh <address>"
echo "      Stop everything:      bash $HERE/stop_demo.sh"
if [ $STAND = true ]; then
  echo "      --stand: PUPPER STANDS UP NOW"
  bash "$HERE/stand_up.sh" 2>&1 | sed 's/^/      /'
fi
# The check the whole start-up leads to: is the walking controller loaded, and is it active?
WALK=$(bash "$HERE/legs.sh" status 2>&1); WALK_CODE=$?
echo "      $WALK"
case $WALK_CODE in
  0) echo "      Nothing walks until a run is started with motion allowed." ;;
  1) echo "      Pupper is lying down and nothing may move it. Stand up (bash $HERE/stand_up.sh), then tools/pupper motion on, tools/pupper start." ;;
  *) echo "      PUPPER CANNOT STAND UP YET: see the line above and $LOG/robot.log." ;;
esac
exit 0
