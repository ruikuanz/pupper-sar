#!/bin/bash
# Start the subway-surfers player (subway-surfers/surfer/server.py) on the demo's robot stack.
#
# tools/pupper game start runs this in comfort (tools/pupper game stop runs stop_game.sh). tools/play_game.sh no longer
# does (1 Dec): on the demo's stack the player had to load sar_walk on demand, and on 30 Nov the switch was refused and
# configure timed out. play_game.sh now runs subway-surfers/surfer/start.sh (the game's own stack) instead.
# Set config comfort.command to "bash robot/start_game.sh" to have navigation run it by itself when comfort starts.
# By hand, on the Pupper:
#
#   bash robot/start_game.sh                    Lane Hound, Pupper's eyes on the streamed game (the default)
#   bash robot/start_game.sh --game real        the real Subway Surfers (the laptop runs real/play.py)
#   bash robot/start_game.sh --source camera    Pupper looks at the monitor with its own camera
#   (any argument goes to surfer/server.py; see its --help)
#
# PUPPER_GAME=off (robot/start_demo.sh --no-game) makes this do nothing; PUPPER_GAME_ARGS gives the default arguments
# (robot/start_demo.sh --game "<args>").
#
# Why not surfer/start.sh: it starts its robot stack first, and refuses next to the demo's
# (its check looks for cmd_vel_mux_node; the demo's mux is fast_mux.py). The demo's stack already has all the
# player needs: the camera, the IMU, the controller manager, and /llm_cmd_vel as the mux's last input.
#
# Nothing moves here. The player stands Pupper up and plays only when Start is pressed on its page
# (http://localhost:8770 on the laptop, through: ssh -N -L 8770:localhost:8770 pi@<pupper>).
# Pressing Start hands the legs to the player's own controller, sar_walk. robot/stand_up.sh and robot/relax.sh take
# them back first; robot/stop_game.sh also stops the player.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$(dirname "$HERE")")
GAME=$REPO/subway-surfers
LOG=/tmp/lane-hound; mkdir -p $LOG
PORT=8770

if [ "${PUPPER_GAME:-on}" = "off" ]; then
  echo "the game is off for this demo (PUPPER_GAME=off): not started"; exit 0
fi
[ -f "$GAME/surfer/server.py" ] || { echo "no game at $GAME/surfer/server.py"; exit 1; }
if [ $# -eq 0 ] && [ -n "${PUPPER_GAME_ARGS:-}" ]; then
  # shellcheck disable=SC2086
  set -- $PUPPER_GAME_ARGS
fi

if curl -s -m 2 -o /dev/null localhost:$PORT/status; then
  echo "the player is already running on localhost:$PORT: left as it is (robot/stop_game.sh stops it)"; exit 0
fi
[ -f "$GAME/surfer/references/squat.json" ] || python3 "$GAME/surfer/squat_reference.py"

ARGS=""
for a in "$@"; do ARGS="$ARGS $(printf %q "$a")"; done
echo "starting the player:$ARGS (log $LOG/server.log)"
cd "$GAME" || exit 1
setsid nohup bash -c "source $HERE/env.sh; exec python3 -u $GAME/surfer/server.py$ARGS" > $LOG/server.log 2>&1 < /dev/null &
for i in $(seq 1 30); do curl -s -m 2 -o /dev/null localhost:$PORT/status && break; sleep 1; done
if ! curl -s -m 2 -o /dev/null localhost:$PORT/status; then
  echo "the player did not start; see $LOG/server.log"; tail -5 $LOG/server.log; exit 1
fi
echo "ready. Laptop: ssh -N -L $PORT:localhost:$PORT pi@$(hostname -s).local   then open http://localhost:$PORT and press Start"
