#!/bin/bash
# Play subway surfers (Lane Hound) against Pupper, from the LAPTOP (macOS). After the run, with the demo stack STOPPED.
#
#   sound-navigation/tools/play_game.sh $PUPPER            start the game on the Pupper (its own robot stack, through
#                                                          subway-surfers/surfer/start.sh), open the tunnel, open the page
#   sound-navigation/tools/play_game.sh $PUPPER -- --source camera   arguments after -- go to surfer/start.sh (the player)
#   sound-navigation/tools/play_game.sh $PUPPER --stop     stop the game on the Pupper (surfer/stop.sh: Pupper lies down,
#                                                          the game's robot stack stops) and close the laptop's tunnels
#   --yes           do not ask before the robot stack starts (someone is already holding Pupper for homing)
#   --port 8772     open the tunnel on another laptop port (macOS sometimes holds 8770 itself; picked automatically)
#   PUPPER_ADDR=... instead of the address argument; PUPPER_SSH_KEY=... another key (default ~/.ssh/id_ed25519_pupper)
#
# What happens:
#   1. Checks the Pupper over ssh. If the demo's stack (sound-navigation/start.sh) or the dodging stack is still
#      running, it stops HERE and says how to stop it: the game needs its own robot stack, and surfer/start.sh refuses
#      to run beside another one. On the Pupper:  bash ~/sar-pupper/sound-navigation/stop.sh
#   2. If the game's robot stack is not up yet, starting it HOMES THE LEGS (they move to their end stops): it asks you
#      to have someone hold Pupper off the floor by its body, then runs  cd ~/sar-pupper/subway-surfers &&
#      bash surfer/start.sh  on the Pupper (see RUNNING.md). About a
#      minute. Nothing walks yet.
#   3. ssh -N -L 8770:localhost:8770 in the background (an existing tunnel that already answers is reused), waits for
#      the player, and opens http://localhost:8770 (the page uses the laptop's webcam; localhost counts as secure).
#   4. Press Start on the page: PUPPER STANDS UP AND PLAYS. 0.5 m clear on each side.
#   5. Ctrl+C here closes the tunnel; the game keeps running on the Pupper until  --stop.
set -uo pipefail
KEY=${PUPPER_SSH_KEY:-$HOME/.ssh/id_ed25519_pupper}
GAME_DIR='~/sar-pupper/subway-surfers'
REMOTE_PORT=8770
ADDR=${PUPPER_ADDR:-}; STOP=false; PORT=""; YES=false; GAME_ARGS=""
usage() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --stop) STOP=true ;;
    --yes) YES=true ;;
    --port) shift; PORT=${1:-}; case "$PORT" in ''|*[!0-9]*) echo "--port needs a number"; exit 2 ;; esac ;;
    -h|--help) usage; exit 0 ;;
    --) shift; for a in "$@"; do GAME_ARGS="$GAME_ARGS $(printf %q "$a")"; done; break ;;
    -*) echo "unknown option $1 (--stop, --yes, --port N, --help)"; exit 2 ;;
    *) ADDR=$1 ;;
  esac
  shift
done
if [ -z "$ADDR" ]; then
  echo "Which Pupper? Give its address:  $0 <pupper-address>   (or export PUPPER_ADDR=...)"; exit 2
fi
case "$ADDR" in *@*) TARGET=$ADDR ;; *) TARGET=pi@$ADDR ;; esac
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8)
[ -f "$KEY" ] || echo "note: no key at $KEY (set PUPPER_SSH_KEY); ssh may refuse the login"
on_pupper() { ssh "${SSH_OPTS[@]}" "$TARGET" "$@"; }
# Patterns in brackets ("[r]os2...") never match the ssh command line that carries them.
running() { on_pupper "pgrep -f '$1' >/dev/null"; }

player_answers() { curl -s -m 2 "http://localhost:$1/status" 2>/dev/null | grep -q '"state"'; }   # the player, not any server
our_tunnels() { pgrep -f "ssh.*-L [0-9]*:localhost:$REMOTE_PORT.*$TARGET" 2>/dev/null; }

if ! on_pupper true 2>/dev/null; then
  echo "cannot reach $TARGET over ssh (wrong address, another network, or the host key was never accepted: log in"
  echo "once by hand). Its address: on the Pupper's screen, or  hostname -I  there."; exit 1
fi

if [ $STOP = true ]; then
  echo "stopping the game on $TARGET (subway-surfers/surfer/stop.sh: Pupper lies down, the game's robot stack stops)"
  on_pupper "cd $GAME_DIR && bash surfer/stop.sh" 2>&1 | sed 's/^/      /'
  RC=${PIPESTATUS[0]}
  PIDS=$(our_tunnels)
  if [ -n "$PIDS" ]; then
    # shellcheck disable=SC2086
    kill $PIDS 2>/dev/null && echo "closed the laptop's tunnel(s) to the player (pid $(echo $PIDS))"
  fi
  exit "$RC"
fi

# 1. Nothing else may hold the robot.
echo "[1/4] checking the Pupper ($TARGET)"
if ! on_pupper "test -f $GAME_DIR/surfer/start.sh"; then
  echo "      $GAME_DIR/surfer/start.sh is not on the Pupper: git pull there first"; exit 1
fi
STACK_UP=false
if running '[r]os2_control_node'; then
  if running '[c]md_vel_mux_node'; then
    STACK_UP=true                                           # the game's own stack (pupper/stack.sh) is already up
  else
    echo "      ANOTHER ROBOT STACK IS STILL RUNNING on the Pupper (the demo's or the dodging one). The game needs its own."
    echo "      Lay Pupper down and stop it first, on the Pupper:"
    if running '[n]av_node.py' || running '[d]emo.launch.py'; then
      echo "        bash ~/sar-pupper/sound-navigation/stop.sh      (does both)"
    else
      echo "        bash ~/sar-pupper/projectile-dodging/robot/stop.sh"
    fi
    echo "      then run this again."; exit 1
  fi
fi

# 2. The game: its robot stack (homing) and the player.
if [ $STACK_UP = false ]; then
  echo "[2/4] the game's robot stack is not running: starting it HOMES THE LEGS (they move to their end stops)."
  echo "      Someone must hold Pupper off the floor by its body until this says the walking controller is loaded."
  if [ $YES = false ]; then
    if [ -t 0 ]; then
      read -r -p "      Press Return when someone is holding Pupper (Ctrl+C to cancel) " _
    else
      echo "      not a terminal: run again with --yes once someone holds Pupper"; exit 2
    fi
  fi
else
  echo "[2/4] the game's robot stack is already running (no homing)"
fi
echo "      on the Pupper: cd $GAME_DIR && bash surfer/start.sh$GAME_ARGS"
on_pupper "cd $GAME_DIR && bash surfer/start.sh$GAME_ARGS" 2>&1 | grep -v "^ready. From your laptop" | sed 's/^/      /'
if [ "${PIPESTATUS[0]}" != 0 ]; then
  echo "      the game did not start (above; on the Pupper: tail /tmp/lane-hound/server.log /tmp/lane-hound/robot.log)"; exit 1
fi
[ $STACK_UP = false ] && echo "      homing is over: Pupper can be put down on the floor, lying, facing the laptop"

# 3. The tunnel.
TUNNEL=""
cleanup() {
  if [ -n "$TUNNEL" ] && kill -0 "$TUNNEL" 2>/dev/null; then
    kill "$TUNNEL" 2>/dev/null; echo; echo "tunnel closed. The game still runs on the Pupper:  $0 $ADDR --stop  stops it."
  fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM
if [ -z "$PORT" ]; then
  PORT=$REMOTE_PORT
  # Reuse a tunnel that already answers; else find a free laptop port (macOS's sharingd can hold 8770).
  if ! player_answers $PORT; then
    while lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do PORT=$((PORT + 2)); done
    [ $PORT != $REMOTE_PORT ] && echo "      laptop port $REMOTE_PORT is taken by something else: using $PORT"
  fi
fi
if player_answers "$PORT"; then
  echo "[3/4] a tunnel on localhost:$PORT already reaches the player: reusing it (this script will not close it)"
else
  echo "[3/4] tunnel: ssh -N -L $PORT:localhost:$REMOTE_PORT $TARGET"
  ssh "${SSH_OPTS[@]}" -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -N -L "$PORT:localhost:$REMOTE_PORT" "$TARGET" &
  TUNNEL=$!
fi
for _ in $(seq 1 20); do player_answers "$PORT" && break; sleep 1; done
if ! player_answers "$PORT"; then
  echo "      the player does not answer through the tunnel. On the Pupper: tail /tmp/lane-hound/server.log"; exit 1
fi

# 4. The page.
echo "[4/4] opening http://localhost:$PORT  (allow the camera; press Start to play: PUPPER STANDS UP AND MOVES)"
open "http://localhost:$PORT" 2>/dev/null || echo "      open http://localhost:$PORT in a browser"
if [ -n "$TUNNEL" ]; then
  echo "      Ctrl+C closes the tunnel. Stop the game (Pupper lies down):  $0 $ADDR --stop"
  wait "$TUNNEL"
  echo "the tunnel ended by itself (the Pupper went away?)"; TUNNEL=""
fi
