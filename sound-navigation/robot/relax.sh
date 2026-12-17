#!/bin/bash
# Let Pupper's legs go from a terminal on the Pupper, without a gamepad or Gemini (tools/pupper relax runs this).
# The motors relax and Pupper settles onto the floor. With no gamepad plugged in, this (or stop.sh) is how to stop it.
#
#   bash robot/relax.sh            relax
#   bash robot/relax.sh --now      skip the lab's robot server (its request waits behind anything it has queued)
#                                  and switch the leg controllers off through the controller manager at once
#
# What it does, in order:
#   1. If the subway-surfers player (port 8770) holds the legs (sar_walk), it is asked to stop and let go.
#   2. The lab's robot server, when it answers on port 8000: POST /walking/deactivate, the button's request.
#   3. If the server does not answer, or a leg controller is still active 5 s later, every active leg controller
#      is switched off straight through the controller manager (robot/legs.sh relax).
# The last line says whether any leg controller is still active. Exit 0 only when none is.
HERE=$(cd "$(dirname "$0")" && pwd)
SERVER=http://127.0.0.1:8000
GAME=http://127.0.0.1:8770
NOW=false
for arg in "$@"; do
  case "$arg" in
    --now|--direct) NOW=true ;;
    -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $arg (--now, --help)"; exit 2 ;;
  esac
done

# 1. The subway-surfers player.
STATUS=$(curl -s -m 1 "$GAME/status" 2>/dev/null)
if [ -n "$STATUS" ] && printf '%s' "$STATUS" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s.get("ready") or str(s.get("state","")).startswith("fell") else 1)' 2>/dev/null; then
  echo "[1/3] the subway-surfers player holds the legs: asking it to stop and let go"
  curl -s -m 2 -X POST -H "Content-Type: application/json" -d '{}' "$GAME/stop" >/dev/null 2>&1
  curl -s -m 8 -X POST -H "Content-Type: application/json" -d '{}' "$GAME/lie_down" >/dev/null 2>&1 && sleep 1
else
  echo "[1/3] the subway-surfers player does not hold the legs"
fi

# 2. The lab's robot server.
DONE=false
if [ $NOW = false ] && curl -s -m 2 -o /dev/null "$SERVER/health"; then
  echo "[2/3] route: the lab's robot server ($SERVER/walking/deactivate)"
  OUT=$(curl -s -m 10 -X POST -H "Content-Type: application/json" -d '{}' "$SERVER/walking/deactivate" 2>/dev/null)
  echo "      the server says: $(printf '%s' "$OUT" | python3 -c 'import json,sys
try:
    print(json.load(sys.stdin).get("message", "done"))
except ValueError:
    print("nothing")' 2>/dev/null)"
  if bash "$HERE/legs.sh" wait relaxed 5; then DONE=true
  else echo "      a leg controller is still active after 5 s: switching it off directly"; fi
else
  [ $NOW = true ] && echo "[2/3] the robot server is skipped (--now)" \
                  || echo "[2/3] the lab's robot server does not answer on $SERVER (Pupper's voice is off): going direct"
fi

# 3. Straight through the controller manager.
if [ $DONE = false ]; then
  echo "[3/3] route: the controller manager directly (robot/legs.sh relax)"
  bash "$HERE/legs.sh" relax | sed 's/^/      /'
  ROUTE="the controller manager"
else
  echo "[3/3] not needed"; ROUTE="the lab's robot server"
fi

LINE=$(bash "$HERE/legs.sh" status); CODE=$?
if [ $CODE = 3 ]; then echo "relax: could not check. $LINE"; exit 3; fi
if bash "$HERE/legs.sh" wait relaxed 1; then
  echo "relax: OK through $ROUTE: no leg controller holds the legs, Pupper is lying down. $LINE"; exit 0
fi
echo "relax: FAILED: a leg controller is still active. $LINE"
echo "      Last resort: bash $HERE/stop_demo.sh (stops the whole stack; the motors go limp)"
exit 1
