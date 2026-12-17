#!/bin/bash
# Stand Pupper up from a terminal on the Pupper, without a gamepad or Gemini (tools/pupper stand runs this).
# PUPPER STANDS UP. Floor clear around it, someone beside it; relax.sh (or stop.sh) lets it down again.
#
#   bash robot/stand_up.sh            stand up (the walking controller, gemini_walk, takes the legs)
#   bash robot/stand_up.sh --again    stand up again although gemini_walk is already active (it fell, and the
#                                     controller latched its e-stop: Pupper lies limp with the controller "active")
#   bash robot/stand_up.sh --direct   skip the lab's robot server; go straight to the controller manager
#
# What it does, in order:
#   1. If the subway-surfers player (port 8770) holds the legs (its sar_walk controller: ready, or fallen), it is
#      asked to stop and let go (POST /stop, POST /lie_down). Its page stays up.
#   2. The lab's robot server, when it answers on port 8000 (it runs while Pupper's voice is on):
#      POST /walking/activate, exactly the button's request. Then this checks the controller manager until
#      gemini_walk is active.
#   3. When the server does not answer (voice off), or answers but gemini_walk does not become active, the same
#      switch straight through the controller manager (robot/legs.sh stand: loads gemini_walk if the launch missed
#      it, checks Pupper is level and still, one strict switch).
#   A refusal for safety (Pupper tilted or being moved) is reported and never bypassed.
# The last line says plainly whether the walking controller is active. Exit 0 only if it is.
HERE=$(cd "$(dirname "$0")" && pwd)
SERVER=http://127.0.0.1:8000
GAME=http://127.0.0.1:8770
AGAIN=""; DIRECT=false
for arg in "$@"; do
  case "$arg" in
    --again) AGAIN="--again" ;;
    --direct) DIRECT=true ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $arg (--again, --direct, --help)"; exit 2 ;;
  esac
done

# 1. Take the legs back from the subway-surfers player, if its controller holds them.
STATUS=$(curl -s -m 1 "$GAME/status" 2>/dev/null)
if [ -n "$STATUS" ] && printf '%s' "$STATUS" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s.get("ready") or str(s.get("state","")).startswith("fell") else 1)' 2>/dev/null; then
  echo "[1/3] the subway-surfers player holds the legs: asking it to stop and let go"
  curl -s -m 2 -X POST -H "Content-Type: application/json" -d '{}' "$GAME/stop" >/dev/null 2>&1
  if curl -s -m 8 -X POST -H "Content-Type: application/json" -d '{}' "$GAME/lie_down" >/dev/null 2>&1; then
    sleep 1; echo "      the game let the legs go (its page stays up)"
  else
    echo "      could not free the legs from the game; the switch below turns its sar_walk off anyway"
  fi
else
  echo "[1/3] the subway-surfers player does not hold the legs"
fi

# 2. The lab's robot server, when it answers (voice on).
ROUTE=""
if [ $DIRECT = false ] && [ -z "$AGAIN" ] && curl -s -m 2 -o /dev/null "$SERVER/health"; then
  echo "[2/3] route: the lab's robot server ($SERVER/walking/activate)"
  OUT=$(curl -s -m 10 -X POST -H "Content-Type: application/json" -d '{}' "$SERVER/walking/activate" 2>/dev/null)
  read -r OK MSG < <(printf '%s' "$OUT" | python3 -c 'import json,sys
try:
    o = json.load(sys.stdin)
except ValueError:
    print("no-answer the server gave no answer"); sys.exit()
print("ok" if o.get("success", True) else "failed", str(o.get("message", "done")).replace("\n", " "))' 2>/dev/null)
  echo "      the server says: ${MSG:-nothing} (${OK:-no-answer})"
  case "$MSG" in
    *"won't stand up"*)
      echo "stand up: REFUSED for safety by the robot server. Set Pupper level on the floor, let go, and try again."
      bash "$HERE/legs.sh" status; exit 4 ;;
  esac
  if bash "$HERE/legs.sh" wait active 12; then
    ROUTE="the lab's robot server"
  else
    echo "      gemini_walk did not become active within 12 s: trying the controller manager directly"
  fi
else
  if [ $DIRECT = true ] || [ -n "$AGAIN" ]; then echo "[2/3] the robot server is skipped (${AGAIN:-$([ $DIRECT = true ] && echo --direct)})"
  else echo "[2/3] the lab's robot server does not answer on $SERVER (Pupper's voice is off): going direct"; fi
fi

# 3. Straight through the controller manager.
if [ -z "$ROUTE" ]; then
  echo "[3/3] route: the controller manager directly (robot/legs.sh stand $AGAIN)"
  bash "$HERE/legs.sh" stand $AGAIN | sed 's/^/      /'
  RC=${PIPESTATUS[0]}
  [ "$RC" = 4 ] && { echo "stand up: REFUSED for safety (above)."; bash "$HERE/legs.sh" status; exit 4; }
  ROUTE="the controller manager"
else
  echo "[3/3] not needed"
fi

LINE=$(bash "$HERE/legs.sh" status); CODE=$?
if [ $CODE = 0 ]; then
  echo "stand up: OK through $ROUTE. $LINE"
else
  echo "stand up: FAILED. $LINE"
  echo "      Look at: tail -40 /tmp/sar-demo/robot.log  (and /tmp/gemini-pupper/server.log if the voice is on)."
  echo "      Battery and homing: python3 $(dirname "$(dirname "$HERE")")/projectile-dodging/robot/homing_report.py --log /tmp/sar-demo/robot.log"
fi
exit $CODE
