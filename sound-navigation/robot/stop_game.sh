#!/bin/bash
# Stop the subway-surfers player and hand the legs back to the demo. On the Pupper:
#
#   bash robot/stop_game.sh
#
# 1. The player stops playing (POST /stop): Pupper stands still.
# 2. If the player's controller (sar_walk) holds the legs (standing, playing or fallen), it lets them go
#    (POST /lie_down): Pupper settles onto the floor. The lab's Stand up / Relax do not know sar_walk, so this step is what
#    lets them take the legs again. If Start was never pressed, the demo's own controller still holds the legs
#    and they are left alone.
# 3. The player's server goes.
#
# Never the plain surfer/stop.sh during the demo: it also runs pupper/stack.sh stop, which kills
# every ros2 launch on the Pupper, the demo's included. robot/stop_demo.sh runs this first by itself. Mission
# Control's Stand up and Relax do only step 2 (the game's page stays up, so Start on it plays again).
PORT=8770
STATUS=$(curl -s -m 2 localhost:$PORT/status 2>/dev/null)
if [ -z "$STATUS" ]; then
  pkill -f "[s]urfer/server.py" 2>/dev/null
  echo "the player was not running"; exit 0
fi
curl -s -m 2 -X POST localhost:$PORT/stop >/dev/null 2>&1
if printf '%s' "$STATUS" | python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if s.get("ready") or str(s.get("state","")).startswith("fell") else 1)' 2>/dev/null; then
  curl -s -m 8 -X POST localhost:$PORT/lie_down >/dev/null 2>&1 && sleep 2
  echo "the player let the legs go (sar_walk off): Pupper is lying down"
fi
pkill -f "[s]urfer/server.py" 2>/dev/null
echo "the player stopped"
