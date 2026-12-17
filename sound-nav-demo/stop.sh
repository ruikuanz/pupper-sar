#!/bin/bash
# Stop the sound-navigation side demo (listen_step.py) from another terminal: it sends zeros for half a second,
# then exits. Pupper stays standing; the robot stack keeps running. NOT PART OF THE SEARCH-AND-RESCUE DEMO.
PIDFILE=/tmp/sound-nav-demo.pid
if [ ! -f "$PIDFILE" ]; then echo "not running (no $PIDFILE)"; exit 0; fi
PID=$(cat "$PIDFILE")
if ! kill -0 "$PID" 2>/dev/null; then echo "not running (stale $PIDFILE)"; rm -f "$PIDFILE"; exit 0; fi
kill -INT "$PID"
for i in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || { echo "stopped"; exit 0; }; sleep 0.1; done
echo "still running after 2 s: press Ctrl+C in its terminal, or the e-stop (bash ~/sar-pupper/sound-navigation/robot/relax.sh --now)"
exit 1
