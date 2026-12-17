#!/bin/bash
# Sound-navigation side demo: listen, turn, step, stop, listen again, until stopped.
# NOT PART OF THE SEARCH-AND-RESCUE DEMO (README.md). On the Pupper:
#
#   bash ~/sar-pupper/sound-nav-demo/run.sh            dry run: prints what it hears and would do, moves nothing
#   bash ~/sar-pupper/sound-nav-demo/run.sh --move     Pupper moves
#   bash ~/sar-pupper/sound-nav-demo/run.sh --help     the settings (step length, speed, bearings to agree)
#
# Stop it with Ctrl+C here, or from another terminal: bash ~/sar-pupper/sound-nav-demo/stop.sh
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=$HERE/../sound-navigation/robot/env.sh
[ -f "$ENV" ] && source "$ENV"
exec python3 -u "$HERE/listen_step.py" "$@"
