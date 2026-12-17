#!/bin/bash
# Start sound navigation on the Pupper: one command. (It runs robot/start_demo.sh with the flags below.)
#
#   bash start.sh                  robot stack + walking controller (loaded, not active), sound module, navigation
#                                  (motion OFF), terrain agility (Pupper stops in front of the cardboard),
#                                  Pupper's scripted voice; Gemini OFF; no phrase detector, no dodge node.
#                                  Pupper stays lying down. Then: python3 tools/pupper watch (../RUNNING.md).
#   bash start.sh --stand          ... and stand Pupper up at the end (robot/stand_up.sh). PUPPER STANDS UP
#   bash start.sh --motion         navigation may walk as soon as a search is started (someone beside Pupper!)
#   bash start.sh --no-terrain     without terrain agility: NOTHING then stops Pupper at the cardboard (tests only)
#   bash start.sh --dodge          also the dodge node (needs the USB cameras) and Pupper Dodging View
#   bash start.sh --gemini         also Gemini Live on Pupper's screen (the kiosk)
#   bash start.sh --no-voice       silent: no robot server, no call-outs (lines only in tools/pupper watch)
#   bash start.sh --keyword        also the phrase detector (normally the operator ends the search with `found`)
#   bash start.sh --no-sound       no sound module (send bearings by hand: tools/pupper bearing 30)
#   bash start.sh --no-game        comfort does not offer the subway-surfers player
#   bash start.sh --no-view        no Pupper Dodging View (port 8077): saves CPU for the dodge node
#
# Before: the DJI Mic 3 receiver plugged into the Pupper in Q mode, the four transmitters on (../RUNNING.md).
# After:  bash robot/stand_up.sh (or --stand), then tools/pupper motion on, tools/pupper start.
# Stop:   bash stop.sh. Logs: /tmp/sar-demo/. Everything else: ../RUNNING.md.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VOICE=(--no-kiosk); TERRAIN=(--terrain); DODGE=(--no-dodge); PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gemini|--kiosk) VOICE=(--gemini) ;;
    --voice) VOICE=(--no-kiosk) ;;
    --no-voice) VOICE=(--no-voice) ;;
    --terrain) TERRAIN=(--terrain) ;;
    --no-terrain) TERRAIN=(--no-terrain) ;;
    --dodge) DODGE=(--dodge) ;;
    --no-dodge) DODGE=(--no-dodge) ;;
    --stand|--motion|--keyword|--no-keyword|--no-sound|--no-game|--no-view)
      PASS+=("$1") ;;
    --sound|--game) PASS+=("$1" "${2:-}"); shift ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (bash start.sh --help lists them)"; exit 1 ;;
  esac
  shift
done

# The DJI receiver: without it the sound module starts and then waits (tools/pupper watch shows "sound missing").
if ! printf '%s' "${PASS[*]:-}" | grep -q -- "--no-sound"; then
  if arecord -l 2>/dev/null | grep -qi "dji\|wireless mic"; then
    echo "sound: the DJI receiver is plugged in: $(arecord -l 2>/dev/null | grep -i -m1 "dji\|wireless mic" | cut -c1-90)"
  else
    echo "sound: NO DJI RECEIVER in arecord -l. Plug it into a USB socket (Q mode, transmitters on); the sound module"
    echo "       keeps trying. The cards it sees:"; arecord -l 2>/dev/null | grep "^card" | sed 's/^/         /'
  fi
fi
# Pupper's scripted voice (Gemini off): the call-outs recorded with Piper (an eager male voice, 2 Dec), one voice for every
# line. The repo's recordings win (30 Nov night: until then cp -n kept older ones on the robot, and the comfort line played
# in a different, deep voice). A different recording already on the robot is moved to personality/clips/replaced/,
# not deleted (personality/clips/ is not in git); lines the repo has no recording of are left alone.
if [ "${VOICE[0]}" != "--no-voice" ] && [ -d "$HERE/voice-clips" ]; then
  CLIPS="$HERE/../personality/clips"
  mkdir -p "$CLIPS"
  for f in "$HERE"/voice-clips/*.wav; do
    t="$CLIPS/$(basename "$f")"
    if [ -f "$t" ] && ! cmp -s "$f" "$t"; then
      mkdir -p "$CLIPS/replaced" && mv "$t" "$CLIPS/replaced/$(basename "$f" .wav).$(date +%Y%m%d-%H%M%S).wav" \
        && echo "voice: replaced the robot's own $(basename "$f") (the old one is in personality/clips/replaced/)"
    fi
    [ -f "$t" ] || cp "$f" "$t"
  done
  echo "voice: $(ls "$HERE/../personality/clips/"*.wav 2>/dev/null | wc -l | tr -d ' ') recordings in personality/clips/"
fi
echo "sound navigation: robot/start_demo.sh ${VOICE[*]} ${TERRAIN[*]} ${DODGE[*]} ${PASS[*]:-}"
exec bash "$HERE/robot/start_demo.sh" "${VOICE[@]}" "${TERRAIN[@]}" "${DODGE[@]}" ${PASS[@]+"${PASS[@]}"}
