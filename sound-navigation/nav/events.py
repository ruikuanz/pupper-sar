"""What the mission reports, the line Pupper says for each, and the team's cue for each stage.

The words themselves belong to personality/callouts.py: that list is what Gemini is given
and what the robot's own voice says. This file reads it, so a line is reworded in one place.
If that file cannot be read (sound-navigation copied somewhere on its own), the copy below is
used; tests/test_mission.py fails if the two ever differ.

The list is used three ways here:
  - robot/nav_node.py publishes every event on /nav/event; personality/event_bridge.py passes
    the spoken ones to Pupper's voice and drops the rest;
  - the mission waits for a line to finish before it listens (Pupper's voice reaches its own mics);
  - tools/pupper watch shows the line and the cue, so the team can follow a run without the script.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

# The mission's spoken events and their lines (a copy of personality/callouts.py, see above).
FALLBACK_LINES = {
    "start": "Pupper, on duty. If you need help, call out. I will come to your voice.",
    "heard": "I hear you. Keep calling. I'm coming to you.",
    "no_sound": "I can't hear anyone yet. Call out if you need help. Still searching.",
    "refix": "Call out again, so I can find you.",
    "arrived": "I'm here. I can't see you. Can you hear me?",
    "saved": "I've got you. You're not alone now. "
             "Would you like to play a game with me? It's called Lane Hound, my version of Subway Surfers.",
    "hold": "I've stopped. I need my team. Still here.",
    "cancelled": "Team: rescue cancelled. Standing by.",
}
# Said by the dodge node's own event (the bridge listens to /dodge/event), shown in tools/pupper watch.
DODGE_LINE = "Something flew past me. I'm okay. Still coming."
CALLOUTS_FILE = Path(__file__).resolve().parent.parent.parent / "personality" / "callouts.py"


def load_lines(path=CALLOUTS_FILE) -> tuple[dict, str]:
    """(event -> words, where they came from)."""
    try:
        spec = importlib.util.spec_from_file_location("pupper_callouts", str(path))
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = module             # dataclasses look their module up by name
        spec.loader.exec_module(module)
        lines = {name: c.words for name, c in module.CALLOUTS.items() if name in FALLBACK_LINES and c.words}
        if set(lines) == set(FALLBACK_LINES):
            return lines, str(path)
    except Exception:
        pass
    return dict(FALLBACK_LINES), "sound-navigation/nav/events.py (personality/callouts.py not readable)"


LINES, LINES_SOURCE = load_lines()

# Reported and logged, never spoken.
SILENT = {
    "preflight_failed", "fix", "line_set", "line_redrawn", "refix_rejected", "refix_timeout",
    "cover_seen", "paused", "resumed", "found", "walking_unknown",
    "blocked", "lane_blocked", "lane_clear", "jumped", "motion", "stand_down", "turning_to_listen", "dodged",
    "no_answer", "throws_on", "throws_off", "relisten", "relisten_quiet", "relisten_rejected",
    "step", "step_timeout", "estimate", "echo_ignored", "listen_quiet", "camera_quiet",
    "scan_stale", "scan_back", "imu_quiet", "imu_back",
}

MIN_SPEAK_S = 3.0
WORDS_PER_S = 3.0
SETTLE_AFTER_SPEECH_S = 1.0


def speak_time(event: str) -> float:
    """Seconds to wait after sending a spoken event before trusting the microphones."""
    line = LINES.get(event)
    if not line:
        return 0.0
    return max(MIN_SPEAK_S, len(line.split()) / WORDS_PER_S) + SETTLE_AFTER_SPEECH_S


def is_spoken(event: str) -> bool:
    return event in LINES


def cue(state: str, *, quiet: bool = False, s: float = 0.0, course=None,
        reason: str = "", motion: bool = True, throws: bool | None = None, arrive_why: str = "",
        blocked: str = "") -> dict:
    """The one thing the people in the room should be doing now: {"who", "text", "tone"}.

    tone: go (do this now), wait (be silent, keep clear), stop, done.
    throws: None when the throw window goes by distance; True/False when the team signals it.
    """
    def c(who, text, tone="wait"):
        return {"who": who, "text": text, "tone": tone}

    if state == "IDLE":
        return c("Everyone", "Places. Operator: Stand up (robot/stand_up.sh), keep Relax ready as the stop, then Start when the room is quiet.")
    if state == "PREFLIGHT":
        return c("Everyone", "Silence. Survivor: wait for Pupper to finish its opening line.")
    if state == "SEEK":
        if quiet:
            return c("Survivor", "Wait for Pupper to stop talking.")
        return c("Survivor", "CALL: \"Help!\" loudly toward Pupper, once every 5 seconds. Keep going until Pupper reaches you.", "go")
    if blocked and not throws and state in ("ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2"):
        if blocked == "the end of the floor":
            return c("Operator", "Pupper has stopped at the end of the floor. At the survivor? `pupper found`. "
                                 "Otherwise `pupper end`.", "go")
        return c("Operator", f"Pupper is standing still: {blocked}. It walks on by itself once that is gone. "
                             "At the survivor? `pupper found`. Something else? Clear it away.", "go")
    if state in ("ORIENT", "CONFIRM"):
        return c("Survivor", "Keep calling \"Help!\" every 5 seconds. Pupper steps toward you and stops to listen.",
                 "go")
    walking = state in ("ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2", "ARRIVE")
    if throws is not None and walking and throws:
        return c("Throwers", "PROJECTILES. Pupper stands still and dodges. Underhand lobs from your marks, one at a time, "
                             "3 seconds apart. Operator: `pupper dodge disarm` when you stop; Pupper then listens and "
                             "walks on. Survivor: keep calling \"Help!\" every 5 s.", "go")
    if throws is not None and state in ("ZONE1", "ZONE2"):
        return c("Survivor", "Keep calling \"Help!\" every 5 seconds until Pupper stops at the cover. "
                             "Throwers: wait for the operator's signal (`pupper dodge arm`).", "go")
    if state == "ZONE1":
        return c("Everyone", "Silence. Pupper is walking to the voice. No throws until it passes the 3 m markers.", "stop")
    if state == "REFIX":
        if quiet:
            return c("Survivor", "Get ready: wait for \"Call out again, so I can find you.\" to finish.")
        if throws is not None:
            return c("Survivor", "Pupper is listening: keep calling \"Help!\" every 5 seconds.", "go")
        return c("Survivor", "SECOND CALL: \"Help! Help me!\" twice, 2 seconds apart. Then stay quiet.", "go")
    if state == "ZONE2":
        lo, hi = (course.throw_from, course.throw_to) if course is not None else (3.0, 5.0)
        if s < lo:
            return c("Throwers", "Get ready. Throw only after Pupper passes the first pair of markers.")
        if s <= hi:
            return c("Throwers", "THROW WINDOW OPEN. Underhand lobs from your marks, one at a time, 3 seconds apart.", "go")
        return c("Throwers", "STOP THROWING. Pupper is past the last markers.", "stop")
    if state == "ARRIVE":
        if "cover" in (arrive_why or "") or not arrive_why:
            return c("Operator", "Pupper has stopped at the cover. Survivor: answer Pupper. Operator: `pupper found`. "
                                 "(Not the cover? Clear it away, then `pupper resume`.)", "go")
        return c("Operator", f"Pupper has stopped: {arrive_why}. The cover? `pupper found`. "
                             "Something else? Clear it away, then `pupper resume` (it walks on once the lane is clear).", "go")
    if state == "RESCUE":
        return c("Survivor", "Pupper found you. Put the cardboard down and answer Pupper. Operator: when its line "
                             "ends, `pupper end` and `pupper motion off`; T1 `bash stop.sh` (lays Pupper down); "
                             "carry Pupper to the laptop; T3 `sound-navigation/tools/play_game.sh $PUPPER` "
                             "(hold Pupper for homing), then Start on the game's page.", "done")
    if state == "PAUSED" and "walking controller" in (reason or ""):
        return c("Operator", "Paused: Pupper is not standing (no walking controller). `bash robot/stand_up.sh`, then `pupper resume`.",
                 "stop")
    if state == "PAUSED":
        return c("Operator", f"Paused: {reason or 'operator'}. `pupper resume` when Pupper is standing and clear.", "stop")
    if state == "HOLD":
        return c("Operator", f"Pupper has stopped: {reason or 'needs its team'}. Sort it out, then Resume or End run.", "stop")
    if state == "DONE":
        return c("Everyone", "Run over. Collect the balls. Reset the course.", "done")
    return c("Everyone", "")
