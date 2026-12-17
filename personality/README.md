# Pupper's voice

What Pupper says during a rescue, and how each line gets from a mission event to
its speaker. Pupper is calm, speaks in short sentences, and only promises what it
can do itself.

## What it says

| Event | Line |
| --- | --- |
| `start` | "Pupper, on duty. If you need help, call out. I will come to your voice." |
| `heard` | "I hear you. Keep calling. I'm coming to you." |
| `no_sound` | "I can't hear anyone yet. Call out if you need help. Still searching." |
| `refix` | "Call out again, so I can find you." |
| `dodge` | "Something flew past me. I'm okay." |
| `arrived` | "I'm here. I can't see you. Can you hear me?" |
| `saved` | Comforts the person and offers a game of Lane Hound |
| `hold` | "I've stopped. I need my team. Still here." |

`callouts.py` is the one place to add or change a line.

## How a line gets said

```
/nav/event, /dodge/event        ROS topics on the robot
  → event_bridge.py             posts the event to the robot server
  → mission_feed.py             skips repeats, and never talks over another line
       Gemini connected         Gemini Live says it
       otherwise                a recorded clip, or espeak-ng
```

Only events listed in `callouts.py` get through, so nothing else can put words in
Pupper's mouth. Gemini is off in the demo, which uses the recordings in
[`sound-navigation/voice-clips/`](../sound-navigation/voice-clips/).

## Use it

It runs on the CS 123 lab's robot server, so `gemini_pupper` must sit next to this
repository. Set `GEMINI_PUPPER_DIR` if it is somewhere else.

```bash
python3 personality/run.py chat         # talk to it in text: no robot, needs GEMINI_API_KEY
python3 personality/run.py say test     # on the robot: "Voice check. Pupper here."
python3 personality/doctor.py           # on the robot: why is Pupper silent?
python3 personality/test_personality.py
```

The demo starts the voice by itself. `personality/start.sh --kiosk` runs it alone,
with Gemini on Pupper's own screen. It starts the robot stack too, so follow the
safety notes in [RUNNING.md](../RUNNING.md#safety).
