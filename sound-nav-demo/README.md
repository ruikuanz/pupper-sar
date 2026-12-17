# sound-nav-demo: Pupper follows a sound, step by step

> **NOT PART OF THE SEARCH-AND-RESCUE DEMO.** This is a separate, smaller demonstration of sound navigation
> alone. The full demo is in `sound-navigation/`; it does not use anything here.

Pupper listens for a sound and turns to face it. It walks a short step towards it, stops, listens again and turns
to wherever the sound now is, and walks again. It keeps going round that loop until you stop it. Move the sound
(walk round the room with a speaker, or take turns calling) and Pupper follows it.

```
LISTEN ── a bearing ──> TURN (on the spot, by the IMU) ──> WALK (3 s, about 0.5 m) ──> BRAKE (0.5 s) ──┐
  ^  stands still; bearings count after 1 s still                                                       │
  └─────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Listening:** it stands still and takes bearings from the sound module (`/sound/bearing`, the
  four-microphone script, through `sound-navigation/robot/sound_node.py`). A bearing counts only once Pupper has
  stood still for 1 s, and only with confidence 0.5 or more. It goes on the first good one (`--agree 2` waits for
  two that agree within 20°). Nothing heard: it stands and keeps listening.
- **Turning:** on the spot, by the IMU's yaw, at most 0.8 rad/s, to within 6°. Within 10° of the nose it does not
  turn. Bearings heard while Pupper moves are ignored: the legs are loud and the microphones move.
- **Walking:** 0.30 m/s commanded for 3 s (about 0.5 m on the floor), holding that heading.
- **It never ends by itself, never sees anything in its way and never stops at the sound.** Keep the floor clear,
  and take the speaker away or step aside when Pupper reaches it.

## Running it on the Pupper

Plug the DJI receiver into the Pupper and switch the four transmitters on, as for the demo. All on the Pupper.

1. Start the sound-navigation stack (robot stack, sound module; navigation stays idle, motion off), T1:
   ```bash
   cd ~/sar-pupper/sound-navigation
   ```
   ```bash
   bash start.sh --no-game
   ```
2. The stop, typed and **not sent**, in its own terminal (Return drops Pupper to the floor):
   ```bash
   bash ~/sar-pupper/sound-navigation/robot/relax.sh --now
   ```
3. Stand Pupper up, T1:
   ```bash
   bash robot/stand_up.sh
   ```
4. Dry run first, T2. It prints every bearing it hears and what it would do; Pupper does not move:
   ```bash
   bash ~/sar-pupper/sound-nav-demo/run.sh
   ```
   Make a sound from a known side (right should read positive, left negative). Ctrl+C when satisfied.
5. For real, T2, someone beside Pupper:
   ```bash
   bash ~/sar-pupper/sound-nav-demo/run.sh --move
   ```
6. **Stop it:** Ctrl+C in T2, or from any other terminal:
   ```bash
   bash ~/sar-pupper/sound-nav-demo/stop.sh
   ```
   It sends zeros for half a second and exits; Pupper stays standing. In an emergency press Return in the stop
   terminal (step 2). Afterwards `bash robot/relax.sh`, then `bash stop.sh` in `~/sar-pupper/sound-navigation`.

Settings (`bash run.sh --help`): `--walk-s` (step length in seconds, 0.5–8), `--speed` (m/s commanded, at most
0.3), `--agree` (bearings that must agree), `--settle-s`, `--min-confidence`.

**How it gets the legs:** it publishes on `/nav_cmd_vel`, navigation's input to the demo's velocity mux.
Navigation sends nothing there while it is idle, so this takes the legs; the joystick and the dodge node still rank
above it. If a navigation run is started (`tools/pupper start`), this sends nothing until the run ends. Do not run
both.

## Files

| File | What |
|---|---|
| `stepper.py` | the loop's logic, no ROS (listen, turn, walk, brake) |
| `listen_step.py` | the ROS node on the Pupper: `/sound/bearing` + IMU in, `/nav_cmd_vel` out |
| `run.sh`, `stop.sh` | start it (dry run unless `--move`), stop it from another terminal |
| `room_sim.py` | a simulated room: a sound source that jumps to a new place every minute, noisy bearings with echoes, legs slower than commanded (`python3 room_sim.py`, `python3 room_sim.py --runs 50`) |
| `tests/test_stepper.py` | `python3 -m pytest sound-nav-demo/tests -q` |

## What has been checked

- In simulation (`room_sim.py`, 50 runs, the source moving every 60 s): just before each move Pupper was a median
  0.30 m from the source, within 1 m 86 % of the time. With `--agree 2`: 0.40 m and 71 % (it waits longer).
- **Not tested on the robot.** Check the bearing sign first with claps from a known side (step 4).
