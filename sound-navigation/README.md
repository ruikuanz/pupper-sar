# Sound navigation

Pupper hears a call for help, turns to it, and walks to it in short steps,
listening again after each one. It never needs to see the person, and it is never
told where they are.

How to run it, in simulation or on the robot: [RUNNING.md](../RUNNING.md).
The math, with diagrams: open [`docs/sound_localization.html`](docs/sound_localization.html) in a browser.

## How it finds the direction

Four DJI microphones sit at the corners of a 120 × 234 mm rectangle on Pupper's
back. A call reaches each at a slightly different moment, under a millisecond
apart. [`sound-localization/`](sound-localization/) measures those delays with
GCC-PHAT, limited to the 200–5000 Hz voice band, and fits a plane wave to them.

One microphone pair can lock onto the wrong peak. For a rectangle, the delays must
add up (CH4 = CH2 + CH3), so `robot/dji_bearing.py` gives a bearing that fails
this a lower confidence.

The module gives one bearing per call, then waits for quiet. Its bearings are
**positive to the right**. Navigation uses **positive to the left**.
`robot/sound_adapter.py` is the one place that converts.

## How it walks there

```
IDLE → PREFLIGHT → SEEK → ORIENT ⇄ CONFIRM → ZONE1 → REFIX → ZONE2 → ARRIVE → RESCUE → DONE
                          (step)   (listen)
any state of a run ⇄ PAUSED (joystick, e-stop, fall, operator)      → HOLD (needs a person)
```

- **Step and listen.** On the first bearing it turns and walks 0.3 m, stops, and
  listens for up to 6 seconds. A bearing far from its estimate counts as an echo
  unless it repeats.
- **It listens only while standing still and silent.** Its own voice and motors
  reach its own microphones.
- **It walks a line, not a heading.** After a dodge it steers back onto the line.
  With no odometry, it works out where it is from the commands sent to the legs and
  the IMU's yaw.
- **It stops for anything tall in its way**, including the cover the person is
  behind, using the obstacle report from [`terrain-agility/`](../terrain-agility/).
- **The operator ends the search** with `python3 tools/pupper found`.

Dodging outranks navigation. `robot/demo_mux.yaml` sets the order: joystick, dodge,
terrain, navigation, Gemini.

## Simulation

`sim/course_sim.py` runs the real mission code in 2D, with random rooms, echoes,
missed calls, IMU drift, and legs that walk slower than commanded.

```bash
python3 sim/course_sim.py --runs 100     # 92 of 100 end in front of the cover
python3 tools/soak_sim.py --runs 500     # with faults injected
```

Pupper covers only about 0.53 of the distance it is told to walk, measured on our
demo floor. If yours differs, change `reckon.forward_factor` in `config/demo.yaml`.

## Files

| Path | What it is |
| --- | --- |
| `start.sh`, `stop.sh` | Start and stop the demo on the Pupper |
| `nav/` | The mission in plain Python: states, headings, the line, dead reckoning |
| `robot/` | ROS 2 nodes, the launch file, and the stand-up, relax, and game scripts |
| `sound-localization/` | Direction finding, usable on its own |
| `tools/pupper` | Runs the demo from a terminal on the Pupper |
| `sim/`, `tests/` | The 2D simulator and the test suite |
| `config/demo.yaml` | Every number |
| `voice-clips/` | Pupper's recorded lines |
| `keyphrase/` | Hears "You found me, Pupper!" Off in the final demo |
| `experiments/` | A standalone help detector and an SRP-PHAT direction finder. Not used in the demo |

Every run on the robot is logged to `data/runs/`.
