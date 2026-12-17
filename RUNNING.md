# Running it

- [On a laptop, no robot](#on-a-laptop-no-robot)
- [On a Pupper: setup](#on-a-pupper-setup)
- [The full demo](#the-full-demo)
- [Each part on its own](#each-part-on-its-own)
- [If something goes wrong](#if-something-goes-wrong)

## On a laptop, no robot

Set up once, as in the [README](README.md#try-it-without-a-robot). Run these from the
top of the repository.

| What | Command | Then open |
| --- | --- | --- |
| Lane Hound against a simulated Pupper | `(cd subway-surfers && python3 surfer/server.py --sim)` | http://localhost:8770 |
| Echolocation in a simulated room | `(cd subway-surfers && python3 echo/server.py --sim --ears two)` | http://localhost:8771 |
| The voice assistant, nothing moves | see below | http://localhost:8000 |
| A whole rescue in 2D, 20 random rooms | `(cd sound-navigation && python3 sim/course_sim.py --runs 20)` | |
| Throws from every direction | `(cd projectile-dodging && python3 tools/sim_report.py)` | |

The voice assistant needs Node and a [Gemini API key](https://aistudio.google.com/apikey),
which you paste into its **Settings**:

```bash
cd subway-surfers/gemini/web && npm ci && npm run build && cd ../..
python3 gemini/server.py --sim
```

Tests:

```bash
(cd sound-navigation && python3 -m pytest tests -q)
(cd projectile-dodging && python3 -m unittest discover -s tests)
(cd terrain-agility && python3 -m pytest tests -q)
python3 -m pytest sound-nav-demo/tests -q
(cd subway-surfers && for t in test test_pupper test_echo test_real test_assistant; do python3 tests/$t.py; done)
```

`subway-surfers/sim/` runs Lane Hound's moves in MuJoCo. It also needs `pip install mujoco`
the Pupper v3 model from `pupperv3-monorepo`, and the walking policy
(`default_policy.json`), which you copy from a Pupper. `sim/pupper_sim.py` says where they go.

## On a Pupper: setup

You need:

- A **Pupper v3** with ROS 2 Jazzy and
  [pupperv3-monorepo](https://github.com/Nate711/pupperv3-monorepo) in `~/pupperv3-monorepo`.
- **`~/gemini_pupper`**, the CS 123 lab's Gemini Pupper code. The full demo uses its walking
  controller (`gemini_walk`) and robot server. Without it, stand up with
  `PUPPER_WALKER=neural_controller_default bash robot/stand_up.sh`. Lane Hound does not need it.
- For Lane Hound's knee bends, **`~/pupper_gait_deploy`**, the source of Pupper's walking controller. Run
  `bash subway-surfers/pupper/controller/install_pose_offset.sh` once to patch it. Without the patch, Pupper
  uses jump and squat tables instead.
- For **sound**: a DJI Mic 3 receiver in **Q (quadraphonic)** mode on the Pupper's USB, and four
  transmitters on its back at the corners of a 120 × 234 mm rectangle: TX1 front-left,
  TX2 front-right, TX3 back-left, TX4 back-right.
- For **dodging**: two ELP global-shutter USB cameras covering the rear, plus the built-in front
  fisheye, and neon-green 74 mm foam balls.

The scripts expect the code at `~/sar-pupper`. On the Pupper:

```bash
git clone https://github.com/ruikuanz/pupper-sar.git ~/sar-pupper
```

In every laptop terminal (`hostname -I` on the Pupper prints its address):

```bash
export PUPPER=<your Pupper's address>
ssh pi@$PUPPER
```

`play_game.sh` uses the SSH key `~/.ssh/id_ed25519_pupper`; set `PUPPER_SSH_KEY` to use another.

**Calibrate before dodging in a new room or new light:**
[`projectile-dodging/SETUP.md`](projectile-dodging/SETUP.md). The files in `config/calib/` are for our
robot and our demo room. Floor colors for the obstacle report:
[`terrain-agility/README.md`](terrain-agility/README.md).

### Safety

- **Homing.** Every start drives each leg to its end stops. Hold Pupper off the floor by its body,
  no leg touching anything, from the line `HOMING:` until the homing times are printed. That can
  take a minute or more.
- **The e-stop.** The demo leaves no USB socket for a gamepad. Keep one terminal on the Pupper with
  `bash robot/relax.sh --now` typed but not sent, and use it for nothing else. Press Return and
  every leg lets go: Pupper drops to the floor. It takes a few seconds to act. Type it again
  after each use.
- **If SSH drops, nothing on the laptop can stop Pupper.** Decide beforehand who will hold it still.
- **Standing up:** clear floor for 1.5 m around it, nobody touching it. Never lift a standing Pupper.
- **Motion is off at every start** until you run `motion on`. Turn it off again after each run.
- **Run one robot stack at a time.** The demo, dodging, and the game each start their own.
- **Battery:** above 16.5 V. Below that the motors cannot keep up, and Pupper may not stand.

## The full demo

A survivor sits behind a sheet of cardboard (at least 1.2 m wide and 0.8 m tall) about 6 m away.
Pupper has to find them.

All commands run on the Pupper in `~/sar-pupper/sound-navigation`, except the game. Use four
terminals: the e-stop, one to start and stop, one for commands, one for the live view.

1. **Start** (1 to 4 minutes). **Hold Pupper for homing.** Leave out `--dodge` if nobody will throw.
   ```bash
   bash start.sh --dodge --no-view
   ```
2. **Live view**, in its own terminal:
   ```bash
   python3 tools/pupper watch
   ```
3. **E-stop**, in its own terminal. Type it, do not press Return:
   ```bash
   bash robot/relax.sh --now
   ```
4. **Stand up.** Put Pupper on the start mark first.
   ```bash
   bash robot/stand_up.sh
   ```
5. **Search.** The room must be silent, because any voice is a direction to the microphones. The
   survivor calls "Help!" every 5 seconds, after Pupper stops talking.
   ```bash
   python3 tools/pupper motion on
   python3 tools/pupper start
   ```
6. **Throws.** Wait for `OK: dodging ARMED` before anyone throws. Underhand lobs from at least 2 m,
   one ball at a time, 3 seconds apart.
   ```bash
   python3 tools/pupper dodge arm
   python3 tools/pupper dodge disarm
   ```
7. **Found.** Once Pupper has stopped in front of the cardboard:
   ```bash
   python3 tools/pupper found
   python3 tools/pupper end
   python3 tools/pupper motion off
   ```
8. **Stop.** Pupper lies down.
   ```bash
   bash stop.sh
   ```
9. **Play Lane Hound.** On the laptop, from the top of the repository. **Hold Pupper for homing
   again**, set it down facing the laptop with 0.5 m clear on each side, and press **Start** on the page.
   ```bash
   sound-navigation/tools/play_game.sh $PUPPER
   sound-navigation/tools/play_game.sh $PUPPER --stop
   ```

`python3 tools/pupper --help` lists every command. `pause` and `resume` hold a run, and `bearing 30`
stands in for the microphones (degrees, left is positive).

## Each part on its own

**Sound navigation**, no dodging and no game: the steps above with `bash start.sh --no-game`, skipping
the throws. Add `--no-sound` to try it without microphones.

**Following a sound**, a smaller demo: [`sound-nav-demo/README.md`](sound-nav-demo/README.md).

**Dodging**, in `~/sar-pupper/projectile-dodging`. It starts as a dry run: it reports hits but does not move.

```bash
bash robot/start.sh               # hold Pupper for homing
source robot/env.sh               # in every new terminal
python3 tools/check_setup.py      # every line should say OK
bash robot/walk.sh                # PUPPER STANDS UP
bash robot/watch.sh arm           # a predicted hit now moves Pupper; "disarm" goes back
bash robot/walk.sh relax
bash robot/stop.sh
```

Recorded throws are at `http://$PUPPER:8077`.

**Lane Hound**, in `~/sar-pupper/subway-surfers`:

```bash
bash surfer/start.sh              # hold Pupper for homing
bash surfer/stop.sh               # Pupper lies down
```

On the laptop, run `ssh -N -L 8770:localhost:8770 pi@$PUPPER`, open http://localhost:8770, and press
**Start**. It must be `localhost`, or the browser will not allow the webcam.

**The voice assistant and echolocation:**
[`subway-surfers/README.md`](subway-surfers/README.md#on-the-robot).

## If something goes wrong

| What you see | What to do |
| --- | --- |
| "A robot stack is already running" | `bash stop.sh` for whichever part is up, then start again |
| `NO DJI RECEIVER` | Plug it in, in Q mode with the transmitters on, and check `arecord -l`. Restart |
| No bearings | One transmitter may be silent: `python3 sound-localization/test_channels.py --device pulse --transmitters 4`. Too quiet: lower `dji.threshold` in `config/demo.yaml` |
| Pupper turns the wrong way | Microphone channels swapped. Clap on each side and compare with `ros2 topic echo /sound/bearing` (there, right is positive) |
| `gemini_walk: NOT LOADED` | `bash robot/legs.sh load` |
| Stand up says OK, but Pupper stays down | Battery or homing: `python3 ../projectile-dodging/robot/homing_report.py --log /tmp/sar-demo/robot.log` |
| Pupper fell, or is limp but "ACTIVE" | `bash robot/stand_up.sh --again`, then `python3 tools/pupper resume` |
| `start` does nothing: "preflight failed" | The live view's `systems` line names what is missing |
| `dodge arm` says anything but `ARMED` | Nobody throws. The message says why |
| Pupper stops for something that is not the cardboard | Move it. Pupper walks on once the way is clear |
| Pupper does not stop at the cardboard | **E-stop.** Then check for `terrain agility ready` in the log |
| Dodging is slow (under 15 pictures a second) | `sudo systemctl stop llm-agent`, and start with `--no-view` |
| Pupper is silent | `python3 ~/sar-pupper/personality/doctor.py` checks each link |

Logs: `/tmp/sar-demo/` (demo), `/tmp/sar-dodge/` (dodging), `/tmp/lane-hound/` (game).
