# Setting up dodging on a Pupper

How to calibrate the cameras, test without moving, and then arm it. Do this once
per robot, and repeat the calibration when the room or the light changes.

Install the code and read the safety notes in [RUNNING.md](../RUNNING.md) first. All
commands run on the Pupper, from `~/sar-pupper/projectile-dodging`. In every new
terminal, run `source robot/env.sh` first.

**You need** two ELP global-shutter USB cameras covering the rear, the built-in front
fisheye, and neon-green 74 mm foam balls. The camera angles in `config/dodge.yaml`
match our mounts, so check them against yours. `v4l2-ctl` must be installed
(`sudo apt install v4l-utils`).

Dodging always starts as a **dry run**: it reports the dodge it would make and does not
move until you arm it.

## 1. Find the cameras

The calibration tools and the dodge node cannot use the cameras at the same time, so
start without dodging. Hold Pupper up for homing.

```bash
bash robot/start.sh --no-dodge
source robot/env.sh
python3 tools/find_cameras.py              # lists each camera, and says why one fails
python3 tools/find_cameras.py --assign     # cover the robot's LEFT rear camera when asked
```

Cameras are told apart by USB socket. Run `--assign` again if a plug moves.

If one camera drops out when both run, the Pi may be capping USB power. Add
`usb_max_current_enable=1` to `/boot/firmware/config.txt` and reboot.

## 2. Calibrate

Use the room and the light you will throw in. The order matters, because each step
depends on the one before.

**Exposure and white balance.** Expect "picture averages 80-100 of 255" and little or
no color cast. If it says the room is too dark, add light.

```bash
python3 tools/tune_exposure.py all
```

**Fisheye rim**, once per robot:

```bash
python3 tools/fit_image_circle.py fisheye --write
```

**Color, then size**, for each of `elp_left`, `elp_right`, and `fisheye`:

```bash
python3 tools/calibrate_color.py elp_left
python3 tools/calibrate_color.py elp_left --distance 0.5 1 1.5 2
```

- *Color:* keep every ball out of view until asked. Then move one around, 0.5–1.5 m from that
  camera, for ten seconds. Hold it from below by your fingertips, so the camera sees ball and
  not hand. The ball should be found in at least 90% of the pictures, and the empty room
  should show nothing ball-colored.
- *Size:* hold the ball still at each distance in meters, measured from that lens to the
  middle of the ball.

**Check each camera.** Open `http://$PUPPER:8090`:

```bash
python3 tools/view.py elp_left
```

The ball should get a red box and nothing else should. Its range should be within 10% of a
tape measure. Bearings are 0° straight ahead, +90° to the robot's left, and ±180° behind.
`--mask` shows which pixels count as ball.

**Timing**, optional. Rap on the head beside the cameras five times, with Pupper standing:

```bash
python3 tools/measure_latency.py elp_left --write
```

Skip `tools/calibrate_camera.py` for the rear cameras unless the checkerboard reaches the
very edge of the picture. A partial run made ours worse, and the ideal lens model was
close enough.

## 3. Throw in a dry run

```bash
bash robot/stop.sh
bash robot/start.sh                  # hold Pupper for homing
source robot/env.sh
python3 tools/check_setup.py         # every line should say OK, once Pupper is standing
bash robot/walk.sh                   # PUPPER STANDS UP
bash robot/watch.sh                  # live state, frame rates, and events
```

Look for about 20 pictures a second or more from each camera, a lag under 50 ms, and no
`EVENT` while the room is still. Then throw. Each ball that would have hit should print a
`"dodge"` event with `"dry_run": true`.

## 4. Measure how Pupper takes a burst

**Pupper moves.** Each run waits for you to type `go`, then moves it for half a second.

```bash
python3 tools/step_response.py --vy 0.5
python3 tools/step_response.py --vx 0.45
python3 tools/step_response.py --vx -0.8
```

Stop if it stumbles or tilts past about 35°. If its feet slip, use a rug or a mat before you
change any number. If it reacts later than the configured 0.12 s, the tool says what to set.

Keep `escape.vx_forward` below 0.5. From there up the walking policy changes to a faster gait,
which tipped Pupper about twice as much in MuJoCo and was no quicker over the first half second.

## 5. Arm it

Clear the floor for 1.5 m around Pupper and have someone at the e-stop.

```bash
bash robot/watch.sh arm
bash robot/watch.sh disarm
```

### How to throw

- Underhand lobs from at least 2 m, one ball at a time, 3 seconds apart. Closer or harder
  throws arrive before Pupper can move.
- **From the front and back, throw high**, above head height, from 2.5–3 m. Pupper can only
  sidestep these, so it needs the longer flight.
- **From the sides**, shoulder to head height from 2 m is enough.
- Start with the sides and work around to the front, which is the hardest.
- Keep spare balls out of the cameras' view.

In simulation, at the camera rates we measured on the robot, 24 throws per cell:

| Ball comes from | High lob, 2–3 m | High lob, 3–4 m | Shoulder-height lob, 2–3.5 m |
| --- | --- | --- | --- |
| Straight ahead | 96% | 83% | 42% |
| Front diagonals (±30°) | 92% | 67% | 48% |
| Front quarters (±60°) | 92% | 77% | 42% |
| Sides (±90°) | 96% | 96% | 75% |
| Rear quarters (±120°) | 94% | 94% | 38% |
| Rear diagonals (±150°) | 96% | 96% | 46% |
| Straight behind | 100% | 100% | 83% |
| **All directions** | **94%** | **87%** | **52%** |

## Look at the throws

`robot/start.sh` also starts **Pupper Dodging View** at `http://$PUPPER:8077`. It has every dodge
and near miss, with each camera's pictures, what Pupper detected, and where the time went.
Press **Keep the last 3 s** after a throw that Pupper ignored, and mark each throw *dodged* or
*hit*, since Pupper cannot tell.

A throw takes 30–60 MB in `data/throws/`. To look at them on a laptop, copy that folder over and run
`python3 tools/dodging_view.py --no-ros --dir throws`.

To tune without throwing again, record once, change a number in `config/dodge.yaml`, and replay:

```bash
python3 tools/record.py --seconds 30 --name lobs-01
python3 tools/replay.py data/recordings/lobs-01
```

## If something goes wrong

| What you see | What to do |
| --- | --- |
| Tools find no topics or no IMU | `source robot/env.sh` |
| A camera is "in use" | `bash robot/stop.sh && bash robot/start.sh --no-dodge` |
| A camera shows `---` in `watch.sh` | `bash robot/stop.sh`, then `python3 tools/find_cameras.py` |
| Picture nearly black, or tinted yellow or blue | `tune_exposure.py` for that camera, then color and size again |
| The ball is in view but not tracked | `view.py <camera> --mask`. If the ball is not white, calibrate again or add light |
| Something else is taken for the ball | Take it out of view, or redo the color step |
| Range is wrong | Redo the size step with a tape measure |
| Under 15 pictures a second | Something else is using the Pi: `sudo systemctl stop llm-agent`, or start with `--no-view` |
| `CANNOT DODGE: no walking controller active` | Pupper is relaxed or fell: `bash robot/walk.sh` |
| Reacts too late | Open the throw in Pupper Dodging View. Throw higher or from further back |
| Reacts in time but does not get clear | Raise `escape.accel_lag_s` by 0.05 |
| Steps the wrong way | Left and right are swapped: `find_cameras.py --assign` |
| Cannot stand, or the legs are uneven | Homing went wrong: `python3 robot/homing_report.py`, then start again holding Pupper clear of the floor |

Log: `/tmp/sar-dodge/robot.log`.
