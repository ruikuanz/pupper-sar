# Obstacle report

Pupper sees obstacles on the floor with its front fisheye camera and publishes them
(`/terrain/obstacles`, `/terrain/scan`, `/terrain/state`). This is how it stops in
front of the survivor's cover. In the final demo it only reports and never steers.

The code can also steer around obstacles (`avoid` mode). That works in simulation, was
not verified on the robot, and is not used in the demo.

---

## 1. What is in this folder

```
terrain/      the method, pure Python (no ROS): lens model, floor color, scan, obstacle gauge
              (used for camera calibration), steering, state machine
robot/        terrain_node.py (the ROS node) and its launch files
tools/        floor learning, camera calibration, frame recording
config/       terrain.yaml (every parameter), floor_model.json (learned on the robot)
sim/          a fisheye renderer (used by the tests) and a 2D course with obstacles
tests/        pytest suite (runs on a laptop)
```

---

## 2. On the robot

The Pi needs only what the course installed (ROS 2 Jazzy, the pupperv3 monorepo, OpenCV,
NumPy, PyYAML). Nothing is compiled.

```bash
source /opt/ros/jazzy/setup.bash
source ~/pupperv3-monorepo/ros2_ws/install/local_setup.bash
export ROS_LOCALHOST_ONLY=1
cd ~/sar-pupper/terrain-agility
```

The demo starts terrain agility for you (`sound-navigation/robot/start_demo.sh`). To run it on
its own for testing, `ros2 launch robot/standalone.launch.py` starts the course stack, the
joystick through the mux, the camera's fixed white balance and this node.

**The mux.** `/terrain_cmd_vel` must sit below the joystick and the dodge reflex and above
every driver (`robot/terrain_mux.yaml`; the demo uses `sound-navigation/robot/demo_mux.yaml`).

---

## 3. Calibrate (once per room and lighting)

Pupper **standing** under its walking controller, on the floor you will run on.

1. **Floor.** Nothing but floor for 1 m ahead and to the sides:
   `python3 tools/learn_colors.py floor` (then `floor --add` facing other patches if the floor
   varies). Expect "85 % or more of the view reads as floor".
2. **Check.** With an obstacle ahead, `python3 tools/learn_colors.py check` prints what the
   scan sees and writes `look.jpg` (camera view on top, classes below: floor grey, obstacles
   red). Red on bare floor: another `floor --add` there. Pupper's own chin must be below the
   magenta line; if not, lower `camera.near_depression_deg`.
3. **Camera position** (optional but makes ranges right). With a flat board of known
   thickness and a visible raw edge, at three ruler distances from the front of the front feet:
   ```bash
   python3 tools/calibrate_camera.py clear
   python3 tools/calibrate_camera.py add 0.25
   python3 tools/calibrate_camera.py add 0.35
   python3 tools/calibrate_camera.py add 0.50
   python3 tools/calibrate_camera.py solve --box-height 0.015 --box-depth 0.38 --write
   ```
   For this Pupper expect a camera height near 160 to 170 mm and a pitch near −11°.

Restart the launch after editing `terrain.yaml`. Each tool explains itself with `-h`; the
camera tools take `--frames <folder>` to work from frames saved by `tools/record_frames.py`.

---

## 4. How it behaves

- **Clear floor:** publishes nothing. Whoever is driving drives.
- **Something in the lane within 1.2 m:** takes over, steers along the tangent past the nearer
  end (walking and turning together), returns to the driver's heading, lets go. Simulated
  detours are 0 to 4 % longer than the shortest clear path, never closer than 0.23 m.
- **Boxed in, robot tilted, or no way round within 6 s:** stands still and reports `HOLD`,
  retries every 2 s. **Camera frames stop while going around:** stands still.
- **Driver stops asking for motion, or a dodge moves the robot:** lets go.

Modes (`/terrain/mode`, `std_msgs/String`): `avoid` walks around (`full` means the same),
`report` only looks and never steers, `off` switches it off. Also
`/terrain/enable` (`Bool`) and `/terrain/reset` (`Empty`).

---

## 5. Topics

| Topic | Type | Dir | |
|---|---|---|---|
| `/terrain_cmd_vel` | `Twist` | out | into `cmd_vel_mux`; only while going around |
| `/terrain/state` | `String` (JSON) | out | `state`: `CRUISE, AVOID, HOLD, REPORT, DISABLED`; `mode`; `reason`; `kind: go_around` while avoiding |
| `/terrain/event` | `String` | out | what it is doing, in words |
| `/terrain/obstacles` | `String` (JSON) | out | obstacles in view: bearing, range, width, `height` (the most it could be), `min_height`, `extent`, `tall`, `is_box` (may be low) |
| `/terrain/scan` | `String` (JSON) | out | range to the nearest obstacle every 5° (free space) |
| `/terrain/debug/compressed` | `CompressedImage` | out | the classified view, rendered only while subscribed |
| `/terrain/enable`, `/terrain/reset`, `/terrain/mode` | `Bool`, `Empty`, `String` | in | |
| `/dodge/event` | `String` | in | a dodge drops the remembered map |
| intent topics (`fsm.intent_topics`) | `Twist` | in | the drivers' own commands: where the robot was going |

---

## 6. Troubleshooting

| Symptom | Do |
|---|---|
| Walks into / stops for things that are not there | `learn_colors.py check`, then `floor --add` on the patch that reads red |
| Steers but the robot does not follow | mux order: `ros2 topic echo /cmd_vel_mux/active_source` |
| Swings too wide or cuts too close | `steer.speed_scale`, then `steer.clearance` |

---

## 7. Working on it off the robot

```bash
pip install numpy opencv-python pyyaml pytest
python3 -m pytest tests -q          # about 30 s
python3 sim/avoid_sim.py            # a 2D course, going around obstacles
```
