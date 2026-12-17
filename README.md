# Help Me, Pupper!

A search-and-rescue robot dog. Pupper hears a call for help, finds the person by
sound alone, steps out of the way of balls thrown at it on the way, and then
keeps them company with a game it plays with its whole body.

**[Project website, with videos](https://yuqinvictoriama.github.io/sar-pupper/)** · Stanford CS 123, Fall 2026

**Team:** Nathan Chan, Victoria Ma, Max Spivakovsky, and Ruikuan Zhu. We built this
together on one Pupper v3, working on the same robot and the same code.

## What it does

| Part | Folder | How it works |
| --- | --- | --- |
| **Sound navigation** | [`sound-navigation/`](sound-navigation/) | Four microphones on Pupper's back. GCC-PHAT measures when a call reaches each one, and a plane-wave fit turns the delays into a direction. Pupper turns, takes a short step, stops, and listens again |
| **Projectile dodging** | [`projectile-dodging/`](projectile-dodging/) | Three cameras see all around. The ball is found by color and shape, tracked in 3D with a Kalman filter, and flown forward to see if it will hit. If so, Pupper steps off its path |
| **Lane Hound** | [`subway-surfers/`](subway-surfers/) | An endless runner that Pupper plays against a person. It reads the screen, times each move, and plays with its body: sidesteps, knee bends, and squats |
| **Obstacle report** | [`terrain-agility/`](terrain-agility/) | Finds obstacles on the floor with the front fisheye camera, so Pupper stops in front of them |
| **Voice** | [`personality/`](personality/) | What Pupper says and when, as recorded lines or through Gemini Live |

Two more pieces work on their own and were not part of the final demo: a
[voice assistant](subway-surfers/README.md#part-1-natural-language-and-interaction) that
controls Pupper through checked tools, and
[echolocation](subway-surfers/README.md#part-3-echolocation), which maps a room from chirps
(tested in simulation).

## Results

| | Simulation | Real robot |
| --- | --- | --- |
| **Dodging** high lobs | 94% from 2–3 m, 87% from 3–4 m | reacted to 93% of throws, dodged 77% |
| **Finding the caller** | stopped in front of the cover in 92 of 100 random rooms | shown in the [demo video](https://yuqinvictoriama.github.io/sar-pupper/) |
| **Lane Hound** moves | no falls: 30 robots, 20 s each of random back-to-back moves | played against a person in the demo |

The dodging and Lane Hound numbers are from the project website. The middle row is
`python3 sim/course_sim.py --runs 100` in `sound-navigation/`.

## Try it without a robot

Python 3.11 or newer.

```bash
git clone https://github.com/ruikuanz/pupper-sar.git && cd pupper-sar
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Play Lane Hound against a simulated Pupper.** Then open http://localhost:8770
and press **Start**. Use the arrow keys, or your webcam.

```bash
(cd subway-surfers && python3 surfer/server.py --sim)
```

**Run simulated rescues and throws:**

```bash
(cd sound-navigation && python3 sim/course_sim.py --runs 20)
(cd projectile-dodging && python3 tools/sim_report.py)
```

[RUNNING.md](RUNNING.md) has the rest: the voice assistant, echolocation, the tests,
and how to run everything on a real Pupper.

## Built on

- [Pupper v3](https://github.com/Nate711/pupperv3-monorepo) and its ROS 2 software
- [Gemini Pupper](https://github.com/sippeyxp/gemini-pupper) by Peng Xu (Google DeepMind), the starting point for the voice assistant
- [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) for the webcam controls, and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) for phrase detection

Thank you to the Fall 2026 CS 123 instructors and teaching assistants.
