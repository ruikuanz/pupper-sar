# Playing the real Subway Surfers (experimental)

Lane Hound is a game we wrote so that Pupper could read it. This folder goes the other
way: the game is Subway Surfers itself, unchanged, and Pupper has to cope with it.

**It works end to end, but Pupper does not play well yet.** Everything here was tested
with the simulated Pupper, not on the robot, and it was not part of the final demo.

Nothing of the game is copied into this repository. `play.py` opens the publisher's own
page in two Chrome windows, a person's on the left and Pupper's on the right. It sends
Pupper's picture to the server and turns Pupper's moves into key presses.

## Run it

```bash
pip install -r requirements.txt -r real/requirements.txt     # from subway-surfers/
python3 surfer/server.py --sim --game real
python3 real/play.py                                         # in another terminal
```

1. The first time, play the tutorial in each window with the arrow keys.
2. Press **Let Pupper play**, then **Start both runs**. Play with the arrow keys or your webcam.

On the robot, start `surfer/start.sh --game real` and open the usual tunnel to port 8770.
`--no-pupper` runs the two games alone, and `--speed` changes the slow motion.

**Slow motion.** Pupper needs 0.8 s to sidestep, and the game's runner needs 0.3 s. So
`clock.js` slows the clock that the game's page reads, to 0.35 of normal by default. Both
windows slow down equally, so the race stays fair.

## How Pupper reads it

**Color rules** (`surfer/real_perception.py`). Find the striped boards by their red, and follow
the open track up each lane. The game changes cities every few weeks, with new colors,
which breaks this within seconds.

**Learning from a person** (`surfer/real_learned.py`). Record someone playing, then train three
small CNNs on pairs of frames and average them. Each predicts which key the person would
press. Pupper runs the result with NumPy alone.

```bash
python3 real/play.py --no-pupper                  # press "Record my play" and play
pip install -r real/requirements-train.txt
python3 real/train.py                             # writes real/model.npz
python3 real/evaluate.py                          # plays ten runs and reports how long each lasts
python3 surfer/server.py --sim --game real --model real/model.npz
```

The recordings and the trained model are not in the repository, because they are made from
pictures of the game.

## Results

Median game seconds survived at 0.35 speed. The models learned from 37 recorded runs (34 game
minutes, 1,300 key presses):

| Player | Median | Notes |
| --- | --- | --- |
| Color rules | 2.1 | 10 runs, best 6.6, at full speed |
| Model on the whole picture | 4.6 | |
| Model on a crop of the track | 5.4 | |
| Same, with run starts weighted 5× | 8.1 | one run of 113 s |
| Same, three networks averaged | 13.2, then 6.3 the next day | 14 and 20 runs |

- **Runs vary a lot.** The same model scored 13.2 one day and 6.3 the next, so only trust a
  difference that repeats over 20 or more runs.
- **A model only knows the city it was trained on.** In a new one the same model lasted a median
  of 1.0 second.
- **It is short of examples.** Most runs end in the first five seconds, on obstacles it has seen
  only a few times.

## Good to know

- The publisher's terms of use apply, and they are yours to read. The page is left as it is,
  ads included.
- Do not submit slowed-down scores anywhere that scores are compared.
