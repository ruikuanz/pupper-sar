# Standalone sound experiments

The phrase detector and the SRP-PHAT localizer below are independent experiments. Neither is connected to navigation, and the SRP test localizes sounds without checking their words.

## Help phrase detection

`help_detector.py` reuses `keyphrase.PhraseSpotter`, its level control, and its WAV/live capture helpers. It runs the existing local English sherpa-onnx model with a temporary keyword file. The default target is **Help**. It does not change the arrival-phrase config, publish ROS messages, send robot commands, or gate localization/navigation. Gemini is not involved.

## Install and run on Pupper

From `~/sar-pupper/sound-navigation`, create a separate environment and fetch the existing model once:

```bash
python3 -m venv --system-site-packages .venv-help
.venv-help/bin/python -m pip install -r experiments/help-requirements.txt
bash tools/get_keyword_model.sh
.venv-help/bin/python experiments/help_detector.py --list
.venv-help/bin/python experiments/help_detector.py --live --device pulse --channels 4
```

The four-channel option decodes four streams and costs more CPU than `--channels 1`. Start with one channel if the Pi is busy. With `pulse`, verify that the system default source is actually the receiver and that its channels remain independent. A reported hit's channel is whichever decoder fired first; it is **not a source bearing or a reliable closest-person indicator**.

On a Mac, from this folder's parent, `sound-navigation/`:

```bash
python3 -m pip install -r experiments/help-requirements.txt
bash tools/get_keyword_model.sh
python3 experiments/help_detector.py --list
python3 experiments/help_detector.py --live --device "Wireless Mic Rx" --channels 4
```

Use the receiver name/index from `--list`; the Mac's name can differ from the Pi's. Model files are reused from `models/`, or selected with `--model-dir` / `PUPPER_KWS_MODEL`.

## Other phrases and recordings

Each `--phrase` adds a target. Supplying any replaces the default HELP list:

```bash
.venv-help/bin/python experiments/help_detector.py --live --device pulse \
  --phrase "help" --phrase "help me" --phrase "come here"

.venv-help/bin/python experiments/help_detector.py --wav help.wav ordinary_speech.wav
```

WAVs must be 16-bit PCM; all recorded channels are decoded. Each file starts a fresh detector and gets a second of trailing silence so a word at EOF can complete. Exit code 0 means processing completed, including recordings with no hits; it is not an accuracy assertion.

Detections are JSON lines on stdout; levels and setup messages go to stderr:

```json
{"event": "phrase_detected", "phrase": "HELP", "channel": 2, "audio_time_s": 1.8, "source": "live"}
```

Channels in this experiment are numbered from 1. `audio_time_s` is the detector's elapsed processed-audio time when it fired, not the exact start of the word, a wall-clock timestamp, or a localization synchronization timestamp. The shared capture helper may drop blocks if decoding falls behind. Use a shared capture stream and sample indices when eventually associating detections with directions.

`--seconds 30` bounds live listening, including waiting for audio. `--cooldown 2` merges repeated hits across channels for two seconds of processed audio. It also suppresses different target phrases in that period. Overlapping targets such as HELP and HELP ME can fire on the shorter phrase first; no longest-phrase preference is guaranteed.

## Check accuracy before integration

Say Help ten times, with three seconds of quiet between attempts. Then play ordinary speech and robot announcements that do not include Help, and compare false hits with misses. Also try recordings of quieter speech, shouting, fan/motor noise, and multiple speakers. Speech that actually includes Help, such as an announcement saying “call for help,” may legitimately trigger this detector; it does not infer an emergency or who spoke.

The starting values `--boost 1.5 --threshold 0.2` are tuning defaults, not measured performance. If it misses clear speech, check input levels and channel routing, then try `--threshold 0.1`. If it fires on similar sounds, raise the threshold or lower the boost. See the [sherpa keyword documentation](https://k2-fsa.github.io/sherpa/onnx/kws/index.html) for these settings. A short word is easy to confuse with similar sounds, so keep negative recordings as well as successful examples.

Initial local smoke check with sherpa-onnx 2.0.3: the existing synthetic `tests/audio/no_help.wav` produced one HELP detection; `no_chatter.wav`, `no_noise.wav`, and `yes_clean_1.wav` produced none. The filenames describe the old arrival-phrase test: `no_help.wav` is a positive example for this new experiment. These four files demonstrate that the model and custom keyword path run; they do not establish real-room accuracy. The six unit checks in `tests/test_help_detector.py` cover phrase encoding, invalid settings, shared audio forwarding, and JSON/channel conventions.

## Improving localization beyond plane waves

Two assumptions are separate: microphones lying on a plane, and the incoming wavefront being flat. A planar microphone rectangle can still use a spherical-wave model for a nearby or elevated source. If the mics themselves are mounted at different heights, measure and supply their actual 3D positions too.

The exact candidate delay for a source position `s` and pair `(i, j)` is:

```text
delay_ij(s) = sample_rate / 343 * (norm(s - mic_j) - norm(s - mic_i))
```

`localize_srp.py` now implements a separate **near-field SRP-PHAT** test with the confirmed same-height 120 × 234 mm microphone rectangle. It retains each pair's GCC-PHAT correlation curve, scores candidate 3D source positions at their predicted delays, and combines all six microphone pairs. It searches plausible heights and horizontal ranges as well as bearing. This evaluates the six correlations jointly instead of fixing three peaks independently and discarding them for failing planar closure. See [this SRP-PHAT analysis](https://arxiv.org/abs/2402.06586), which describes evaluating pairwise GCC functions without a far-field or fixed-array-topology assumption.

Before comparing estimators, save real four-channel recordings at known locations and verify channel mapping and fixed timing offsets. Apply the physical lag bound for each pair, rather than the current common diagonal bound, and assess competing peaks. Check whether relative offsets remain stable over time and reconnection; a spherical model cannot remove changing wireless offsets, duplicated channels, or strong echoes by itself.

The existing `localize_angle.py` and navigation settings remain unchanged in this experiment. A spherical fit can improve model mismatch, but it does not establish dependable distance from this small array. Pairwise measurements share channels and are not six independent range constraints.

## Run the SRP test

It needs only NumPy and sounddevice, which are already used by the original angle test. It reuses `keyphrase.audio.mic_blocks` for live capture, its WAV reader for playback, and the existing device-selection helper. It does not load the speech model.

On Pupper, from `~/sar-pupper/sound-navigation`:

```bash
python3 experiments/localize_srp.py --live --device pulse --debug
```

On a Mac, from `sound-navigation/`:

```bash
python3 experiments/localize_srp.py \
  --live --device "Wireless Mic Rx" --debug
```

Use `--list` instead of `--live` to list devices if the name differs. Stop a separately running angle test first if it holds the raw receiver exclusively. Channel order remains CH1 front-left, CH2 front-right, CH3 rear-left, CH4 rear-right.

Start with the mics stationary and speak from front, right, back, and left, about 1 m away. Bearing is **0° front, +90° right, ±180° back, −90° left**. Unlike the original event-triggered angle script, this experiment updates on every above-threshold frame, including continuous speech. Default analysis frames and hops are 0.25 seconds. Use `--threshold 0.005` if your voice does not trigger it; reducing the threshold can admit more noise.

Example output format (illustrative values):

```text
audio=1.00s | RMS=0.0250 | bearing=+46.0° | score=0.890 | gap=0.230 | pairs=6/6 | rival=+26.0° | candidate range=1m height=0.5m | ok
```

`score` is the average correlation support at the best candidate, after each pair's correlation is normalized to its largest absolute value inside that pair's physical lag limit. `gap` is the fractional score advantage over the best competing bearing at least 20° away. These are diagnostics, not calibrated probabilities. A small gap labels the output `ambiguous` and prints `bearing=uncertain (best …)`. A weak score gives `low_score`. Defaults `--min-score 0.2 --min-gap 0.05` are experimental and need tuning against real recordings. A reported `ok` is not proof of a correct direction.

`pairs` counts pairs whose support at the selected candidate reaches 0.6 of the normalized pair peak; it is informational. `--debug` also prints the six independent pair-peak delays alongside the six delays predicted by the best spherical candidate. Positive delay means the second channel in that listed pair heard the sound later. Each pair uses its own physical lag bound.

Candidate horizontal ranges default to 0.3–8 m and source heights to 0–1.5 m **above the microphone plane**, not above the floor. Height and range are nuisance search parameters for getting the bearing; don't use them as reliable robot travel distances. A planar array cannot distinguish a source above it from the matching source below it. To change or constrain the search:

```bash
python3 experiments/localize_srp.py --live --device pulse \
  --ranges 0.3,0.5,0.75,1,1.5,2,3,5,8 --heights 0,0.25,0.5,0.75,1,1.5
```

For comparison and debugging, record a 15 second sample while remaining at one known position, then replay it:

```bash
python3 experiments/localize_srp.py --live --device pulse --seconds 15 --record front_1m.wav
python3 experiments/localize_srp.py --wav front_1m.wav --debug --profile-csv /tmp/srp-profile.csv
```

Use different filenames for other positions and note mouth height relative to the mics. The CSV contains the latest above-threshold frame's bearing-score curve, maximized over ranges/heights; it can be plotted to see competing peaks. Live recording saves the four blocks delivered by the shared capture helper as 16-bit PCM. That helper can drop blocks when processing falls behind; audio times refer to processed samples, not guaranteed wall time. Keep the search/frame rate modest on the Pi. `--record` and `--profile-csv` overwrite their chosen files.

Seven synthetic unit tests cover all quadrants and wraparound, elevated/nearby sources, a nonzero planar-closure residual, all six physical pair bounds, ambiguous score profiles, silence, and invalid inputs. These establish implementation behavior, not performance with the DJI receiver's timing or the real room.
