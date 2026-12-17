# Keyphrase: "You found me, Pupper!"

A small offline speech model that listens for the survivor saying **"You found me, Pupper!"**,
so that the phrase can end the search.

**It is off in the final demo**, where the operator ends the search instead. It was tested only
with synthetic voices, never with real microphones or a real person.

## How it works

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)'s keyword spotter (3.3 million parameters)
  listens all the time and fires when the sounds match a phrase in `config/keyword.yaml`. The
  phrases are plain text, so nothing is trained.
- "Pupper" is not a dictionary word. The list holds what the model tends to hear instead:
  *Pupper, Pepper, Puppy, Papa*.
- Quiet audio is brought up to a steady level first.
- There is one detector per microphone channel. Hits within 2 seconds count once.

## Use it

From `sound-navigation/`:

```bash
pip install sherpa-onnx sounddevice numpy pyyaml
bash tools/get_keyword_model.sh                                   # 18 MB, into models/
python3 -m pytest tests/test_keyphrase.py -q
python3 tools/keyword_test.py --wav tests/audio/yes_clean_1.wav   # should print one hit
python3 tools/keyword_test.py --live                              # with a level meter
python3 robot/keyword_node.py                                     # on the robot, publishes /keyword/detected
```

`python3 tools/keyword_test.py --list` shows the microphones. Set yours in `config/keyword.yaml`.

| Problem | Change in `config/keyword.yaml` |
| --- | --- |
| People have to repeat it | `boost` toward 4.0, `threshold` toward 0.04 |
| It fires on something else | `threshold` toward 0.25, `boost` toward 1.5 |

To change the phrase, edit `PHRASE` in `nav/events.py` and the phrases in `config/keyword.yaml`, then
run `tools/make_keywords.py` and `tools/make_test_audio.py`.

## Measured

On 40 synthetic voices (`tools/make_test_audio.py --measure`):

| Condition | Heard |
| --- | --- |
| Clean | 39 of 40 |
| Hiss 15 dB below the voice | 38 of 40 |
| Hiss 10 dB below the voice | 30 of 40 |
| Hiss 5 dB below the voice | 15 of 40 |
| Room echo, 0.3 s | 37 of 40 |
| Room echo, 0.6 s | 9 of 40 |
| A pause after "me" | 33 of 40 |

On other sentences it fired 2 times in 450, both on "You found my puppy."
