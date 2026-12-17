# Your own sounds

Lane Hound makes all its sounds itself (`game/js/sound.js`): an original
background loop, and a sound for each move, coin and crash. Any of them can be
replaced by a sound file of your own.

1. Put the file in this folder (MP3, WAV or OGG).
2. Write its file name next to the sound it replaces in `sounds.json`, for
   example `"music": "theme.mp3"` or `"jump": "boing.wav"`.
3. Reload the page.

| Name | When it plays |
| --- | --- |
| `music` | from the countdown to the end of the run, looped |
| `left`, `right` | a lane change, by either player |
| `jump`, `squat` | a jump or a squat, by either player |
| `bolt` | a coin (bolt) picked up |
| `crash` | a crash |
| `countdown`, `go` | each of 3, 2, 1, and the start |
| `over` | both runs are over |

Leave a name empty (`""`) to keep the built-in sound. The human's sounds come
from the left speaker and Pupper's from the right. The **Sound** box (key
`M`) switches all of it off.

Use only files you have the right to use. This repository ships none, and
nothing here downloads any.
