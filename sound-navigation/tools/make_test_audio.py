#!/usr/bin/env python3
"""Make the synthetic `yes_*` recordings in tests/audio, and measure the detector on many voices.

    python3 tools/make_test_audio.py --voice VOICE.onnx            # rewrite tests/audio/yes_*.wav
    python3 tools/make_test_audio.py --voice VOICE.onnx --measure  # print the tables in keyphrase/README.md

Laptop only. Needs `pip install piper-tts scipy sherpa-onnx numpy pyyaml`, the keyword model
(tools/get_keyword_model.sh) and the Piper voice en_US-libritts_r-medium
(`python3 -m piper.download_voices en_US-libritts_r-medium`). If Piper cannot find its
espeak-ng-data (a long install path breaks it), link that folder somewhere short and pass --espeak.
The `no_*` recordings are older and are left alone.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, resample_poly

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from keyphrase import PhraseSpotter  # noqa: E402
from keyphrase.audio import write_wav  # noqa: E402
from nav.events import FALLBACK_LINES, PHRASE  # noqa: E402

AUDIO = HERE / "tests" / "audio"
RATE = 16000
CLEAN_SPEAKERS = (12, 240, 611)

# Sentences written to be confusable with the phrase. None of them should be heard as it.
CONFUSABLE = [
    "You found my puppy.", "Did you find me?", "Who found me?", "You found it, Pupper.",
    "You fed me, Pupper.", "You found Pepper.", "You found the ball, Pupper.", "Round me up, Pupper.",
    "You fooled me, Pupper.", "Are you fine? Me and Pupper are fine.", "I found you, Pupper.",
    "You found me a seat.", "He found me a chair.", "Found you!", "You're fun, Pupper.",
    "You saved me, Pupper!", "Help! Help me!", "Pupper, come here.", "Good job, Pupper.",
    "Throw the next ball now.",
]


def voice(path, espeak):
    from piper import PiperVoice
    kw = {"espeak_data_dir": espeak} if espeak else {}
    return PiperVoice.load(str(path), **kw)


def say(v, text, speaker, length=1.0):
    from piper import SynthesisConfig
    cfg = SynthesisConfig(speaker_id=speaker, length_scale=length)
    chunks = list(v.synthesize(text, cfg))
    pcm = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    pcm = resample_poly(pcm, RATE, chunks[0].sample_rate).astype(np.float32)
    return pcm / max(1e-6, float(np.abs(pcm).max())) * 0.5


def pad(pcm, before=0.5, after=0.5):
    return np.concatenate([np.zeros(int(before * RATE), np.float32), pcm, np.zeros(int(after * RATE), np.float32)])


def hiss(pcm, below_db, seed=0):
    rms = float(np.sqrt(np.mean(pcm[np.abs(pcm) > 0.01] ** 2)))
    noise = np.random.default_rng(seed).normal(0, rms * 10 ** (-below_db / 20), len(pcm)).astype(np.float32)
    out = pcm + noise
    return out / float(np.abs(out).max()) * 0.5


def echo(pcm, decay_s, seed=0):
    n = int(decay_s * RATE)
    rir = np.random.default_rng(seed).normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    rir[0] = 1.0 / 0.3
    out = fftconvolve(pcm, rir)[: len(pcm) + n].astype(np.float32)
    return out / float(np.abs(out).max()) * 0.5


def phrase_with_pause(v, speaker):
    words, name = PHRASE.rstrip("!").split(", ")
    return np.concatenate([say(v, words + ".", speaker), np.zeros(int(0.4 * RATE), np.float32),
                           say(v, name + "!", speaker)])


def write_yes(v):
    one = {s: say(v, PHRASE, s) for s in CLEAN_SPEAKERS}
    for i, s in enumerate(CLEAN_SPEAKERS, 1):
        write_wav(AUDIO / f"yes_clean_{i}.wav", pad(one[s])[:, None], RATE)
    write_wav(AUDIO / "yes_noisy.wav", hiss(pad(one[12]), 15)[:, None], RATE)
    write_wav(AUDIO / "yes_echo.wav", echo(pad(one[240]), 0.3)[:, None], RATE)
    write_wav(AUDIO / "yes_quiet.wav", (pad(one[611]) * 0.003)[:, None], RATE)    # peak about -56 dB
    write_wav(AUDIO / "yes_pause.wav", pad(phrase_with_pause(v, 12))[:, None], RATE)
    # Two microphones at 48 kHz: the voice on the second, only faint hiss on the first.
    loud = resample_poly(pad(one[240]), 3, 1).astype(np.float32)
    faint = np.random.default_rng(3).normal(0, 0.003, len(loud)).astype(np.float32)
    write_wav(AUDIO / "yes_second_mic_48k.wav", np.stack([faint, loud], axis=1), 48000)
    # Said at about 0.5 s, 2.1 s and 6 s (the second is inside the detector's 2 s hold-off).
    p = one[12]
    out = np.zeros(int(6.0 * RATE) + len(p) + RATE // 2, np.float32)
    for t in (0.5, 2.1, 6.0):
        i = int(t * RATE)
        out[i:i + len(p)] += p
    write_wav(AUDIO / "yes_three_times.wav", (out / float(np.abs(out).max()) * 0.5)[:, None], RATE)
    print("wrote", ", ".join(sorted(p.name for p in AUDIO.glob("yes_*.wav"))))


_SPOTTER = []


def hits(pcm):
    if not _SPOTTER:                  # one detector, reset per clip: loading hundreds in a row fails
        _SPOTTER.append(PhraseSpotter())
    sp = _SPOTTER[0]
    sp.reset()
    return len(sp.feed(pcm[:, None].astype(np.float32), RATE))


def measure(v, n_speakers):
    speakers = [int(s) for s in np.linspace(0, 903, n_speakers)]
    clean = {s: pad(say(v, PHRASE, s)) for s in speakers}
    rows = [("Clean", lambda s: clean[s])]
    rows += [(f"Hiss {db} dB below the voice", lambda s, db=db: hiss(clean[s], db, s)) for db in (15, 10, 5)]
    rows += [(f"Room echo {d} s", lambda s, d=d: echo(clean[s], d, s)) for d in (0.3, 0.6)]
    rows += [("Slow", lambda s: pad(say(v, PHRASE, s, 1.3))), ("Quick", lambda s: pad(say(v, PHRASE, s, 0.8))),
             ("Pause after \"me\"", lambda s: pad(phrase_with_pause(v, s)))]
    print(f"| Condition | Phrase heard ({n_speakers} voices) |\n|---|---|")
    for name, make in rows:
        print(f"| {name} | {sum(hits(make(s)) >= 1 for s in speakers)} of {n_speakers} |")

    others = list(FALLBACK_LINES.values()) + CONFUSABLE
    few = speakers[:: max(1, n_speakers // 5)][:5]
    false, total, which = 0, 0, {}
    for text in others:
        for s in few:
            base = pad(say(v, text, s))
            for pcm in (base, hiss(base, 15, s), echo(base, 0.3, s)):
                total += 1
                if hits(pcm):
                    false += 1
                    which[text] = which.get(text, 0) + 1
    print(f"\nOther sentences ({len(others)} x {len(few)} voices x clean/hiss/echo): "
          f"{false} false detections in {total}")
    for text, n in sorted(which.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d}  {text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True, help="path to en_US-libritts_r-medium.onnx")
    ap.add_argument("--espeak", help="espeak-ng-data folder, if Piper cannot find its own")
    ap.add_argument("--measure", action="store_true", help="measure instead of writing the test files")
    ap.add_argument("--speakers", type=int, default=40)
    a = ap.parse_args()
    v = voice(a.voice, a.espeak)
    measure(v, a.speakers) if a.measure else write_yes(v)


if __name__ == "__main__":
    main()
