#!/usr/bin/env python3
"""Standalone phrase spotting with the existing keyphrase engine; no ROS or motion.

Defaults to HELP. Repeat --phrase to select other English words/phrases.
Uses a temporary keyword file, leaving the arrival-phrase configuration intact.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def normalize_phrases(phrases):
    result = []
    for text in phrases:
        phrase = " ".join(re.sub(r"[^A-Z' ]", " ", text.upper()).split())
        if not re.search("[A-Z]", phrase):
            raise ValueError("phrases must contain English letters")
        if phrase not in result:
            result.append(phrase)
    return result


def keyword_lines(phrases, tokenizer, boost, threshold):
    """Use the same BPE keyword-file format as tools/make_keywords.py."""
    lines = []
    for phrase in phrases:
        pieces = tokenizer.encode(phrase, out_type=str)
        ids = tokenizer.encode(phrase, out_type=int)
        if not pieces or tokenizer.unk_id() in ids:
            raise ValueError(f"model cannot tokenize phrase: {phrase!r}")
        lines.append(f"{' '.join(pieces)} :{boost} #{threshold} @{phrase.replace(' ', '_')}")
    return "\n".join(lines) + "\n"


def detection_event(hit, source):
    return {"event": "phrase_detected", "phrase": hit.phrase.replace("_", " "),
            "channel": hit.channel + 1, "audio_time_s": hit.time_s, "source": source}


def consume(blocks, spotter, source, meter=False):
    count, last_meter = 0, -1e9
    for pcm, rate in blocks:
        for hit in spotter.feed(pcm, rate):
            count += 1
            print(json.dumps(detection_event(hit, source)), flush=True)
        now = time.monotonic()
        if meter and now - last_meter >= 1.0:
            levels = " ".join(f"CH{i + 1}={db:.1f}" for i, db in enumerate(spotter.level_db))
            print(f"input dBFS: {levels} | detections={count}", file=sys.stderr, flush=True)
            last_meter = now
    return count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="list audio input devices")
    mode.add_argument("--live", action="store_true", help="listen until Ctrl+C or --seconds")
    mode.add_argument("--wav", nargs="+", type=Path, help="test 16-bit PCM WAV files")
    ap.add_argument("--phrase", action="append", help="repeatable; defaults to HELP when omitted")
    ap.add_argument("--device", help="device index/name; default is the system input")
    ap.add_argument("--channels", type=int, default=1, help="live input channels, default 1; each is decoded separately")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--seconds", type=float, default=0, help="live wall-clock limit; 0 means unlimited")
    ap.add_argument("--model-dir", type=Path, help="existing sherpa English keyword model directory")
    ap.add_argument("--boost", type=float, default=1.5)
    ap.add_argument("--threshold", type=float, default=0.2, help="acoustic threshold; lower is more permissive")
    ap.add_argument("--cooldown", type=float, default=2.0, help="seconds of audio between reported detections")
    args = ap.parse_args(argv)
    if args.channels < 1 or args.rate < 1:
        ap.error("channels and rate must be positive")
    if not all(math.isfinite(x) for x in (args.seconds, args.boost, args.threshold, args.cooldown)):
        ap.error("timing and tuning values must be finite")
    if args.seconds < 0 or args.cooldown < 0 or args.boost <= 0 or not 0 < args.threshold <= 1:
        ap.error("seconds/cooldown must be nonnegative, boost positive, and threshold in (0, 1]")
    try:
        phrases = normalize_phrases(args.phrase or ["HELP"])
        from keyphrase.audio import list_input_devices, mic_blocks, wav_blocks, read_wav
        if args.list:
            for i, name, channels, rate in list_input_devices():
                print(f"{i}: {name} | {channels} input channels | {rate:.0f} Hz")
            return 0
        import numpy as np
        import sentencepiece as spm
        from keyphrase import PhraseSpotter, find_model

        model = find_model(args.model_dir)
        if not (model / "bpe.model").is_file():
            raise FileNotFoundError(f"missing {model / 'bpe.model'}; download the complete keyword model")
        tokenizer = spm.SentencePieceProcessor(model_file=str(model / "bpe.model"))
        # TemporaryDirectory keeps files alive for the recognizer and removes them on exit.
        with tempfile.TemporaryDirectory(prefix="pupper-help-") as temp:
            keywords = Path(temp) / "keywords.txt"
            keywords.write_text(keyword_lines(phrases, tokenizer, args.boost, args.threshold), encoding="utf-8")

            def make_spotter(channels):
                return PhraseSpotter(model_dir=model, keywords_file=keywords, channels=channels,
                                     refractory_s=args.cooldown)

            print("Listening for: " + ", ".join(phrases) + ". Reports only; no robot commands.", file=sys.stderr)
            if args.wav:
                for path in args.wav:
                    pcm, rate = read_wav(path)
                    spotter = make_spotter(pcm.shape[1])

                    def blocks():
                        yield from wav_blocks(path)
                        # Give a word at EOF enough trailing silence for streaming decoding.
                        yield np.zeros((rate, pcm.shape[1]), np.float32), rate

                    count = consume(blocks(), spotter, str(path))
                    print(f"{path}: {count} detection(s)", file=sys.stderr)
            else:
                spotter = make_spotter(args.channels)
                stop = threading.Event()
                timer = threading.Timer(args.seconds, stop.set) if args.seconds else None
                if timer:
                    timer.daemon = True
                    timer.start()
                try:
                    consume(mic_blocks(args.device, args.channels, args.rate, stop=stop),
                            spotter, "live", meter=True)
                finally:
                    stop.set()
                    if timer:
                        timer.cancel()
        return 0
    except KeyboardInterrupt:
        print("Stopped listening.", file=sys.stderr)
        return 0
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Install experiments/help-requirements.txt with this interpreter.", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Help detector failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
