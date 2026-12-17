"""Standalone experiment checks; engine accuracy is checked separately on WAVs."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location(
    "help_detector", Path(__file__).parents[1] / "experiments" / "help_detector.py")
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)


class HelpDetectorTests(unittest.TestCase):
    def test_keywords_are_isolated_and_encoded_with_labels(self):
        tokenizer = Mock()
        tokenizer.unk_id.return_value = 0
        tokenizer.encode.side_effect = lambda text, out_type: ["▁HELP", "▁ME"] if out_type is str else [1, 2]
        self.assertEqual(detector.keyword_lines(["HELP ME"], tokenizer, 1.5, 0.2),
                         "▁HELP ▁ME :1.5 #0.2 @HELP_ME\n")

    def test_rejects_model_unknown_tokens(self):
        tokenizer = Mock()
        tokenizer.unk_id.return_value = 0
        tokenizer.encode.side_effect = lambda text, out_type: ["<unk>"] if out_type is str else [0]
        with self.assertRaisesRegex(ValueError, "cannot tokenize"):
            detector.keyword_lines(["HELP"], tokenizer, 1.5, 0.2)

    def test_output_preserves_audio_time_and_uses_one_based_channel(self):
        event = detector.detection_event(SimpleNamespace(phrase="HELP_ME", channel=2, time_s=4.2), "test.wav")
        self.assertEqual(event, {"event": "phrase_detected", "phrase": "HELP ME", "channel": 3,
                                 "audio_time_s": 4.2, "source": "test.wav"})

    def test_capture_blocks_are_passed_to_shared_spotter(self):
        spotter = Mock()
        spotter.feed.side_effect = [[], [SimpleNamespace(phrase="HELP", channel=0, time_s=0.2)]]
        blocks = [(object(), 48000), (object(), 48000)]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            count = detector.consume(iter(blocks), spotter, "live")
        self.assertEqual(count, 1)
        self.assertEqual(spotter.feed.call_args_list[0].args, blocks[0])
        self.assertEqual(spotter.feed.call_args_list[1].args, blocks[1])
        self.assertEqual(json.loads(output.getvalue())["phrase"], "HELP")

    def test_invalid_values_fail_before_loading_model(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for option, value in (("--threshold", "nan"), ("--threshold", "0"),
                                  ("--channels", "0"), ("--cooldown", "-1")):
                with self.subTest(option=option, value=value), self.assertRaises(SystemExit) as exc:
                    detector.main(["--live", option, value])
                self.assertEqual(exc.exception.code, 2)

    def test_normalizes_phrase_without_keyword_file_injection(self):
        self.assertEqual(detector.normalize_phrases(["Help!", " help ", "help me : # @\n"]),
                         ["HELP", "HELP ME"])
        with self.assertRaises(ValueError):
            detector.normalize_phrases(["!!!"])


if __name__ == "__main__":
    unittest.main()
