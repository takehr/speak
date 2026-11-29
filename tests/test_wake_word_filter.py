import logging
import json
import unittest
import tempfile
from collections import deque
from unittest import mock

from speak import CHUNK_SIZE, LocalCommandDetector


def make_detector(*, active_seconds, min_confidence=0.80):
    detector = object.__new__(LocalCommandDetector)
    detector.logger = logging.getLogger("test-wake-word-filter")
    detector.status_callback = None
    detector.recognizer = mock.Mock()
    detector.exit_recognizer = mock.Mock()
    detector.exit_turn_detector = mock.Mock()
    detector.exit_turn_detector.feed.return_value = (False, False, False, b"")
    detector._create_exit_recognizer = mock.Mock(side_effect=lambda: detector.exit_recognizer)
    detector._create_exit_turn_detector = mock.Mock(side_effect=lambda: detector.exit_turn_detector)
    detector.wake_word = "hello"
    detector.mimic_wake_word = "copy mode"
    detector.translate_wake_word = "translate"
    detector.no_auto_start_wake_word = ""
    detector.exit_word = "see you"
    detector.cooldown_seconds = 1.5
    detector.wake_min_confidence = min_confidence
    detector.wake_min_active_seconds = 0.25
    detector.wake_min_rms = 45.0
    detector._wake_effective_rms = 45.0
    detector._recognizer_mode = None
    detector._last_exit_diagnostic = None
    detector._wake_noise_samples = deque(maxlen=47)
    detector._wake_observed_seconds = 0.0
    detector._wake_active_run_seconds = 0.0
    detector._wake_max_active_seconds = active_seconds
    detector.last_trigger_at = {
        "wake": 0.0,
        "mimic_wake": 0.0,
        "translate_wake": 0.0,
        "no_auto_start_wake": 0.0,
        "exit": 0.0,
    }
    detector.last_phrase_trigger_at = {}
    return detector


class WakeWordFilterTests(unittest.IsolatedAsyncioTestCase):
    async def test_exit_is_quick_while_listening_and_confirmed_during_playback(self):
        for phrase in ("hello", "see you"):
            with self.subTest(phrase=phrase):
                detector = make_detector(active_seconds=0.0)
                detector.exit_word = phrase
                self.assertEqual(detector._match_command(
                    phrase, state="active", is_final=False,
                ), "exit")

                detector.last_trigger_at.clear()
                detector.last_phrase_trigger_at.clear()
                for text, final, confidence in (
                    (phrase, False, 0.99),
                    (phrase + " how are you", True, 0.99),
                    (phrase, True, 0.20),
                ):
                    self.assertIsNone(detector._match_command(
                        text, state="active", is_final=final,
                        words=[{"word": word, "conf": confidence} for word in text.split()],
                        require_final_exit=True,
                    ))
                self.assertEqual(detector._match_command(
                    phrase, state="active", is_final=True,
                    words=[{"word": word, "conf": 0.99} for word in phrase.split()],
                    require_final_exit=True,
                ), "exit")

    async def test_repeated_hello_is_accepted_during_playback(self):
        detector = make_detector(active_seconds=0.0)
        detector.exit_word = "hello"
        self.assertEqual(detector._match_command(
            "hello hello", state="active", is_final=True,
            words=[{"word": "hello", "conf": 0.99}] * 2,
            require_final_exit=True,
        ), "exit")

    async def test_playback_history_is_reset_before_fresh_listening(self):
        detector = make_detector(active_seconds=0.0)
        detector.exit_word = "hello"
        detector.exit_recognizer.AcceptWaveform.return_value = False
        detector.exit_recognizer.PartialResult.side_effect = [
            '{"partial": "hello"}',  # model playback; not accepted
            '{"partial": ""}',       # fresh decoder after playback
            '{"partial": "hello"}',  # user's fresh command
        ]
        chunk = bytes(CHUNK_SIZE * 2)
        self.assertIsNone(detector.feed(chunk, state="active", require_final_exit=True))
        self.assertIsNone(detector.feed(chunk, state="active", require_final_exit=False))
        self.assertEqual(detector._create_exit_recognizer.call_count, 2)
        self.assertEqual(detector._create_exit_turn_detector.call_count, 2)
        self.assertEqual(detector.feed(chunk, state="active"), "exit")

    async def test_exit_uses_keyword_decoder_when_general_decoder_misses_hello(self):
        detector = make_detector(active_seconds=0.0)
        detector.exit_word = "hello"
        detector.recognizer.PartialResult.return_value = '{"partial": "yellow"}'
        detector.exit_recognizer.AcceptWaveform.return_value = False
        detector.exit_recognizer.PartialResult.return_value = '{"partial": "hello"}'
        self.assertEqual(detector.feed(bytes(CHUNK_SIZE * 2), state="active"), "exit")
        detector.recognizer.AcceptWaveform.assert_not_called()

    async def test_idle_still_uses_unrestricted_wake_decoder(self):
        detector = make_detector(active_seconds=0.0)
        detector.recognizer.AcceptWaveform.return_value = False
        detector.recognizer.PartialResult.return_value = '{"partial": ""}'
        self.assertIsNone(detector.feed(bytes(CHUNK_SIZE * 2), state="idle"))
        detector.exit_recognizer.AcceptWaveform.assert_not_called()

    async def test_unknown_exit_audio_is_rejected_and_diagnostic_is_not_repeated(self):
        detector = make_detector(active_seconds=0.0)
        detector.exit_word = "hello"
        detector.status_callback = mock.Mock()
        detector.exit_recognizer.AcceptWaveform.return_value = False
        detector.exit_recognizer.PartialResult.return_value = '{"partial": "[unk]"}'
        for _ in range(3):
            self.assertIsNone(detector.feed(bytes(CHUNK_SIZE * 2), state="active"))
        detector.status_callback.assert_called_once()
        self.assertIn("accepted=False", detector.status_callback.call_args.args[0])

    async def test_constructs_separate_exit_grammar_with_unknown_alternative(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch("speak.vosk") as vosk:
            LocalCommandDetector(
                model_path=directory, wake_word="gemini", mimic_wake_word="copy mode",
                translate_wake_word="translate", exit_word="hello",
                logger=logging.getLogger("test-exit-grammar"),
            )
        calls = vosk.KaldiRecognizer.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[0].args), 2)
        self.assertEqual(json.loads(calls[1].args[2]), ["hello", "[unk]"])

    async def test_short_pause_finalizes_exit_without_waiting_for_vosk_endpoint(self):
        detector = make_detector(active_seconds=0.0)
        detector.exit_word = "hello"
        detector.exit_recognizer.AcceptWaveform.return_value = False
        detector.exit_recognizer.PartialResult.return_value = '{"partial": "hello"}'
        detector.exit_recognizer.FinalResult.return_value = json.dumps({
            "text": "hello", "result": [{"word": "hello", "conf": 0.99}],
        })
        detector.exit_turn_detector.feed.side_effect = [
            (True, False, False, b""), (False, True, False, b""),
        ]
        chunk = bytes(CHUNK_SIZE * 2)
        self.assertIsNone(detector.feed(chunk, state="active", require_final_exit=True))
        self.assertEqual(detector.feed(chunk, state="active", require_final_exit=True), "exit")
        detector.exit_recognizer.FinalResult.assert_called_once()

    def observe_background(self, detector):
        # RMS values reported while the user was silent, all above the old 45 floor.
        for level in [171, 181, 282, 202, 177, 164] * 12:
            detector._observe_wake_activity(bytes(CHUNK_SIZE * 2), level)

    async def test_constant_background_rejects_confident_false_wake(self):
        detector = make_detector(active_seconds=0.0)
        self.observe_background(detector)
        self.assertGreater(detector._wake_effective_rms, 282)
        command = detector._match_command(
            "hello", state="idle", is_final=True,
            words=[{"word": "hello", "conf": 0.99}],
        )
        self.assertIsNone(command)

    async def test_sustained_speech_above_background_can_wake(self):
        detector = make_detector(active_seconds=0.0)
        self.observe_background(detector)
        for _ in range(5):
            detector._observe_wake_activity(bytes(CHUNK_SIZE * 2), 1000)
        command = detector._match_command(
            "hello", state="idle", is_final=True,
            words=[{"word": "hello", "conf": 0.95}],
        )
        self.assertEqual(command, "wake")

    async def test_noise_change_then_reset_preserves_calibration(self):
        detector = make_detector(active_seconds=0.0)
        detector.recognizer = mock.Mock()
        self.observe_background(detector)
        for _ in range(60):
            detector._observe_wake_activity(bytes(CHUNK_SIZE * 2), 500)
        detector.reset()
        detector._observe_wake_activity(bytes(CHUNK_SIZE * 2), 500)
        self.assertEqual(detector._wake_effective_rms, 1250)
        self.assertEqual(detector._wake_max_active_seconds, 0)

    async def test_initial_calibration_cannot_count_as_wake_activity(self):
        detector = make_detector(active_seconds=0.0)
        for level in [10, 10, 10, 1000, 1000, 1000, 1000]:
            detector._observe_wake_activity(bytes(CHUNK_SIZE * 2), level)
        self.assertEqual(detector._wake_max_active_seconds, 0)

    async def test_unrelated_sentence_containing_wake_word_is_ignored(self):
        detector = make_detector(active_seconds=0.5)
        command = detector._match_command(
            "hello how are you", state="idle", is_final=True,
            words=[{"word": "hello", "conf": 0.99}],
        )
        self.assertIsNone(command)

    async def test_alternate_phrase_requires_both_words_and_final_result(self):
        detector = make_detector(active_seconds=0.5)
        detector.no_auto_start_wake_word = "start talking"
        words = [{"word": word, "conf": 0.95} for word in ("start", "talking")]
        self.assertIsNone(detector._match_command(
            "start talking", state="idle", is_final=False, words=words,
        ))
        self.assertIsNone(detector._match_command(
            "start", state="idle", is_final=True, words=words[:1],
        ))
        self.assertEqual(detector._match_command(
            "start talking", state="idle", is_final=True, words=words,
        ), "no_auto_start_wake")

    async def test_feed_filters_false_final_result_after_background(self):
        detector = make_detector(active_seconds=0.0)
        detector.recognizer = mock.Mock()
        detector.recognizer.AcceptWaveform.return_value = False
        detector.recognizer.PartialResult.return_value = '{"partial": ""}'
        for level in [171, 181, 282, 202, 177, 164] * 12:
            self.assertIsNone(detector.feed(bytes(CHUNK_SIZE * 2), state="idle", rms=level))
        detector.recognizer.AcceptWaveform.return_value = True
        detector.recognizer.Result.return_value = json.dumps({
            "text": "hello", "result": [{"word": "hello", "conf": 0.99}],
        })
        self.assertIsNone(detector.feed(bytes(CHUNK_SIZE * 2), state="idle", rms=181))

    async def test_rejects_short_keyboard_like_audio(self):
        detector = make_detector(active_seconds=0.064)

        command = detector._match_command(
            "hello",
            state="idle",
            is_final=True,
            words=[{"word": "hello", "conf": 0.95}],
        )

        self.assertIsNone(command)

    async def test_accepts_confident_wake_word_with_sustained_audio(self):
        detector = make_detector(active_seconds=0.32)

        command = detector._match_command(
            "hello",
            state="idle",
            is_final=True,
            words=[{"word": "hello", "conf": 0.95}],
        )

        self.assertEqual(command, "wake")

    async def test_rejects_result_without_word_confidence(self):
        detector = make_detector(active_seconds=0.32)

        command = detector._match_command(
            "hello",
            state="idle",
            is_final=True,
            words=[],
        )

        self.assertIsNone(command)


if __name__ == "__main__":
    unittest.main()
