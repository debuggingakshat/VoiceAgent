# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise async burst decisions without devices, models or network."""
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from audio_backend import AudioBackend
from backchannel_detector import BackchannelDetector
from streaming_pipeline import StreamingPipeline


class TimingTests(unittest.TestCase):
    def burst(self, word, trailing=False):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.write_speaker.return_value = 743
        backend.playback_queued.return_value = 0
        voice = Mock()
        voice.config.sample_rate = 22050
        detector = BackchannelDetector()
        pipeline = StreamingPipeline(voice, backchannel_detector=detector)
        vad = Mock()
        frames = iter([0.0, 0.0] + [1.0] * 5 + ([0.0, 1.0] if trailing else []))
        classified = threading.Event()

        def read(*args, **kwargs):
            time.sleep(0.004)
            return np.zeros(512, dtype=np.float32)

        def classify(*args, **kwargs):
            time.sleep(0.03)
            classified.set()
            return detector.classify_text(word)

        def synthesize(metrics):
            pipeline.audio_queue.put(("Test.", np.ones(1024, dtype=np.float32), 0, 0))
            pipeline.audio_queue.put(None)

        backend.read_mic.side_effect = read
        vad.step.side_effect = lambda _: next(frames, 0.0) if pipeline.playback_state in (
            "PLAYING", "EVALUATING_INTERRUPTION") else 0.0
        pipeline._tts_worker = synthesize
        with patch.object(detector, "classify_audio", side_effect=classify), patch(
            "streaming_pipeline.is_impulsive_transient", return_value=(False, {})
        ):
            # Keep playback active until the classifier has consumed the burst.
            deadline = time.monotonic() + 2
            backend.playback_queued.side_effect = lambda: int(
                backend.write_speaker.called and not classified.is_set()
                and time.monotonic() < deadline
            )
            return pipeline.execute_text_turn("Test.", vad=vad, audio_backend=backend)

    def sustained(self, frames, answers, *, delay_preview=False):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.write_speaker.return_value = 743
        voice = Mock()
        voice.config.sample_rate = 22050
        detector = BackchannelDetector()
        pipeline = StreamingPipeline(voice, backchannel_detector=detector)
        vad = Mock()
        stream = iter(frames + [0] * 5)
        done = threading.Event()

        def step(_):
            if pipeline.playback_state not in ("PLAYING", "EVALUATING_INTERRUPTION"):
                return 0
            value = next(stream, None)
            if value is None:
                done.set()
                return 0
            return value

        def read(*args, **kwargs):
            time.sleep(0.005)
            return np.zeros(512, dtype=np.float32)

        def synthesize(metrics):
            pipeline.audio_queue.put(("Test.", np.ones(1024, dtype=np.float32), 0, 0))
            pipeline.audio_queue.put(None)

        vad.step.side_effect = step
        backend.read_mic.side_effect = read
        pipeline._tts_worker = synthesize
        deadline = time.monotonic() + 3
        backend.playback_queued.side_effect = lambda: int(
            not done.is_set() and time.monotonic() < deadline
        )
        replies = iter(answers)
        self.calls = []

        def classify(*args, **kwargs):
            if delay_preview:
                pipeline.cancel_event.wait(timeout=0.5)
            self.calls.append(len(args[0]))
            word = next(replies)
            if isinstance(word, Exception):
                raise word
            if isinstance(word, tuple):
                word, delay = word
                time.sleep(delay)
            return detector.classify_text(word)

        with patch.object(detector, "classify_audio", side_effect=classify), patch("streaming_pipeline.is_impulsive_transient", return_value=(False, {})):
            result = pipeline.execute_text_turn("Test.", vad=vad, audio_backend=backend)
        self.assertFalse(result["classification_error"])
        return result

    def test_soft_oh_requires_second_acknowledgement(self):
        for word in ("booh", "boop"):
            m = self.sustained([0] * 6 + [1] * 9, [word, "oh"])
            self.assertTrue(m["ack_confirmed"])
            self.assertFalse(m["interrupted"])
            self.assertEqual(self.calls, [4608, 5632])
        self.assertTrue(self.sustained([0] * 6 + [1] * 9, ["boop", "boop"])["interrupted"])

    def test_key_requires_adjacent_audio_and_confirmation(self):
        m = self.sustained([1] * 6 + [0] * 2 + [1] * 6, ["oh", "key", "okay"])
        self.assertTrue(m["ack_confirmed"])
        self.assertFalse(m["interrupted"])
        self.assertEqual(self.calls, [3072, 3072, 7168])
        self.assertTrue(self.sustained([1] * 6, ["key"])["interrupted"])
        self.assertTrue(self.sustained([1] * 6 + [0] * 3 + [1] * 6, ["oh", "key"])["interrupted"])

    def test_failed_confirmation_keeps_original_decision(self):
        m = self.sustained([0] * 6 + [1] * 8, ["booh", RuntimeError("offline")])
        self.assertTrue(m["ack_check_error"])
        self.assertTrue(m["interrupted"])

    def test_short_oh_after_quiet_can_recover_stop(self):
        for count in (7, 9, 10):
            m = self.sustained([0] * 6 + [1] * count, ["Oh.", "stop"])
            self.assertEqual(self.calls, [count * 512, (count + 6) * 512])
            self.assertTrue(m["recovered_command"])
            self.assertEqual(m["interruption_transcript"], "stop")
            self.assertEqual(m["interruption_sustained_ms"], count * 32)

    def test_lookback_cannot_replace_oh_with_generic_word(self):
        m = self.sustained([0] * 6 + [1] * 8, ["oh", "foreign"])
        self.assertTrue(m["backchannel_detected"])
        self.assertFalse(m["interrupted"])
        self.assertEqual(self.calls, [4096, 7168])

    def test_lookback_includes_unclassified_onset(self):
        m = self.sustained([0] * 5 + [1, 0] + [1] * 9, ["oh", "stop"])
        self.assertEqual(self.calls, [4608, 7680])
        self.assertTrue(m["recovered_command"])

    def test_no_lookback_into_previous_speech(self):
        m = self.sustained([0] * 8 + [1] * 4 + [0] * 5 + [1] * 8, ["uh", "oh"])
        self.assertFalse(m["interrupted"])
        self.assertEqual(self.calls, [2048, 4096])

    def test_recover_command_with_gap_and_keep_audio(self):
        m = self.sustained([1] * 4 + [0] * 6 + [1] * 5, ["", "stop"])
        self.assertEqual(self.calls, [2048, 15 * 512])
        self.assertTrue(m["recovered_command"])
        self.assertEqual(len(m["interruption_audio_frames"]), 15)
        self.assertEqual(m["interruption_transcript"], "stop")

    def test_split_stop_recovers_after_oh_preview(self):
        # A single low-probability frame splits the onset from a 320 ms preview.
        m = self.sustained([1] * 3 + [0] + [1] * 10, ["", "Oh.", "Stop."])
        self.assertEqual(self.calls, [3 * 512, 10 * 512, 14 * 512])
        self.assertTrue(m["recovered_command"])
        self.assertEqual(m["interruption_transcript"], "Stop.")
        self.assertEqual(m["interruption_sustained_ms"], 320)
        self.assertEqual(len(m["interruption_audio_frames"]), 14)

    def test_non_command_recovery_falls_back_to_fragment(self):
        m = self.sustained([1] * 4 + [0] + [1] * 5, ["", "uh-uh", "uh"])
        self.assertTrue(m["short_filler_suppressed"])
        self.assertFalse(m["interrupted"])
        self.assertEqual(self.calls, [2048, 5120, 2560])

    def test_expires_after_six_gap_frames(self):
        m = self.sustained([1] * 4 + [0] * 7 + [1] * 5, ["", "yeah"])
        self.assertIsNone(m["recovery_ms"])
        self.assertEqual(self.calls, [2048, 2560])

    def test_newer_burst_invalidates_recovery(self):
        m = self.sustained([1] * 4 + [0] * 2 + [1] * 5 + [0] * 2 + [1] * 4,
                           ["", ("stop", 0.05), "yeah"])
        self.assertFalse(m["interrupted"])
        self.assertFalse(m["recovered_command"])

    def test_reuse_preview_on_recovery_miss(self):
        m = self.sustained([1] * 4 + [0] * 2 + [1] * 10, ["", "yeah", "uh-uh"])
        self.assertEqual(self.calls, [2048, 5120, 8192])
        self.assertFalse(m["interrupted"])
        self.assertTrue(m["backchannel_detected"])

    def test_recovery_failure_preserves_fragment(self):
        m = self.sustained([1] * 4 + [0] * 2 + [1] * 5, ["", RuntimeError("offline"), "wait"])
        self.assertTrue(m["recovery_error"])
        self.assertFalse(m["recovered_command"])
        self.assertEqual(m["interruption_transcript"], "wait")
        self.assertEqual(len(m["interruption_audio_frames"]), 5)

    def test_unavailable_context_never_blocks_current_command(self):
        m = self.sustained([1] * 4 + [0] + [1] * 4, [("", 0.12), "stop"])
        self.assertEqual(self.calls, [2048, 2048])
        self.assertFalse(m["recovered_command"])
        self.assertEqual(m["interruption_transcript"], "stop")

    def test_playback_ends_before_recovery_returns(self):
        m = self.sustained([1] * 4 + [0] * 2 + [1] * 4, ["", ("stop", 0.15)])
        self.assertFalse(m["interrupted"])
        self.assertIsNotNone(m["recovery_ms"])

    def test_identical_preview_reuses_inflight_result_with_final_policy(self):
        m = self.sustained([1] * 10, [("hello", 0.03), "hello"])
        self.assertEqual(self.calls, [5120])
        self.assertEqual(m["interruption_transcript"], "hello")

    def test_identical_length_distinct_bursts_are_separate(self):
        m = self.sustained([1] * 10 + [0] * 3 + [1] * 10, ["yeah", "stop"])
        self.assertEqual(self.calls, [5120, 5120])
        self.assertEqual(m["interruption_transcript"], "stop")

    def test_delayed_decision_keeps_own_audio(self):
        m = self.sustained([1] * 5 + [0] * 2 + [1] * 3, [("stop", 0.06), "yeah"])
        self.assertEqual(m["interruption_transcript"], "stop")
        self.assertEqual(len(m["interruption_audio_frames"]), 5)

    def test_short_filler_restores_without_claiming_agreement(self):
        m = self.sustained([1] * 5, ["uh"])
        self.assertFalse(m["interrupted"])
        self.assertFalse(m["backchannel_detected"])
        self.assertTrue(m["short_filler_suppressed"])
        self.assertIsNotNone(m["t_restore_requested"])
        self.assertEqual(m["restore_count"], 1)

    def test_filler_does_not_mask_next_stop(self):
        m = self.sustained([1] * 5 + [0] * 3 + [1] * 5, ["uh", "stop"])
        self.assertEqual(m["interruption_transcript"], "stop")

    def test_filler_rule_is_narrow(self):
        for word in ("no", "huh", "uh-uh", "uh stop", "uh-oh"):
            with self.subTest(word=word):
                self.assertTrue(self.sustained([1] * 5, [word])["interrupted"])
        self.assertTrue(self.sustained([1] * 10, ["uh"])["interrupted"])

    def test_long_acknowledgement_finishes(self):
        m = self.sustained([1] * 28, ["yeah", "yeah"])
        self.assertTrue(m["backchannel_detected"])
        self.assertFalse(m["interrupted"])
        self.assertIsNotNone(m["t_restore_requested"])
        self.assertEqual(m["restore_count"], 1)

    def test_late_preview_does_not_block_acoustic_abort(self):
        m = self.sustained([1] * 25, ["yeah"], delay_preview=True)
        self.assertEqual(m["interruption_sustained_ms"], 640)

    def test_continuer_extension_has_hard_limit(self):
        m = self.sustained([1] * 35, ["yeah"])
        self.assertEqual(m["interruption_sustained_ms"], 960)

    def test_next_burst_keeps_original_limit(self):
        m = self.sustained([1] * 28 + [0] * 4 + [1] * 25, ["yeah", "yeah", "we"])
        self.assertTrue(m["backchannel_detected"])
        self.assertEqual(m["interruption_sustained_ms"], 640)

    def test_stop_after_long_acknowledgement(self):
        m = self.sustained([1] * 28 + [0] * 4 + [1] * 15, ["yeah", "yeah", "stop"])
        self.assertEqual(m["interruption_type"], "lexical_barge_in")
        self.assertEqual(m["interruption_transcript"], "stop")
        self.assertIsNone(m["t_restore_requested"])

    def test_stop_preserves_detection_time(self):
        m = self.burst("stop")
        self.assertTrue(m["interrupted"])
        self.assertEqual(m["interruption_sustained_ms"], 5 * 32)
        self.assertIsNotNone(m["t_interruption_onset"])
        self.assertGreaterEqual(m["interruption_latency_ms"], 30)

    def test_trailing_frame_does_not_restore_over_pending_stop(self):
        m = self.burst("stop", trailing=True)
        self.assertTrue(m["interrupted"])
        self.assertIsNone(m["t_restore_requested"])

    def test_continuer_includes_classification_wait(self):
        m = self.burst("yeah")
        self.assertTrue(m["backchannel_detected"])
        self.assertGreaterEqual(m["ducking_duration_ms"], 30)


if __name__ == "__main__":
    unittest.main()


class PlaybackBoundaryTests(unittest.TestCase):
    def test_first_write_during_mic_read(self):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        reading, accepted = threading.Event(), threading.Event()
        voice = Mock()
        voice.config.sample_rate = 22050
        pipeline = StreamingPipeline(voice)
        vad = Mock()
        vad.step.return_value = 1.0

        def read(*args, **kwargs):
            reading.set()
            accepted.wait(1)
            return np.zeros(512, dtype=np.float32)

        def synthesize(metrics):
            reading.wait(1)
            pipeline.audio_queue.put(("Test.", np.ones(1024, dtype=np.float32), 0, 0))
            pipeline.audio_queue.put(None)

        def queued():
            if backend.write_speaker.called:
                accepted.set()
            return int(accepted.is_set() and time.monotonic() < deadline)

        deadline = time.monotonic() + 2
        backend.write_speaker.return_value = 743
        backend.read_mic.side_effect = read
        backend.playback_queued.side_effect = queued
        pipeline._tts_worker = synthesize
        metrics = pipeline.execute_text_turn("Test.", vad=vad, audio_backend=backend,
                                             interruption_watermark_ms=32)
        self.assertIsNotNone(metrics["t_playback_onset"])
        self.assertFalse(metrics["pre_playback_collision"])
        self.assertEqual(metrics["interruption_type"], "playback_start_collision")
