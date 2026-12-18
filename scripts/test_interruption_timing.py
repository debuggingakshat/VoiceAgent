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
