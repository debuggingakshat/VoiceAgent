# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hardware-free regression tests for streaming playback accounting."""
import unittest
from unittest.mock import Mock
import numpy as np

from audio_backend import AudioBackend
from streaming_pipeline import StreamingPipeline


class PlaybackProgressTests(unittest.TestCase):
    def run_turn(self, queued):
        voice = Mock()
        voice.config.sample_rate = 22050
        pipeline = StreamingPipeline(voice)
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.write_speaker.return_value = 743
        backend.playback_queued.return_value = 0

        def synthesize(metrics):
            for text in ("First sentence.", "Next sentence."):
                pipeline.audio_queue.put((text, np.ones(1024, dtype=np.float32), 0, 0))
            pipeline.audio_queue.put(None)

        def depth():
            if backend.write_speaker.call_count == 2 and queued and not pipeline.cancel_event.is_set():
                backend.playback_queued.side_effect = None
                backend.playback_queued.return_value = queued
                pipeline.cancel()
                return queued
            return 0

        backend.playback_queued.side_effect = depth
        backend.clear_playback.side_effect = lambda **kw: setattr(backend.playback_queued, 'return_value', 0)
        pipeline._tts_worker = synthesize
        return pipeline.execute_text_turn("Test.", audio_backend=backend, enable_barge_in=False)

    def test_cancel_with_two_phrases_pending(self):
        result = self.run_turn(1115)
        self.assertEqual([c["samples_played"] for c in result["played_chunks"]], [511, 0])
        self.assertFalse(any(c["completed"] for c in result["played_chunks"]))
        self.assertAlmostEqual(result["audio_duration_sec"], 511 / 22050)

    def test_nothing_rendered(self):
        result = self.run_turn(1486)
        self.assertEqual(result["samples_played_total"], 0)
        self.assertEqual(result["chunks_played"], 0)
        self.assertEqual(result["spoken_reply"], "")

    def test_completed(self):
        result = self.run_turn(0)
        self.assertEqual(result["samples_played_total"], 2048)
        self.assertAlmostEqual(result["audio_duration_sec"], 2048 / 22050)


if __name__ == "__main__":
    unittest.main()
