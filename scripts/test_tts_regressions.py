# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise the main pipeline without a model, server or audio device."""

import queue
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from streaming_pipeline import StreamingPipeline


class TTSRegressionTests(unittest.TestCase):
    def setUp(self):
        self.voice = Mock()
        self.voice.config.sample_rate = 22050
        self.voice.synthesize.return_value = [Mock(audio_float_array=np.ones(8, np.float32))]
        self.pipeline = StreamingPipeline(self.voice, play_audio=False)

    def test_only_cori_standalone_yes_changes_and_label_survives(self):
        p = self.pipeline
        for cori, source, expected in [
            (False, "Yes.", "Yes."), (True, "Yes.", "Yes"),
            (True, "YES.", "YES"), (True, "Yes?", "Yes?"),
            (True, "Yes. Continue.", "Yes. Continue."), (True, "No.", "No.")
        ]:
            self.voice._voiceagent_cori = cori
            p.sentence_queue.put(source)
            p.sentence_queue.put(None)
            p._tts_worker({})
            self.voice.synthesize.assert_called_with(expected)
            entry = p.audio_queue.get_nowait()
            assert entry is not None
            self.assertEqual(entry[0], source)
            self.assertIsNone(p.audio_queue.get_nowait())

    def test_full_queue_cannot_publish_after_cancel(self):
        p = self.pipeline
        attempted = threading.Event()

        class FullQueue(queue.Queue):
            def put(self, item, block=True, timeout=None):
                if item is not None and self.full():
                    attempted.set()
                return super().put(item, block, timeout)

        p.audio_queue = FullQueue(maxsize=2)
        for text in ("First.", "Second.", "Third."):
            p.sentence_queue.put(text)
        worker = threading.Thread(target=p._tts_worker, args=({},), daemon=True)
        worker.start()
        try:
            self.assertTrue(attempted.wait(2))
        finally:
            p.cancel()
            worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(p.audio_queue.get_nowait())
        self.assertTrue(p.audio_queue.empty())
