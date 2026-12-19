# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import Mock

import numpy as np

from audio_backend import AudioBackend
from streaming_pipeline import StreamingPipeline


class MonitorTests(unittest.TestCase):
    def test_failed_read_is_reported(self):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.read_mic.side_effect = RuntimeError("read failed")
        backend.playback_queued.return_value = 0
        backend.write_speaker.return_value = 743
        voice = Mock()
        voice.config.sample_rate = 22050
        voice.synthesize.return_value = [Mock(audio_float_array=np.ones(1024, dtype=np.float32))]
        metrics = StreamingPipeline(voice).execute_text_turn(
            "Hello.", vad=Mock(), audio_backend=backend, keep_backend_open=True
        )
        self.assertEqual(metrics["mic_monitor_error"], "RuntimeError")
        self.assertFalse(metrics["interrupted"])
