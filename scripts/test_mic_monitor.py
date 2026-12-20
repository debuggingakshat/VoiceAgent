# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse
import threading
import unittest
from unittest.mock import Mock, patch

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

    def test_confirmation_requires_monitor_handoff(self):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.playback_queued.return_value = 0
        failed = threading.Event()

        def lose_capture(*args, **kwargs):
            failed.set()
            raise RuntimeError("read failed")

        backend.read_mic.side_effect = lose_capture
        confirm = Mock(return_value=True)

        def chat(*args, **kwargs):
            if not failed.wait(1):
                raise RuntimeError("monitor did not start")
            kwargs["confirm_side_effect"]("open_macos_app", {"app_name": "Safari"})
            return "", {}

        voice = Mock()
        voice.config.sample_rate = 22050
        with patch("streaming_pipeline.stream_chat_with_tools", side_effect=chat):
            StreamingPipeline(voice).execute_turn(
                argparse.Namespace(), [], vad=Mock(), audio_backend=backend,
                tool_registry=Mock(), confirm_side_effect=confirm, keep_backend_open=True,
            )
        confirm.assert_not_called()
