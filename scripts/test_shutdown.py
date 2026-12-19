# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check session teardown with deterministic interruptions and no live devices."""

import argparse
import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from audio_backend import AudioBackend, active_audio_session
from chat_with_ollama import OllamaServerManager
from run_agent import VoiceAgentCoordinator
from streaming_pipeline import StreamingPipeline
from streaming_stt import StreamingSTT
from transcribe_audio import WhisperServerManager


class ShutdownTests(unittest.TestCase):
    def test_coordinator_closes_once_even_if_stop_fails(self):
        agent = VoiceAgentCoordinator.__new__(VoiceAgentCoordinator)
        agent.timer_manager = timer = Mock()
        agent.session_backend = backend = Mock()
        backend.stop.side_effect = OSError("unplugged")
        agent.streaming_stt = worker = StreamingSTT()
        agent.close()
        agent.close()
        self.assertFalse(worker.worker_thread.is_alive())
        timer.shutdown.assert_called_once()
        backend.close.assert_called_once()

    def test_one_shot_stop_failure_still_closes(self):
        backend = Mock(spec=AudioBackend)
        backend.stop.side_effect = OSError("unplugged")
        with self.assertRaises(OSError), active_audio_session(backend):
            pass
        backend.close.assert_called_once()

    def test_inflight_transcription_discarded_on_close(self):
        entered = threading.Event()
        callback = Mock()
        stt = StreamingSTT(chunk_step_sec=0.032, on_partial_transcript=callback)
        self.addCleanup(stt.close)

        def transcribe(*args, **kwargs):
            with stt.cv:
                entered.set()
                stt.cv.wait_for(lambda: not stt.running, timeout=2)
            return "late", 1, "fake"

        with patch("streaming_stt.transcribe", side_effect=transcribe):
            stt.feed_frame(np.ones(512))
            self.assertTrue(entered.wait(1))
            stt.close()
        self.assertFalse(stt.worker_thread.is_alive())
        callback.assert_not_called()
        self.assertEqual(stt.get_partial_transcript(), "")

    def test_interrupt_during_generation(self):
        voice = Mock()
        voice.config.sample_rate = 22050
        pipeline = StreamingPipeline(voice, play_audio=False)
        entered = threading.Event()
        workers = []

        def generate(*args, **kwargs):
            workers.append(threading.current_thread())
            entered.set()
            kwargs["cancel_event"].wait(2)
            return "", {}

        original_get = pipeline.audio_queue.get

        def interrupt(block=True, timeout=None):
            if not block:
                return original_get(block=False)
            self.assertTrue(entered.wait(1))
            raise KeyboardInterrupt

        with patch("streaming_pipeline.stream_chat", side_effect=generate), \
                patch.object(pipeline.audio_queue, "get", side_effect=interrupt), \
                self.assertRaises(KeyboardInterrupt):
            pipeline.execute_turn(argparse.Namespace(verbose=False), [])
        self.assertFalse(workers[0].is_alive())
        self.assertTrue(pipeline.cancel_event.is_set())
        self.assertTrue(pipeline.audio_queue.empty())
        self.assertTrue(pipeline.sentence_queue.empty())

    def test_owned_servers_reaped_and_external_servers_untouched(self):
        for manager in (WhisperServerManager(), OllamaServerManager()):
            process = Mock()
            manager.process = process
            manager.shutdown()
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
            manager._owns_process = True
            process.wait.side_effect = [subprocess.TimeoutExpired("server", 1), 0]
            manager.shutdown()
            manager.shutdown()
            process.kill.assert_called_once()
            self.assertEqual(process.wait.call_count, 2)
