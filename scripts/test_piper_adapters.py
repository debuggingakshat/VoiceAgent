# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test the shared phrase boundary without a running server or audio hardware."""

import queue
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from piper_adapters import DirectPiper, HTTPPiper
from piper_http_client import PiperHTTPError
from streaming_pipeline import StreamingPipeline


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.voice = Mock()
        self.voice.config.sample_rate = 22050
        self.samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        self.voice.synthesize.return_value = [
            Mock(audio_float_array=self.samples[:1]), Mock(audio_float_array=self.samples[1:])
        ]
        self.client = Mock()
        self.client.synthesize.return_value.samples = self.samples

    def test_same_phrase_contract(self):
        for adapter in (DirectPiper(self.voice), HTTPPiper(self.client)):
            self.assertEqual(adapter.sample_rate, 22050)
            np.testing.assert_array_equal(adapter.render("Hello."), self.samples)
            pipeline = StreamingPipeline(synthesizer=adapter, play_audio=False)
            result = pipeline.execute_text_turn("Hello there. How are you?", enable_barge_in=False)
            self.assertEqual(result["chunks_queued"], 2)
            self.assertEqual(result["chunks_synthesized"], 2)
            self.assertEqual(result["chunks_played"], 2)
        self.assertEqual(self.voice.synthesize.call_args_list, self.client.synthesize.call_args_list)

    def test_cori_standalone_yes_only(self):
        direct = DirectPiper(self.voice)
        direct.render("Yes.")
        self.voice.synthesize.assert_called_once_with("Yes.")
        self.voice._voiceagent_cori = True
        for source, expected in [("Yes.", "Yes"), ("YES.", "YES"), ("Yes?", "Yes?"),
                                 ("Yes. Continue.", "Yes. Continue."), ("No.", "No.")]:
            direct.render(source)
            HTTPPiper(self.client).render(source)
            self.voice.synthesize.assert_called_with(expected)
            self.client.synthesize.assert_called_with(expected)

    def test_legacy_constructor(self):
        pipe = StreamingPipeline(self.voice, play_audio=False)
        self.assertIsInstance(pipe.synthesizer, DirectPiper)
        with self.assertRaises(ValueError):
            StreamingPipeline(self.voice, synthesizer=HTTPPiper(self.client))

    def test_failure_propagates_and_next_turn_recovers(self):
        pipe = StreamingPipeline(synthesizer=HTTPPiper(self.client), play_audio=False)
        self.client.synthesize.side_effect = PiperHTTPError("timeout")
        with self.assertRaisesRegex(PiperHTTPError, "timeout"):
            pipe.execute_text_turn("Hello.", enable_barge_in=False)
        self.client.synthesize.side_effect = None
        result = pipe.execute_text_turn("Again.", enable_barge_in=False)
        self.assertEqual(result["chunks_synthesized"], 1)

    def test_late_response_after_cancel(self):
        pipe = StreamingPipeline(synthesizer=HTTPPiper(self.client), play_audio=False)
        started, release = threading.Event(), threading.Event()

        def delayed(text):
            started.set()
            release.wait(2)
            return Mock(samples=self.samples)

        self.client.synthesize.side_effect = delayed
        pipe.sentence_queue.put("Late.")
        worker = threading.Thread(target=pipe._tts_worker, args=({},), daemon=True)
        pipe._turn_workers = (worker,)
        worker.start()
        try:
            self.assertTrue(started.wait(1))
            pipe.cancel()
            with self.assertRaises(RuntimeError):
                pipe.reset()
        finally:
            release.set()
            worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(pipe.audio_queue.get_nowait())
        self.assertTrue(pipe.audio_queue.empty())
        pipe.reset()

    def test_full_queue_cancellation(self):
        pipe = StreamingPipeline(self.voice, play_audio=False)
        pipe.audio_queue = queue.Queue(maxsize=1)
        pipe.sentence_queue.put("First.")
        pipe.sentence_queue.put("Second.")
        worker = threading.Thread(target=pipe._tts_worker, args=({},), daemon=True)
        worker.start()
        with pipe.audio_queue.not_empty:
            self.assertTrue(pipe.audio_queue.not_empty.wait_for(lambda: bool(pipe.audio_queue.queue), 1))
        pipe.cancel()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        pipe.reset()
        self.assertTrue(pipe.audio_queue.empty())
