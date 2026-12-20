# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline interruption checks, including an optional local Cori integration test."""

import threading
import unittest
from concurrent.futures import CancelledError, Future
from unittest.mock import Mock

import numpy as np

from piper_loader import DEFAULT_MODEL_PATH
from piper_subprocess import SubprocessPiper
from streaming_pipeline import StreamingPipeline


class InterruptionTests(unittest.TestCase):
    def setUp(self):
        self.engine = SubprocessPiper.__new__(SubprocessPiper)
        self.engine.sample_rate = 22050
        self.engine._pool = Mock()
        self.engine._request = 0
        self.engine._process = Mock()
        self.engine._conn = Mock()
        self.engine._closed = False
        self.engine._render_timeout = 2

    def test_first_audio_before_remaining_work_and_cancel(self):
        self.engine.render_interruptible = Mock(
            side_effect=[np.ones(4, np.float32), CancelledError()]
        )
        stop = threading.Event()
        stream = self.engine.stream("Welcome back, please take a seat.", stop)
        self.assertEqual(next(stream)[0], "Welcome back,")
        self.engine.render_interruptible.assert_called_once_with("Welcome back,", stop)
        stop.set()
        with self.assertRaises(CancelledError):
            next(stream)

    def test_fixed_text_numbers_and_transcript(self):
        self.engine.render_interruptible = Mock(return_value=np.ones(8, np.float32))
        pipe = StreamingPipeline(synthesizer=self.engine, play_audio=False)
        for text in ("At 9:30 you have a meeting.", "Only 1,000 tickets are available today."):
            result = pipe.execute_text_turn(text, enable_barge_in=False)
            self.assertGreater(result["chunks_played"], 1)
            self.assertEqual(" ".join(c["text"] for c in result["played_chunks"]), text)

    def test_already_cancelled(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(CancelledError):
            self.engine.render_interruptible("Old.", stop)
        self.engine._pool.submit.assert_not_called()

    def test_wrong_reply_rejected(self):
        reply = Future()
        reply.set_result((0, np.ones(1, np.float32)))
        self.engine._pool.submit.return_value = reply
        with self.assertRaisesRegex(RuntimeError, "request ID"):
            self.engine.render("New.")

    def test_late_result_cannot_enter_next_turn(self):
        old, new = Future(), Future()
        old.set_running_or_notify_cancel()
        started = threading.Event()

        def submit(_, conn, job):
            request, text = job
            if text == "Old.":
                started.set()
                return old
            old.set_result(np.array([-1], dtype=np.float32))
            new.set_result((request, np.array([1], dtype=np.float32)))
            return new

        self.engine._pool.submit.side_effect = submit
        pipe = StreamingPipeline(synthesizer=self.engine, play_audio=False)
        pipe.sentence_queue.put("Old.")
        metrics = {}
        worker = threading.Thread(target=pipe._tts_worker, args=(metrics,), daemon=True)
        worker.start()
        self.assertTrue(started.wait(2))
        pipe.cancel()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertNotIn("_tts_error", metrics)
        self.assertTrue(old.running())
        self.assertIsNone(pipe.audio_queue.get_nowait())
        self.assertTrue(pipe.audio_queue.empty())
        pipe.reset()
        pipe.sentence_queue.put("New.")
        pipe.sentence_queue.put(None)
        pipe._tts_worker({})
        text, samples, *_ = pipe.audio_queue.get_nowait()
        self.assertEqual(text, "New.")
        np.testing.assert_array_equal(samples, [1])
        self.assertIsNone(pipe.audio_queue.get_nowait())

    @unittest.skipUnless(DEFAULT_MODEL_PATH.exists(), "Requires local Cori")
    def test_real_worker_reuse(self):
        with SubprocessPiper() as engine:
            self.assertEqual(engine.sample_rate, 22050)
            for phrase in ("Hello.", "Welcome back."):
                samples = engine.render(phrase)
                self.assertTrue(samples.size and np.isfinite(samples).all())
