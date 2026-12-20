# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inject faults in disposable child processes only."""

import multiprocessing as mp
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from piper_subprocess import PiperWorkerError, SubprocessPiper
from streaming_pipeline import StreamingPipeline


def stalled(conn):
    time.sleep(30)


def unavailable(conn):
    conn.send((None, "missing voice"))


def simulated(conn):
    with conn:
        conn.send((0, 22050))
        while (job := conn.recv()) is not None:
            request, text = job
            if text == "Crash.":
                os._exit(3)
            if text == "Hang.":
                time.sleep(30)
            value = np.nan if text == "Bad." else 0.5
            conn.send((request, np.array([value], dtype=np.float32)))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.previous = {p.pid for p in mp.active_children()}

    def tearDown(self):
        self.assertFalse({p.pid for p in mp.active_children()} - self.previous)

    def test_startup_timeout(self):
        with patch("piper_subprocess._worker", stalled):
            with self.assertRaisesRegex(PiperWorkerError, "startup timed out"):
                SubprocessPiper(startup_timeout=0.1)

    def test_missing_voice(self):
        with patch("piper_subprocess._worker", unavailable):
            with self.assertRaisesRegex(PiperWorkerError, "missing voice"):
                SubprocessPiper()

    def test_crash_timeout_and_invalid_audio(self):
        with patch("piper_subprocess._worker", simulated), SubprocessPiper(render_timeout=0.3) as e:
            pipe = StreamingPipeline(synthesizer=e, play_audio=False)
            for phrase, reason in [("Crash.", "disconnected"), ("Hang.", "timed out"),
                                   ("Bad.", "Invalid Piper audio")]:
                with self.assertRaisesRegex(PiperWorkerError, reason):
                    pipe.execute_text_turn(phrase, enable_barge_in=False)
                result = pipe.execute_text_turn("Recovered.", enable_barge_in=False)
                self.assertEqual([c["text"] for c in result["played_chunks"]], ["Recovered."])
        e.close()
        with self.assertRaisesRegex(PiperWorkerError, "closed"):
            e.render("Never.")

    def test_invalid_timeout(self):
        for limit in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SubprocessPiper(render_timeout=limit)
