# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Verify isolation and cleanup when overlapping bursts fall back to the CLI."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np

import transcribe_audio as stt


class FallbackTests(unittest.TestCase):
    def test_overlapping_bursts_and_failed_cli(self):
        ready = Barrier(2, timeout=5)
        paths = []
        clips = [np.full(512, level, dtype=np.float32) for level in (0.1, 0.2)]
        expected = [stt.audio_array_to_pcm16_wav_bytes(x, sample_rate=16000) for x in clips]

        def cli(path, *, timeout):
            paths.append(path)
            ready.wait()
            if path.read_bytes() == expected[0]:
                raise RuntimeError("CLI failed")
            self.assertEqual(path.read_bytes(), expected[1])
            return "Stop."

        with patch.object(stt, "transcribe_via_server", side_effect=ConnectionRefusedError), \
                patch.object(stt, "transcribe_via_cli", side_effect=cli), \
                ThreadPoolExecutor(max_workers=2) as pool:
            first, second = [pool.submit(stt.transcribe, x, autostart_server=False) for x in clips]
            with self.assertRaisesRegex(RuntimeError, "CLI failed"):
                first.result()
            self.assertEqual(second.result()[0], "Stop.")
        self.assertEqual(len(set(paths)), 2)
        self.assertFalse(any(path.exists() for path in paths))


if __name__ == "__main__":
    unittest.main()
