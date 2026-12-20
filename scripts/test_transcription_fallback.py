# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Verify isolation and cleanup when overlapping bursts fall back to the CLI."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from threading import Barrier
from urllib.error import HTTPError
import unittest
from unittest.mock import patch

import numpy as np

import transcribe_audio as stt


class FallbackTests(unittest.TestCase):
    def test_health_requires_ready_status(self):
        manager = stt.WhisperServerManager()
        with patch.object(stt, "urlopen") as request:
            read = request.return_value.__enter__.return_value.read
            for body in [b"{}", b"not json", b'{"status":"loading model"}']:
                read.return_value = body
                self.assertFalse(manager.is_running())
            read.return_value = b'{"status":"ok"}'
            self.assertTrue(manager.is_running())
            self.assertEqual(request.call_args.args[0].full_url, "http://127.0.0.1:8080/health")
            request.side_effect = HTTPError(manager.url, 404, "missing", Message(), None)
            self.assertFalse(manager.is_running())

    def test_unready_service_does_not_receive_audio(self):
        with patch.object(stt, "get_default_server_manager") as get, \
                patch.object(stt, "transcribe_via_server") as post, \
                patch.object(stt, "transcribe_via_cli", return_value="Hello."):
            get.return_value.ensure_running.return_value = False
            self.assertEqual(stt.transcribe(np.zeros(512))[0], "Hello.")
            with self.assertRaises(ConnectionRefusedError):
                stt.transcribe(np.zeros(512), allow_cli_fallback=False)
            post.assert_not_called()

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
