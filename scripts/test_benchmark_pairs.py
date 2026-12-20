# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
from benchmark_pairs import prepare_services, MutedOutput, StandardSoundDeviceBackend
from report_pairs import METRICS, distribution, group, public_row


class PairTests(unittest.TestCase):
    def setUp(self):
        self.base: dict[str, Any] = {k: 1.0 for k in METRICS}
        self.base.update(dict(id=1, warmup=False, streaming=False, order=1, estimated_onset_ms=5.,
                              model="qwen", silence_ms=800, input_sha256="a", manifest_sha256="b",
                              input_voice={"model": "unknown"}, reply_voice=dict(model="c", model_sha256="d", config_sha256="e")))
        self.stream = dict(self.base, streaming=True, order=2)

    def test_incomplete_or_inconsistent(self):
        for rows in ([self.base], [self.base, self.base],
                     [self.base, dict(self.stream, input_sha256="wrong")],
                     [self.base, dict(self.stream, estimated_onset_ms=6)]):
            with self.assertRaises(ValueError):
                group(rows)

    def test_exclusions_and_export(self):
        for failure in (dict(error="private path"), dict(early_cutoff=True)):
            self.assertEqual(group([self.base, dict(self.stream, **failure)]), ([], [1]))
        safe = public_row(dict(self.base, error="private path", transcript="private", reply="private"))
        self.assertNotIn("private", str(safe))
        self.assertEqual(distribution(range(1, 21)), (10.5, 19))

    @patch("benchmark_pairs.warm_ollama_model")
    @patch("benchmark_pairs.get_default_server_manager")
    def test_service_errors(self, manager, warm):
        manager.return_value.ensure_running.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Whisper"):
            prepare_services()
        warm.assert_not_called()
        manager.return_value.ensure_running.return_value = True
        warm.return_value.reachable = True
        warm.return_value.error = "missing model"
        with self.assertRaisesRegex(RuntimeError, "Ollama.*missing model"):
            prepare_services()
        warm.return_value.error = ""
        prepare_services()

    def test_muted_callback(self):
        backend = MutedOutput(sample_rate=16000)
        out = np.zeros((64, 1))
        out[16] = .01
        with patch.object(StandardSoundDeviceBackend, "_render"), patch("time.perf_counter", return_value=10):
            backend._render(out, 64, None, type("Status", (), {"output_underflow": False})())
        self.assertEqual(backend.onset, 10.001)
        self.assertFalse(out.any())
