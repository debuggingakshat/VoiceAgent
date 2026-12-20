# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import numpy as np
from benchmark_pairs import prepare_services, MutedOutput, StandardSoundDeviceBackend
from report_pairs import METRICS, distribution, export_rows, group, public_row


class PairTests(unittest.TestCase):
    def setUp(self):
        self.base: dict[str, Any] = {k: 1.0 for k in METRICS}
        self.base.update(dict(id=1, warmup=False, streaming=False, order=1, estimated_onset_ms=5.,
                              model="qwen3:4b-instruct", silence_ms=800, input_sha256="a"*64, manifest_sha256="b"*64,
                              input_voice={"model": "unknown"}, reply_voice=dict(model="c", model_sha256="d"*64, config_sha256="e"*64)))
        self.stream = dict(self.base, streaming=True, order=2)

    def test_mixed_settings_and_malformed_measurements(self):
        for changes in (dict(silence_ms=1216), dict(model="other"), dict(manifest_sha256="f"*64)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                group([self.base, self.stream, dict(self.base, id=2, **changes),
                       dict(self.stream, id=2, **changes)])
        for changes in (dict(stt_ms=True), dict(engine="other"), dict(warmup=0),
                        dict(output_tokens=-1), dict(input_sha256="bad")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                group([self.base, dict(self.stream, **changes)])
        with self.assertRaises(ValueError):
            public_row(dict(self.base, error="failed", cached_tokens=-1))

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

    def test_custom_voice_names_are_private(self):
        row = dict(self.base, input_voice={"model": "/private/customer.onnx"},
                   reply_voice=dict(self.base["reply_voice"], model="private.onnx"))
        safe = public_row(row)
        self.assertNotIn("private", str(safe))
        self.assertEqual(safe["input_voice"]["model"], "custom")
        self.assertEqual(safe["reply_voice"]["model_sha256"], "d" * 64)

    def test_export_checks_voice_before_redaction(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "report.jsonl"
            left = dict(self.base, input_voice={"model": "first.onnx"})
            right = dict(self.stream, input_voice={"model": "second.onnx"})
            with self.assertRaisesRegex(ValueError, "Unmatched input_voice"):
                export_rows([left, right], output)
            self.assertFalse(output.exists())

    def test_invalid_export_leaves_no_partial_file(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "report.jsonl"
            for field in ("id", "load_ms", "model", "engine", "input_sha256",
                          "early_cutoff", "output_tokens", "endpoint_ms"):
                bad = dict(self.stream, warmup=True, error="failure", **{field: "private"})
                with self.subTest(field=field), self.assertRaises(ValueError):
                    export_rows([self.base, self.stream, dict(self.base, warmup=True), bad], output)
                self.assertFalse(output.exists())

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
