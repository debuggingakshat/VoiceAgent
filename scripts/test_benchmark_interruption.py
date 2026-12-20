# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import benchmark_interruption as bench


class InterruptionBenchmarkTests(unittest.TestCase):
    def trial(self, probability, expected, underflow=False):
        vad = Mock()
        vad.step.return_value = probability
        stream = Mock(active=True)

        def create(**settings):
            def start():
                settings["callback"](np.empty((1024, 1)), 1024, None, Mock(output_underflow=underflow))
            stream.start.side_effect = start
            return stream

        with patch.object(bench.sd, "OutputStream", side_effect=create), patch.object(bench.time, "sleep"):
            row = bench.run_interruption_trial(
                "test", "hello", np.ones(4096), np.ones(2049), 0, vad, 16000, expect_abort=expected
            )
        stream.close.assert_called_once()
        return row

    def test_zero_clock_origin(self):
        with patch.object(bench.time, "perf_counter", return_value=0.0):
            self.assertEqual(self.trial(1, True)["vad_to_abort_return_ms"], 0.0)

    def test_existing_log_rejected_before_loading(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "results.jsonl"
            log.write_text("previous")
            with patch.object(bench.sys, "argv", ["bench", "--log-file", str(log)]), \
                 patch.object(bench, "load_piper_voice", side_effect=AssertionError), \
                 self.assertRaises(SystemExit):
                bench.main()
            self.assertEqual(log.read_text(), "previous")

    def test_partial_frame_qualifies(self):
        row = self.trial(1, True)
        self.assertEqual(row["frames_evaluated"], 5)
        self.assertTrue(row["passed"])

    def test_underflow_invalidates_success(self):
        self.assertFalse(self.trial(1, True, underflow=True)["valid"])

    def test_false_abort_fails(self):
        self.assertFalse(self.trial(1, False)["passed"])

    def test_short_run_preserves_miss_and_exits_nonzero(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "results.jsonl"
            stimuli = dict(passages={key: ("test", []) for key in ("short_car", "medium_plane", "long_jupiter")},
                           stimulus_wait=[], transient_click=[])
            with (
                patch.object(bench.sys, "argv", ["bench", "--trials", "1", "--log-file", str(log)]),
                patch.object(bench, "load_piper_voice"),
                patch.object(bench, "SileroVAD"),
                patch.object(bench, "prepare_stimuli", return_value=stimuli),
                patch.object(bench, "run_interruption_trial", side_effect=lambda **kw: dict(
                    expected_abort=kw["expect_abort"], interrupted=False, valid=True,
                    passed=not kw["expect_abort"], vad_to_abort_return_ms=None)),
                patch("builtins.print"),
                self.assertRaises(SystemExit),
            ):
                bench.main()
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row["passed"] for row in rows], [False, True, True])
