# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import compare_benchmarks as comparison


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        results = Path(__file__).resolve().parents[1] / "benchmark/results"
        self.base = comparison.load_jsonl(results / "task1_baseline.jsonl")
        self.opt = comparison.load_jsonl(results / "task1_streaming_optimized.jsonl")

    def render(self, rows):
        output = StringIO()
        with patch.object(comparison, "load_jsonl", side_effect=[self.base, rows]), redirect_stdout(output):
            comparison.compare_datasets(Path("base"), Path("opt"))
        return output.getvalue()

    def test_historical_cutoffs_visible(self):
        output = self.render(self.opt)
        self.assertIn("turn_12", output)
        self.assertIn("turn_13", output)
        self.assertNotIn("Matched 800", output)

    def test_incompatible_runs(self):
        first = self.opt[0]
        for rows in (self.opt[:-1], self.opt * 2, self.opt[::-1], self.base,
                     [dict(first, run_id="different"), *self.opt[1:]],
                     [dict(first, durations_ms={}), *self.opt[1:]],
                     [dict(first, metadata=dict(first["metadata"], input_sha256="a"*64)), *self.opt[1:]]):
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                self.render(rows)

    def test_turn_table_units_and_single_turn(self):
        from run_benchmark import print_benchmark_report
        row = dict(id=1, category="sample", truncated_early=False, cold_start=True,
                   endpoint_delay_ms=800, stt_ms=10, llm_ttft_ms=11, llm_total_ms=20,
                   tts_ttfa_ms=30, total_ms=860)
        with redirect_stdout(StringIO()) as output:
            print_benchmark_report([row])
        self.assertIn("800.0ms |", output.getvalue())
        self.assertNotIn("0.00s |", output.getvalue())
