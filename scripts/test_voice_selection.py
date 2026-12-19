# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Verify voice routing and sample-rate handling without models or playback."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import run_agent
import run_benchmark
from audio_dsp import resample_to_16k
from compare_chunking_modes import benchmark_chunker_mode
from streaming_pipeline import DEFAULT_VOICE_MODEL
from synthesize_speech import DEFAULT_MODEL_PATH


class VoiceSelectionTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_MODEL_PATH, Path(__file__).resolve().parents[1] / "models/piper/cori-med.onnx")
        self.assertEqual(DEFAULT_VOICE_MODEL, DEFAULT_MODEL_PATH)
        self.assertEqual(run_agent.DEFAULT_PIPER_MODEL, DEFAULT_MODEL_PATH)
        self.assertEqual(run_benchmark.DEFAULT_PIPER_MODEL, DEFAULT_MODEL_PATH)

    def test_live_default(self):
        with patch.object(sys, "argv", ["agent", "--live"]), patch.object(
            run_agent, "VoiceAgentCoordinator"
        ) as coordinator:
            run_agent.main()
            self.assertEqual(coordinator.call_args.kwargs["piper_model_path"], DEFAULT_MODEL_PATH)

    def test_live_override(self):
        with patch.object(sys, "argv", ["agent", "--live", "--piper-model", "other.onnx"]), \
                patch.object(run_agent, "VoiceAgentCoordinator") as coordinator:
            run_agent.main()
            self.assertEqual(coordinator.call_args.kwargs["piper_model_path"], Path("other.onnx"))

    def test_benchmark_override(self):
        with patch.object(sys, "argv", ["benchmark", "--piper-model", "other.onnx"]), \
                patch.object(run_benchmark, "run_benchmark") as benchmark:
            run_benchmark.main()
            self.assertEqual(benchmark.call_args.kwargs["piper_model"], Path("other.onnx"))

    def test_voice_rate(self):
        voice = MagicMock()
        for rate in (16000, 22050, 24000):
            with self.subTest(rate=rate):
                voice.config.sample_rate = rate
                audio = np.ones(rate, dtype=np.float32)
                voice.synthesize.return_value = [MagicMock(audio_float_array=audio)]
                result = benchmark_chunker_mode("Hello.", voice, enable_phrase=True)
                self.assertEqual(result["audio_duration_sec"], 1.0)
                self.assertEqual(len(resample_to_16k(audio, rate)), 16000)


if __name__ == "__main__":
    unittest.main()
