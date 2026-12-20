# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import benchmark_streaming_stt as streaming
import benchmark_turn_prediction as prediction
import compare_chunking_modes as chunking
import compare_stt_engines as engines


class ReportTests(unittest.TestCase):
    def test_partial_agreement(self):
        rows = [dict(cli_latency_ms=5, server_latency_ms=3, batch_latency_ms=5, streaming_latency_ms=3,
                     delta_ms=2, transcripts_match=match) for match in (True, False)]
        for module in (engines, streaming):
            with self.subTest(module=module), redirect_stdout(StringIO()) as output:
                module.print_statistical_summary(rows)
                self.assertIn("50.0%", output.getvalue())

    def test_empty_or_partial_transcript_is_not_agreement(self):
        for text in ("", "stop", "stop talking"):
            with self.subTest(text=text), patch.object(engines, "get_default_server_manager"), \
                 patch.object(engines, "transcribe", return_value=("stop talking", 1, "server")), \
                 patch.object(engines, "transcribe_via_cli", create=True, return_value=text):
                rows = engines.run_stt_comparison([("1", "test", Path(__file__))])
                self.assertEqual(rows[0]["transcripts_match"], text == "stop talking")

    def test_no_component_overwrites(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "previous.jsonl"
            for module, runner in ((engines, "run_stt_comparison"), (streaming, "run_comparison"),
                                   (prediction, "run_turn_benchmark"), (chunking, "run_phrase_benchmark")):
                log.write_text("previous")
                with (
                    self.subTest(module=module),
                    patch("sys.argv", ["bench", "--log-file", str(log)]),
                    patch.object(module, "load_piper_voice", create=True),
                    patch.object(module, "SileroVAD", create=True),
                    patch.object(module, runner, return_value=[{}]),
                    patch.object(module, "print_statistical_summary"),
                    self.assertRaises(SystemExit),
                ):
                    module.main()
                self.assertEqual(log.read_text(), "previous")

    def test_incomplete_stream_is_not_a_timed_result(self):
        with (
            patch.object(streaming.wave, "open") as source,
            patch.object(streaming, "transcribe", return_value=("stop", 1, "server")),
            patch.object(streaming, "StreamingSTT") as factory,
            patch.object(streaming.time, "sleep"),
        ):
            wav = source.return_value.__enter__.return_value
            wav.getframerate.return_value = 16000
            wav.getsampwidth.return_value = 2
            wav.getnchannels.return_value = 1
            wav.readframes.return_value = bytes(1024)
            worker = factory.return_value
            worker.finalize.return_value = ("", 3000)
            worker.finalize_checked.return_value = (None, 3000)
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                streaming.run_comparison([("1", "test", Path(__file__))])
            worker.close.assert_called_once()

    def test_regression_sign(self):
        row = dict(cli_latency_ms=5, server_latency_ms=6, batch_latency_ms=5, streaming_latency_ms=6,
                   delta_ms=-1, transcripts_match=False)
        for module in (engines, streaming):
            with self.subTest(module=module), redirect_stdout(StringIO()) as output:
                module.print_statistical_summary([row])
                self.assertIn("(-20.0%)", output.getvalue())

    def test_fast_prediction_expires_when_speech_resumes(self):
        from unittest.mock import Mock
        vad = Mock()
        vad.step.side_effect = [0.0]*26 + [1.0]*3 + [0.0]*8 + [1.0]*3 + [0.0]*25
        with (
            patch.object(prediction.wave, "open") as source,
            patch.object(prediction, "StreamingSTT") as factory,
            patch.object(prediction.time, "sleep"),
            patch.object(prediction.TurnPredictor, "evaluate_turn") as evaluate,
        ):
            wav = source.return_value.__enter__.return_value
            wav.getframerate.return_value = 16000
            wav.getsampwidth.return_value = 2
            wav.getnchannels.return_value = 1
            wav.readframes.return_value = bytes(66*1024)
            evaluate.side_effect = [(True, 1, "complete")] + [(False, 0, "wait")]*20
            worker = factory.return_value
            worker.finalize.return_value = ("hello", 1)
            worker.finalize_checked.return_value = ("hello", 1)
            row = prediction.simulate_turn_endpointing(Path("fixture.wav"), vad)
            self.assertEqual(vad.step.call_count, 65)
            self.assertEqual(row["endpoint_delay_ms"], 800)
            self.assertFalse(row["turn_predicted_fast"])
            worker.close.assert_called_once()
