# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import chat_with_ollama as chat
import run_agent as agent
import transcribe_file as files


class CompactTests(unittest.TestCase):
    def test_hidden_tokens_still_reach_synthesis(self):
        args = Namespace(model="test", endpoint="http://localhost", system="", keep_alive="1m",
                         timeout=1, compact=True)
        tokens = []
        with patch.object(chat, "urlopen") as request, redirect_stdout(StringIO()) as out:
            request.return_value.__enter__.return_value = [
                b'{"message":{"content":"Hello"},"done":false}', b'{"done":true}'
            ]
            reply = chat.stream_chat(args, [], on_token=tokens.append)
        self.assertEqual(reply, "Hello")
        self.assertEqual(tokens, ["Hello"])
        self.assertEqual(out.getvalue(), "")

    def test_only_played_text_is_displayed(self):
        with redirect_stdout(StringIO()) as out:
            agent.print_compact_reply(dict(spoken_reply="Hello— [interrupted]", assistant_reply="Hello there"))
            agent.print_compact_reply(dict(pre_playback_collision=True, spoken_reply="Hidden"))
            agent.print_compact_reply(dict(spoken_reply="[interrupted before speaking]"))
        self.assertEqual(out.getvalue().split(), ["Assistant", "Hello"])

    def test_ordinary_scorecard_remains_available(self):
        with redirect_stdout(StringIO()) as out:
            agent.print_turn_scorecard("A", 1, False, 1, "stub", 1, "stub", 1, None, compact=True)
            self.assertEqual(out.getvalue(), "")
            agent.print_turn_scorecard("B", 1, False, 1, "stub", 1, "stub", 1, None)
        self.assertIn("B Latency Scorecard", out.getvalue())

    def test_file_output_keeps_partial_status_and_filtered_count(self):
        result = Mock(source_path=Path("private/meeting.wav"), interrupted=True, completed_chunks=1,
                      total_chunks=2, chunks=[Mock(was_filtered=True)], word_count=0)
        lines = []
        with patch.object(files, "format_transcription_output", return_value=""):
            files.present_transcription_result(result, output_fn=lines.append, compact=True)
        self.assertIn("Partial · 1/2 chunks · 1 filtered", lines[-1])
        self.assertNotIn("private/", "".join(lines))

    def test_compact_preserves_confirmation_and_failure(self):
        coordinator = agent.VoiceAgentCoordinator.__new__(agent.VoiceAgentCoordinator)
        coordinator.compact = True
        coordinator.stream_tts = False
        coordinator.piper_voice = Mock()
        coordinator.piper_voice.synthesize.return_value = []
        coordinator.piper_voice.config.sample_rate = 22050
        with redirect_stdout(StringIO()) as out:
            allowed = coordinator.request_side_effect_confirmation(
                "open_macos_app", {"app_name": "Safari"}, active_backend=Mock()
            )
        self.assertFalse(allowed)
        self.assertIn("Confirmation Required", out.getvalue())
        self.assertIn("Cancelled", out.getvalue())

    def test_interruption_and_resume_keep_telemetry(self):
        backend = Mock()
        backend.is_running.return_value = True
        with redirect_stdout(StringIO()) as out, patch.object(agent, "load_piper_voice"), \
                patch.object(agent, "SileroVAD"), patch.object(agent, "LatencyLogger") as logger, \
                patch.object(agent, "transcribe", return_value=("", 0, "stub")), \
                patch.object(agent, "StreamingPipeline") as factory:
            a = agent.VoiceAgentCoordinator(audio_backend=backend, calibrate_ambient=False,
                                             compact=True, enable_tools=False)
            self.addCleanup(a.close)
            pipeline = factory.return_value
            pipeline.execute_turn.return_value = dict(
                assistant_reply="Milo went to the garden.", spoken_reply="Milo went",
                samples_played_total=100, interrupted=True,
            )
            for words in ("Tell me a story.", "Continue."):
                meta = dict(stream_text=words, audio_duration_sec=1, endpoint_delay_ms=300)
                with patch.object(agent, "listen_and_endpoint", return_value=(Mock(), meta)):
                    self.assertTrue(a.run_turn())
                if words == "Tell me a story.":
                    self.assertIn("Playback interrupted", out.getvalue())
                    self.assertNotIn("garden", out.getvalue())
                    text = a.resumption_engine.build_resumption_text()
                    pipeline.execute_text_turn.return_value = dict(
                        assistant_reply=text, spoken_reply=text, samples_played_total=100,
                    )
            self.assertIn("Resuming saved reply", out.getvalue())
            self.assertIn("garden", out.getvalue())
            self.assertNotIn("Scorecard", out.getvalue())
            self.assertEqual(logger.return_value.new_turn.return_value.finish.call_count, 2)
            meta = dict(stream_text="Goodbye.", audio_duration_sec=1, endpoint_delay_ms=300)
            with patch.object(agent, "listen_and_endpoint", return_value=(Mock(), meta)):
                self.assertFalse(a.run_turn())
            self.assertNotIn("Exit command detected", out.getvalue())
            self.assertEqual(logger.return_value.new_turn.return_value.finish.call_count, 3)
