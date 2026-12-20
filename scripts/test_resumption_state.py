# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import Mock, patch

import numpy as np

import run_agent as agent
from conversational_resumption import ResumptionEngine
from text_chunker import is_stall_phrase


class ResumptionStateTests(unittest.TestCase):
    def test_pause_or_question(self):
        for phrase in ("Yeah, but hold on.", "Okay, wait please", "Hold on a second"):
            self.assertTrue(is_stall_phrase(phrase))
        for phrase in ("Wait, why?", "Stop the timer", "Yeah, but hold on, what time?"):
            self.assertFalse(is_stall_phrase(phrase))

    def test_repeated_interruption(self):
        engine = ResumptionEngine()
        engine.capture_interruption(1, "We will review the schedule.", "We will review")
        first = engine.build_resumption_text()
        assert first
        saved = engine.active_envelope
        assert saved
        engine.recapture(saved, "As I was— [interrupted]", 2, "barge_in")
        self.assertEqual(engine.build_resumption_text(), first)
        cut = engine.recapture(saved, "As I was saying, We will review the", 3, "barge_in")
        self.assertEqual(cut.spoken_reply, "We will review the")
        self.assertEqual(cut.unspoken_residual, "schedule.")
        self.assertEqual(engine.build_resumption_text(), first)

    def test_restart_boundaries(self):
        engine = ResumptionEngine()
        for heard, rest, expected in [
            ("Four gas giants. The", "planets are Mercury and Venus.", "The planets are Mercury and Venus."),
            ("Four gas giants.", "The planets are Mercury.", "The planets are Mercury."),
            ("Jupiter is the largest planet in our solar system, and it has more than ninety",
             "moons.", "it has more than ninety moons."),
            ("One two three four five six seven eight nine ten eleven twelve thirteen",
             "more.", "nine ten eleven twelve thirteen more."),
            ("We met Dr. Jones", "at noon.", "We met Dr. Jones at noon."),
            ("It costs 2,900", "dollars.", "It costs 2,900 dollars."),
            ("One two three four five six seven eight nine ten eleven twelve",
             "more.", "One two three four five six seven eight nine ten eleven twelve more."),
        ]:
            with self.subTest(heard=heard):
                engine.capture_interruption(1, heard + " " + rest, heard + "— [interrupted]")
                self.assertEqual(engine.build_resumption_text(), "As I was saying, " + expected)

    def test_repeat_across_sentence_keeps_original_progress(self):
        engine = ResumptionEngine()
        full = "Four gas giants. The planets are Mercury and Venus."
        cut = engine.capture_interruption(1, full, "Four gas giants. The")
        retry = engine.recapture(cut, "As I was saying, The planets are", 2, "barge_in")
        self.assertEqual(retry.spoken_reply, "Four gas giants. The planets are")
        self.assertEqual(retry.unspoken_residual, "Mercury and Venus.")
        self.assertEqual(engine.build_resumption_text(), "As I was saying, The planets are Mercury and Venus.")
        for fragment in ("[interrupted before speaking]", "As I was", "As I was saying, The", "wrong"):
            self.assertIs(engine.recapture(retry, fragment, 3, "barge_in"), retry)

    def test_custom_fallback_and_uncertain_alignment(self):
        engine = ResumptionEngine(anchor_word_count=2)
        full = "One two three four five six seven eight nine ten eleven twelve thirteen more."
        engine.capture_interruption(1, full, full.rsplit(" ", 1)[0])
        self.assertEqual(engine.build_resumption_text(preamble=""), "twelve thirteen more.")
        engine.capture_interruption(2, full, "One wrong")
        self.assertEqual(engine.build_resumption_text(preamble=""), full)

    def test_punctuation_and_repeated_words(self):
        engine = ResumptionEngine()
        end = engine.capture_interruption(1, "All done!", "All done— [interrupted]")
        self.assertFalse(end.has_residual())
        cut = engine.capture_interruption(2, "We go, we go again.", "We go we go")
        self.assertEqual(cut.unspoken_residual, "again.")

    def test_hold_retry_resume_and_topic_change(self):
        backend = Mock()
        backend.is_running.return_value = True
        with patch.object(agent, "load_piper_voice"), patch.object(agent, "SileroVAD"), \
                patch.object(agent, "transcribe", return_value=("", 0, "stub")), \
                patch.object(agent, "LatencyLogger"), patch.object(agent, "StreamingPipeline") as pipeline_cls:
            a = agent.VoiceAgentCoordinator(audio_backend=backend, calibrate_ambient=False)
        pipeline = pipeline_cls.return_value
        engine = a.resumption_engine
        saved = engine.capture_interruption(1, "We will review the schedule.", "We will review")
        a._append_history_turn("What will we review?", "We will review")
        text = engine.build_resumption_text()
        pipeline.execute_text_turn.side_effect = [
            {}, RuntimeError("playback unavailable"),
            dict(assistant_reply=text, samples_played_total=75, interrupted=True,
                 spoken_reply="As I was saying, We will review the— [interrupted]"),
            dict(assistant_reply=text, samples_played_total=100, spoken_reply=text),
        ]

        def turn(words):
            meta = dict(stream_text=words, audio_duration_sec=1, endpoint_delay_ms=300)
            with patch.object(agent, "listen_and_endpoint", return_value=(np.zeros(512), meta)):
                self.assertTrue(a.run_turn())

        a.carryover_audio_frames = [np.zeros(512)]
        turn("Yeah, but hold on.")
        self.assertIs(engine.active_envelope, saved)
        self.assertEqual(len(a.history), 2)
        turn("Continue.")
        self.assertEqual(a.history[-1]["content"], "We will review")
        self.assertIs(engine.active_envelope, saved)
        turn("Go on.")
        self.assertEqual(a.history[-1]["content"], "We will review the")
        self.assertEqual(len(a.history), 2)
        turn("Continue.")
        self.assertIsNone(engine.active_envelope)
        self.assertEqual(pipeline.execute_text_turn.call_args.kwargs["text"], text)
        pipeline.execute_turn.assert_not_called()
        self.assertEqual(a.history, [
            {"role": "user", "content": "What will we review?"},
            {"role": "assistant", "content": "We will review the schedule."},
        ])
        engine.capture_interruption(5, "Back to the meeting.", "Back")
        pipeline.execute_turn.side_effect = RuntimeError("offline")
        turn("What is the weather?")
        pipeline.execute_turn.assert_called_once()
        self.assertIsNone(engine.active_envelope)

    def test_followup_receives_resumed_detail_at_history_limit(self):
        backend = Mock()
        backend.is_running.return_value = True
        with patch.object(agent, "load_piper_voice"), patch.object(agent, "SileroVAD"), \
                patch.object(agent, "transcribe", return_value=("", 0, "stub")), \
                patch.object(agent, "LatencyLogger"), patch.object(agent, "StreamingPipeline") as factory:
            a = agent.VoiceAgentCoordinator(audio_backend=backend, calibrate_ambient=False,
                                            max_history_turns=3)
        self.addCleanup(a.close)
        pipeline = factory.return_value
        story = "Milo trotted to the garden, chasing a butterfly."
        a._append_history_turn("Earlier question", "Earlier answer")
        a._append_history_turn("Tell a story about Milo the dog.", "Milo trotted")
        a.resumption_engine.capture_interruption(2, story, "Milo trotted")
        resumed = a.resumption_engine.build_resumption_text()
        pipeline.execute_text_turn.side_effect = [
            {}, dict(assistant_reply=resumed, spoken_reply=resumed, samples_played_total=100)
        ]
        pipeline.execute_turn.side_effect = [
            dict(assistant_reply=reply, spoken_reply=reply, samples_played_total=100)
            for reply in ("A dog.", "Milo.", "A butterfly.")
        ]
        for words in ("Stop.", "Continue.", "What animal was Milo?", "What was his name?",
                      "What was he chasing?"):
            meta = dict(stream_text=words, audio_duration_sec=1, endpoint_delay_ms=300)
            with patch.object(agent, "listen_and_endpoint", return_value=(np.zeros(512), meta)):
                self.assertTrue(a.run_turn())
        messages = pipeline.execute_turn.call_args.args[1]
        self.assertEqual(len(messages), 7)
        self.assertEqual(messages[1], {"role": "assistant", "content": story})
        self.assertEqual(messages[-1]["content"], "What was he chasing?")
