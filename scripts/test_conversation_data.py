# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline conversation and storage checks. No real macOS actions."""

import argparse
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from detect_speech import listen_and_endpoint

from builtin_tools import create_builtin_tool_registry
from chat_with_ollama import stream_chat_with_tools
from conversational_resumption import ResumptionEngine
from latency_logger import TurnTimingRecord
from run_agent import VoiceAgentCoordinator
from transcript_rag import TranscriptIndexStore, TranscriptRetriever
from turn_predictor import TurnPredictor


class ConversationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = Mock(return_value=(0, "", ""))
        self.registry, self.timers = create_builtin_tool_registry(
            platform_name="darwin", command_runner=self.runner, workspace_root=self.root)
        self.addCleanup(self.timers.shutdown)

    def dispatch(self, name, args, when):
        event = threading.Event()
        def approve(*unused):
            if when == "approval":
                event.set()
            return when != "deny"

        def announce(*unused):
            if when == "indicator":
                event.set()

        call = {"function": {"name": name, "arguments": args}}
        with patch("chat_with_ollama.stream_chat", side_effect=[
            ("", {"tool_calls": [call]}), ("Done", {})]):
            _, meta = stream_chat_with_tools(
                argparse.Namespace(), [], self.registry, return_metadata=True,
                confirm_side_effect=approve, on_tool_start=announce,
                max_tool_steps=0 if when == "limit" else 1, cancel_event=event)
        return meta

    def test_cancellation_before_dispatch(self):
        for name, args in [("open_macos_app", {"app_name": "Safari"}),
                           ("open_web_url", {"url": "https://example.org"}),
                           ("add_macos_reminder", {"title": "Example"})]:
            for when in ("approval", "indicator", "limit", "deny", "approved"):
                with self.subTest(name=name, when=when):
                    self.runner.reset_mock()
                    meta = self.dispatch(name, args, when)
                    self.assertEqual(self.runner.call_count, int(when == "approved"))
                    self.assertEqual(meta["cancelled"], when in ("approval", "indicator"))
                    if meta["cancelled"]:
                        self.assertEqual(meta["history_messages"], [])

    def test_worker_rechecks_cancellation(self):
        event = threading.Event()
        event.set()
        result = self.registry.execute("open_macos_app", {"app_name": "Safari"},
                                       confirmed=True, cancel_event=event)
        self.assertFalse(result.ok)
        self.runner.assert_not_called()

    def test_denied_action_does_not_retry(self):
        call = {"function": {"name": "open_macos_app", "arguments": {"app_name": "Safari"}}}
        approve = Mock(side_effect=[False, True])
        with patch("chat_with_ollama.stream_chat", side_effect=[
            ("", {"tool_calls": [call]}), ("", {"tool_calls": [call]}), ("Done", {})]):
            stream_chat_with_tools(argparse.Namespace(), [], self.registry,
                                   confirm_side_effect=approve)
        approve.assert_called_once()
        self.runner.assert_not_called()

    def test_interrupted_timer_request(self):
        self.dispatch("set_timer", {"duration": 5}, "indicator")
        self.assertEqual(self.timers.list_active(), [])

    def test_timer_cleanup(self):
        with patch("builtin_tools.threading.Timer"):
            a = self.timers.schedule_timer(2)
            b = self.timers.schedule_timer(3)
            self.timers.cancel(timer_id=a.timer_id)
            self.timers._handle_fire(a.timer_id)
            self.timers._handle_fire(b.timer_id)
            self.timers._handle_fire(b.timer_id)
            self.assertEqual(self.timers.pop_expired(), [b])
            self.assertFalse(self.timers.due_event.is_set())
            self.timers.schedule_timer(4)
            self.timers.shutdown()
            self.assertEqual(self.timers.list_active(), [])

    def test_failed_timer_start(self):
        with patch("builtin_tools.threading.Timer") as timer:
            timer.return_value.start.side_effect = RuntimeError("no worker")
            with self.assertRaises(RuntimeError):
                self.timers.schedule_timer(1)
        self.assertFalse(self.timers.list_active())

    def test_fast_endpoint_applies_only_to_current_pause(self):
        for pause in (8, 9):
            # Resume just before the fast cutoff, or reject the first burst as noise.
            with self.subTest(pause=pause):
                vad, stt, stream = Mock(), Mock(), Mock()
                frames = [1] * 10 + [0] * pause + [1] * 10 + [0] * 12 + [1] * 10 + [0] * 25
                stream.__enter__ = Mock()
                stream.__exit__ = Mock()
                stream.read.side_effect = [(np.full((512, 1), v, np.float32), False) for v in frames]
                vad.step.side_effect = lambda block: float(block[0])
                stt.get_partial_transcript.side_effect = ["What time is it?"] + ["I wanted to"] * 50
                stt.finalize.return_value = ("final", 0)
                noise = [(True, {"sfm": 0., "hfer": 0.})] if pause == 9 else []
                with patch("detect_speech.is_impulsive_transient",
                           side_effect=noise + [(False, {})]):
                    result = listen_and_endpoint(
                        vad, audio_stream=stream, streaming_stt=stt, turn_predictor=TurnPredictor(),
                        silence_threshold_ms=800, compact=True)
                assert result is not None
                self.assertEqual(stream.read.call_count, len(frames))
                self.assertFalse(result[1]["turn_predicted_fast"])

    def test_history_and_reset(self):
        agent = object.__new__(VoiceAgentCoordinator)
        agent.max_history_turns = 1
        agent.history = []
        agent.resumption_engine = ResumptionEngine()
        agent._append_history_turn("old", "old", tool_exchange=[{"role": "tool", "content": "old"}])
        agent._append_history_turn("new", "new")
        self.assertEqual([m["role"] for m in agent.history], ["user", "assistant"])
        agent.resumption_engine.capture_interruption(1, "one two three", "one")
        agent.reset_history()
        self.assertIsNone(agent.resumption_engine.active_envelope)
        self.assertFalse(agent.history)
        predictor = TurnPredictor()
        self.assertFalse(predictor.is_syntactically_complete("I wanted to")[0])
        self.assertTrue(predictor.is_syntactically_complete("What time is it?")[0])

    def test_private_metadata(self):
        record = TurnTimingRecord("s", "t", "now", metadata={
            "disfluency": {"original_text": "private", "repair": "private", "confidence": .9},
            "tool_calls_executed": [{"tool": "read_clipboard", "summary": "private", "error": "private"}],
            "stream_error": "private"})
        data = record.to_dict()
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual(data["metadata"]["disfluency"]["confidence"], .9)
        self.assertIn("private", json.dumps(record.to_dict(include_transcripts=True)))

    def test_workspace_search_scope(self):
        for name in ("notes.md", "transcripts/test.txt", "local-data/draft.md",
                     "logs/session.txt", ".hidden.md", "PROJECT_HANDOFF_PROMPT.md",
                     "commit_commands.txt", "specifics.md", "todo.md"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("orchard")
        result = self.registry.execute("search_workspace_notes", {"query": "orchard"})
        self.assertEqual(result.output["total_matches"], 1)

    def test_index_releases_connections(self):
        store = TranscriptIndexStore(self.root / "test.db")
        for phase in ("write", "read", "rollback", "setup"):
            conn = sqlite3.connect(store.db_path)
            self.addCleanup(conn.close)
            with self.subTest(phase=phase), patch("transcript_rag.sqlite3.connect", return_value=conn):
                if phase == "write":
                    store.index_recording("test", [{"text": "orchard", "chunk_index": 1}])
                elif phase == "read":
                    self.assertEqual(len(store.list_sources()), 1)
                elif phase == "rollback":
                    with self.assertRaises(ValueError):
                        store.update_embeddings("test", {1: [1., 0.], 2: [0., 1.]}, embedding_model="example")
                else:
                    with patch.object(store, "_init_schema", side_effect=sqlite3.OperationalError):
                        with self.assertRaises(sqlite3.OperationalError):
                            store.index_recording("test", [{"text": "new"}])
                with self.assertRaises(sqlite3.ProgrammingError):
                    conn.execute("SELECT 1")

    def test_index_update_is_atomic(self):
        store = TranscriptIndexStore(self.root / "test.db")
        store.index_recording("test", [{"text": "orchard", "chunk_index": 1}])
        with self.assertRaises(ValueError):
            store.update_embeddings("test", {1: [1., 0.], 2: [0., 1.]}, embedding_model="example")
        self.assertEqual(store.list_sources()[0].embedded_chunk_count, 0)
        retriever = TranscriptRetriever(store)
        self.assertTrue(retriever.search("orchard", use_ollama_embed=False).hits)
        store.delete_source("test")
        self.assertFalse(retriever.search("orchard", use_ollama_embed=False).hits)

    def test_invalid_timing_does_not_replace_source(self):
        store = TranscriptIndexStore(self.root / "test.db")
        store.index_recording("test", [{"text": "original"}])
        for start, end in [(-1., 1.), (1., 0.), (0., float("inf")), (0., float("nan"))]:
            with self.assertRaises(ValueError):
                store.index_recording("test", [{"text": "bad", "start_sec": start, "end_sec": end}])
        self.assertEqual(store.get_chunks("test")[0].text, "original")
