# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transcript_rag import TranscriptRetriever, build_rag_turn_prompt, resolve_kb_target


class TranscriptSources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "index.db"
        self.enterContext(patch("transcript_rag.embed_recording_if_available", return_value=None))

    def test_subtitle_times(self):
        for ext, header, sep in (("srt", "1", ","), ("vtt", "WEBVTT\n\nNOTE ignored\n\nlabel", ".")):
            path = self.root / f"speech.{ext}"
            path.write_text(f"{header}\n00:07:43{sep}125 --> 00:07:48{sep}750\nBudget was\n42 dollars.")
            store, key, _ = resolve_kb_target(path, db_path=self.db)
            chunk, = store.get_chunks(key)
            self.assertEqual((chunk.start_sec, chunk.end_sec, chunk.text),
                             (463.125, 468.75, "Budget was 42 dollars."))
            report = TranscriptRetriever(store).search("budget", source_file=key, use_ollama_embed=False)
            prompt, _ = build_rag_turn_prompt("budget", report)
            self.assertIn("7 minutes 43 seconds", prompt)
            self.assertNotIn("14 minutes", prompt)

    def test_invalid_subtitles(self):
        path = self.root / "bad.srt"
        path.write_text("1\nbroken --> timing\nText")
        with self.assertRaises(ValueError):
            resolve_kb_target(path, db_path=self.db)

    def test_same_name_and_edits(self):
        for folder in ("one", "two"):
            path = self.root / folder / "shared.txt"
            path.parent.mkdir()
            path.write_text(f"[01:02] {folder}\ncontinued\n[01:05] Next")
            store, key, _ = resolve_kb_target(path, db_path=self.db)
            self.assertEqual([c.text for c in store.get_chunks(key)], [folder + " continued", "Next"])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            resolve_kb_target("shared.txt", db_path=self.db)
        with self.assertRaises(FileNotFoundError):
            resolve_kb_target(self.root / "missing/shared.txt", db_path=self.db)
        path.write_text("Revised")
        store, key, _ = resolve_kb_target(path, db_path=self.db)
        self.assertEqual([c.text for c in store.get_chunks(key)], ["Revised"])
