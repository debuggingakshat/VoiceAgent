# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from audio_chunker import ChunkPlan, SpeechChunk
import transcribe_file as files


class TranscriptTests(unittest.TestCase):
    def test_repeated_exports_keep_previous_files(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "meeting.srt"
            first = files.save_transcript_txt("first", path)
            second = files.save_transcript_txt("second", path)
            self.assertEqual(first.read_text(), "first\n")
            self.assertEqual(second.name, "meeting_2.srt")
            self.assertEqual(second.read_text(), "second\n")

    def test_duplicate_filter_resets_after_long_pause(self):
        chunks = [
            SpeechChunk(i, t * 16000, (t + 1) * 16000, t, t + 1, 1, gap)
            for i, (t, gap) in enumerate([(0, 0), (1, 0), (2, 0), (6, 3)])
        ]
        plan = ChunkPlan(16000, 112000, 7, chunks, 4, 3, 0, 219)
        response = ("Repeat this sentence.", 0.01, 10, "mock", True)
        with patch.object(files, "extract_wav_segment"), patch.object(
            files, "transcribe_chunk", return_value=response
        ):
            result = files.transcribe_wav_chunks(
                Path("test.wav"), plan, server_manager=Mock(), show_progress=False
            )
        self.assertEqual([c.was_filtered for c in result.chunks], [False, False, True, False])
        self.assertIn("Filtered:    1 chunks", files.format_telemetry_summary(result))
