# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import Mock

from latency_logger import EventName, TurnCollector


class StreamTimingTests(unittest.TestCase):
    def test_pre_playback_cancel(self):
        turn = TurnCollector("s", "t", Mock())
        turn.record_event(EventName.LAST_SPEECH_SAMPLE, 1.0)
        turn.record_stream_timing({"t_playback_onset": None, "t_playback_finished": 2.0})
        self.assertEqual(list(turn.timestamps), [EventName.LAST_SPEECH_SAMPLE])
        self.assertNotIn("total_time_to_audible_speech_ms", turn.compute_durations())

    def test_stream_events(self):
        for basis in ("simulated", "backend_acceptance"):
            turn = TurnCollector("s", "t", Mock())
            turn.record_event(EventName.LAST_SPEECH_SAMPLE, 1.0)
            turn.record_stream_timing(dict(playback_basis=basis, t_llm_start=1.1,
                                           t_llm_first_token=1.2, t_tts_first_chunk=1.3,
                                           t_playback_onset=1.4, t_playback_finished=2.0))
            record = turn.finish()
            self.assertEqual(record.metadata["playback_basis"], basis)
            self.assertEqual(record.durations_ms["llm_ttft_ms"], 100)
            self.assertEqual(record.durations_ms["total_time_to_audible_speech_ms"], 400)
            self.assertEqual(record.timestamp_certainty["playback_finished"], "estimated")
