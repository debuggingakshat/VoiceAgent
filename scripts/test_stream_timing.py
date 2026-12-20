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

    def test_stream_finalize_interval(self):
        from unittest.mock import patch
        from detect_speech import finalize_stt_metrics
        worker = Mock()
        worker.finalize.return_value = ("hello", 131.4)
        with patch("detect_speech.time.perf_counter", side_effect=[3.0, 3.1314]):
            data = finalize_stt_metrics(worker)
        turn = TurnCollector("s", "t", Mock())
        turn.record_event(EventName.STT_START, data["stream_stt_start"])
        turn.record_event(EventName.STT_END, data["stream_stt_end"])
        self.assertAlmostEqual(data["stream_stt_lat_ms"], 131.4)
        self.assertEqual(turn.compute_durations()["stt_latency_ms"], 131.4)

    def test_overlap_and_ack_before_interruption(self):
        turn = TurnCollector("s", "t", Mock())
        turn.record_stream_timing(dict(t_llm_stream_end=4, t_tts_request_start=2,
                                       interrupted=True, ducked=True, backchannel_detected=True,
                                       backchannel_transcript="private"))
        self.assertTrue(turn.metadata["backchannel_detected"])
        self.assertTrue(turn.metadata["ducked"])
        self.assertNotIn("backchannel_transcript", turn.metadata)
        self.assertEqual(turn.compute_durations()["queue_llm_to_tts_ms"], 0)
        self.assertEqual(turn.compute_durations()["tts_start_before_llm_end_ms"], 2000)
