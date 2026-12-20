# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise short-burst evidence without recordings or a running server."""
import unittest
from unittest.mock import patch

import numpy as np

import transcribe_audio as stt
from backchannel_detector import BackchannelDetector


class BurstConfidenceTests(unittest.TestCase):
    def classify(self, text, scores, samples=2560):
        segments = [{"words": [{"probability": score} for score in scores]}]
        with patch.object(stt, "get_default_server_manager"), patch.object(
            stt, "transcribe_via_server_detailed", return_value=(text, 0.0, segments)
        ) as server:
            result = BackchannelDetector().classify_audio(np.zeros(samples, dtype=np.float32))
        server.assert_called_once()
        self.assertEqual(server.call_args.kwargs["response_format"], "verbose_json")
        self.assertEqual(server.call_args.kwargs["extra_fields"]["no_language_probabilities"], "true")
        return result

    def test_contracted_stop_commands(self):
        for text in ("Don't.", "DON’T", "Yeah, don’t!", "dont"):
            result = self.classify(text, [0.0002])
            self.assertEqual(result.intent, "abort_command")
            self.assertEqual(result.transcript, text)
        detector = BackchannelDetector()
        self.assertTrue(detector.classify_text("That's right").is_backchannel)
        self.assertNotEqual(detector.classify_text("donation").intent, "abort_command")

    def test_weak_single_token_is_neither_agreement_nor_interruption(self):
        for text in ("foreign", "random"):
            result = self.classify(text, [0.0002], 3072)
            self.assertEqual(result.intent, "silence_artifact")
            self.assertFalse(result.is_backchannel)
            self.assertEqual(result.word_count, 0)

    def test_commands_and_acknowledgements_keep_their_policy(self):
        for text in ("Stop", "No", "Wait"):
            self.assertEqual(self.classify(text, [0.0002]).intent, "abort_command")
        self.assertTrue(self.classify("Yeah", [0.0002]).is_backchannel)

    def test_no_word_blacklist_or_partial_evidence(self):
        for scores in ([], [None], [0.001], [0.8], [0.0002, 0.9]):
            self.assertEqual(self.classify("foreign", scores).intent, "single_word_barge_in")

    def test_longer_bursts_keep_plain_json(self):
        with patch.object(stt, "get_default_server_manager"), patch.object(
            stt, "transcribe_via_server", return_value=("foreign", 0.0)
        ) as server:
            result = BackchannelDetector().classify_audio(np.zeros(3584, dtype=np.float32))
        server.assert_called_once()
        self.assertEqual(result.intent, "single_word_barge_in")


if __name__ == "__main__":
    unittest.main()
