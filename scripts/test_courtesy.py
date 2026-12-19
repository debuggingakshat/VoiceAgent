# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import patch

import numpy as np
import transcribe_audio as stt


class CourtesyTests(unittest.TestCase):
    def test_only_confirmed_and_matching_low_noise_segment_passes(self):
        for confirmed, segment, expected in [
            (True, {"text": " Thank you.", "no_speech_prob": .01}, "Thank you."),
            (False, {"text": "Thank you.", "no_speech_prob": .01}, ""),
            (True, {"text": "Thank you.", "no_speech_prob": .6}, ""),
            (True, {"text": "Thanks", "no_speech_prob": .01}, ""),
            (True, {"text": "Thank you."}, ""),
            (True, {"text": "Thank you.", "no_speech_prob": False}, ""),
        ]:
            with self.subTest(segment=segment, confirmed=confirmed), patch.object(
                stt, "transcribe_via_server", return_value=("Thank you.", 0)
            ), patch.object(
                stt, "transcribe_via_server_detailed", return_value=("Thank you.", 0, [segment])
            ) as verbose:
                result = stt.transcribe(np.zeros(512), autostart_server=False, speech_confirmed=confirmed)
                self.assertEqual(result[0], expected)
                self.assertEqual(verbose.called, confirmed)
