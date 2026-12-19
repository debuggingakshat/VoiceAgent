# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import patch

import numpy as np

import audio_backend as ab


class SpeakerWriteTests(unittest.TestCase):
    def test_native_writes(self):
        audio = np.ones(1024, dtype=np.float32)
        for cls, driver in [(ab.CoreAudioVPIOBackend, "CoreAudioVPIO"),
                            (ab.WebRTCAEC3Backend, "WebRTCAEC3")]:
            with self.subTest(driver=driver), patch.object(ab, driver) as factory:
                backend = cls(sample_rate=16000)
                native = factory.return_value
                native.write_speaker.side_effect = [743, 300, RuntimeError("disconnect")]
                self.assertEqual(backend.write_speaker(audio, 22050), 743)
                self.assertEqual(len(native.write_speaker.call_args.args[0]), 743)
                self.assertEqual(backend.write_speaker(audio, 22050), 0)
                native.clear_playback.assert_called_once()
                self.assertEqual(backend.write_speaker(audio, 22050), 0)
                self.assertEqual(native.write_speaker.call_count, 3)
