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
                expected = 2230 if cls is ab.CoreAudioVPIOBackend else 743
                native.write_speaker.side_effect = [expected, 300, RuntimeError("disconnect")]
                self.assertEqual(backend.write_speaker(audio, 22050), expected)
                self.assertEqual(len(native.write_speaker.call_args.args[0]), expected)
                self.assertEqual(backend.write_speaker(audio, 22050), 0)
                native.clear_playback.assert_called_once()
                self.assertEqual(backend.write_speaker(audio, 22050), 0)
                self.assertEqual(native.write_speaker.call_count, 3)

    @patch.object(ab, "CoreAudioVPIO")
    def test_phrase_resampled_exactly_and_source_counts_preserved(self, factory):
        backend = ab.CoreAudioVPIOBackend()
        factory.assert_called_once_with(sample_rate=48000)
        self.assertEqual(ab.queue_limit(backend), 12288)
        x = np.sin(2*np.pi*9000*np.arange(22050)/22050).astype('f')
        blocks = list(ab.playback_blocks(backend, x, 22050))
        self.assertEqual(sum(count for _, _, count in blocks), len(x))
        y = np.concatenate([block for block, _, _ in blocks])
        self.assertEqual(len(y), 48000)
        self.assertEqual(np.argmax(abs(np.fft.rfft(y))), 9000)
        np.testing.assert_array_equal(y, np.clip(ab.resample_poly(x, 320, 147), -1, 1))

    @patch.object(ab, "CoreAudioVPIO")
    def test_capture_filter_history_and_reset(self, factory):
        backend = ab.CoreAudioVPIOBackend()
        native = factory.return_value
        native.mic_available.return_value = 3073
        self.assertEqual(backend.mic_available(), 1024)
        x = np.sin(2*np.pi*12000*np.arange(3072)/48000).astype('f')
        native.read_mic.side_effect = [x[:1536], x[1536:], np.zeros(1536)]
        y = np.concatenate([backend.read_mic(), backend.read_mic()])
        self.assertEqual(len(y), 1024)
        native.read_mic.assert_called_with(1536, blocking=True)
        self.assertLess(np.max(np.abs(y[64:])), 0.002)
        backend.clear_capture()
        self.assertFalse(backend.read_mic().any())

    @patch.object(ab.sys, "platform", "darwin")
    @patch.object(ab, "CoreAudioVPIO")
    def test_vpio_initialization_retries_original_rate(self, factory):
        factory.side_effect = [RuntimeError("unsupported"), factory.return_value]
        backend = ab.get_audio_backend()
        self.assertIsInstance(backend, ab.CoreAudioVPIOBackend)
        self.assertEqual(ab.queue_limit(backend), 4096)
        factory.assert_called_with(sample_rate=16000)

    @patch.object(ab, "CoreAudioVPIO")
    def test_cori_windows_match_full_phrase_including_partial_tail(self, factory):
        backend = ab.CoreAudioVPIOBackend()
        rng = np.random.default_rng(48)
        for length in (1, 1028, 1029, 1030, 2058, 2059, 98765):
            x = rng.normal(0, 0.4, length).astype('f')
            blocks = list(ab.playback_blocks(backend, x, 22050))
            self.assertEqual(sum(n for _, _, n in blocks), length)
            np.testing.assert_array_equal(np.concatenate([b for b, _, _ in blocks]),
                                          backend.prepare_playback(x, 22050))
