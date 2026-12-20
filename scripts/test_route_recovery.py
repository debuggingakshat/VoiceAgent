# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Device loss and cleanup checks without opening real streams."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import sounddevice as sd

import audio_backend as audio

from audio_backend import StandardSoundDeviceBackend, resolve_audio_device
from detect_speech import FRAME_SIZE, listen_and_endpoint


class RouteRecoveryTests(unittest.TestCase):
    def test_force_standard_bypasses_platform_defaults(self):
        for platform in ("linux", "win32", "darwin"):
            with self.subTest(platform=platform), patch.object(audio.sys, "platform", platform), \
                    patch.object(audio, "WebRTCAEC3Backend") as webrtc, \
                    patch.object(audio, "StandardSoundDeviceBackend") as standard:
                backend = audio.get_audio_backend(device=2, force_sounddevice=True)
                webrtc.assert_not_called()
                standard.assert_called_once_with(sample_rate=16000, device=2)
                self.assertIs(backend, standard.return_value)

    def test_lookup_does_not_reset_other_streams_or_guess_zero(self):
        with patch.object(sd, "_terminate") as terminate, patch.object(
            sd, "query_devices", side_effect=sd.PortAudioError("offline")
        ):
            with self.assertRaisesRegex(RuntimeError, "default input"):
                resolve_audio_device(None)
            terminate.assert_not_called()

    @patch("detect_speech.resolve_audio_device", return_value=(1, "default"))
    @patch("sounddevice.InputStream")
    def test_failed_starts_are_closed_and_retries_bounded(self, factory, resolve):
        initial = MagicMock()
        initial.read.side_effect = sd.PortAudioError("lost")
        streams = [MagicMock() for _ in range(3)]
        for stream in streams:
            stream.start.side_effect = sd.PortAudioError("lost")
            stream.stop.side_effect = sd.PortAudioError("already stopped")
        factory.side_effect = streams
        frame = np.ones(FRAME_SIZE, dtype=np.float32)
        result = listen_and_endpoint(MagicMock(), audio_stream=initial, initial_speech_frames=[frame])
        self.assertIsNotNone(result)
        assert result is not None
        np.testing.assert_array_equal(result[0], frame)
        self.assertEqual(factory.call_count, 3)
        initial.__exit__.assert_called_once()
        for stream in streams:
            stream.close.assert_called_once()

    @patch("audio_backend.resolve_audio_device", return_value=(2, "default"))
    @patch("sounddevice.OutputStream")
    def test_failed_reopen_discards_old_turn(self, factory, resolve):
        first = MagicMock(active=True)
        factory.side_effect = [first, sd.PortAudioError("lost"), MagicMock(active=True)]
        with StandardSoundDeviceBackend() as backend:
            backend.write_speaker(np.ones(512), 16000)
            first.active = False
            with self.assertRaises(sd.PortAudioError):
                backend.playback_queued()
            self.assertEqual(backend.playback_queued(), 0)
            self.assertEqual(backend.write_speaker(np.zeros(64), 16000), 64)
            self.assertEqual(backend.playback_queued(), 64)
