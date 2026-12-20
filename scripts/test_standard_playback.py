# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise cancellation without a sound card or a real-time clock."""

import unittest
from unittest.mock import patch

import numpy as np

from audio_backend import StandardSoundDeviceBackend


class StandardPlaybackTests(unittest.TestCase):
    def setUp(self):
        device = patch("audio_backend.resolve_audio_device", return_value=(1, "test"))
        device.start()
        self.addCleanup(device.stop)
        stream = patch("sounddevice.OutputStream")
        self.factory = stream.start()
        self.addCleanup(stream.stop)
        self.backend = StandardSoundDeviceBackend()
        self.backend.start()
        self.addCleanup(self.backend.stop)

    def render(self, frames):
        out = np.full((frames, 1), np.nan, dtype=np.float32)
        self.factory.call_args.kwargs["callback"](out, frames, None, None)
        return out[:, 0]

    def test_cancel_across_blocks(self):
        b = self.backend
        block = np.ones(160, dtype=np.float32)
        for _ in range(4):
            b.write_speaker(block, 16000)
        block.fill(0)
        self.factory.return_value.write.assert_not_called()
        np.testing.assert_array_equal(self.render(80), 1)
        self.assertEqual(b.playback_queued(), 560)
        b.clear_playback(12)
        self.assertEqual(b.playback_queued(), 192)
        out = np.concatenate([self.render(100), self.render(200)])
        np.testing.assert_allclose(out[:192], np.hanning(383)[191:], atol=1e-6)
        np.testing.assert_array_equal(out[192:], 0)
        self.assertEqual(b.playback_queued(), 0)
        b.write_speaker(np.array([0.5], dtype=np.float32), 16000)
        np.testing.assert_array_equal(self.render(2), [0.5, 0])

    def test_stop_during_resample_does_not_reopen_output(self):
        def interrupted(audio, **kwargs):
            self.backend.stop()
            return audio

        with patch("audio_backend._resample_float32_linear", side_effect=interrupted):
            self.assertEqual(self.backend.write_speaker(np.ones(32)), 0)
        self.assertEqual(self.factory.call_count, 1)
        self.assertEqual(self.backend.playback_queued(), 0)

    def test_immediate_cancel_and_restart(self):
        b = self.backend
        b.write_speaker(np.ones(300), 16000)
        b.clear_playback(0)
        np.testing.assert_array_equal(self.render(128), 0)
        b.write_speaker(np.ones(300), 16000)
        b.stop()
        b.start()
        np.testing.assert_array_equal(self.render(128), 0)


if __name__ == "__main__":
    unittest.main()
