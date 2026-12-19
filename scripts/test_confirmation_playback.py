# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_local_tools import ScriptedTurnBackend
from run_agent import VoiceAgentCoordinator, parse_confirmation_intent


class ConfirmationPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.agent = VoiceAgentCoordinator.__new__(VoiceAgentCoordinator)
        self.agent.stream_tts = False
        self.voice = Mock()
        self.voice.config.sample_rate = 22050
        self.voice.synthesize.return_value = [Mock(audio_float_array=np.ones(2048))]
        self.agent.piper_voice = self.voice
        self.backend = Mock()
        self.backend.is_running.return_value = True
        self.backend.playback_queued.return_value = 0
        self.backend.write_speaker.return_value = 743

    def assert_cancelled(self, backend):
        listen = Mock()
        self.assertFalse(self.agent.request_side_effect_confirmation(
            "open_macos_app", {"app_name": "Safari"}, active_backend=backend, listen_fn=listen
        ))
        listen.assert_not_called()

    def test_missing_prompt(self):
        self.voice.synthesize.return_value = []
        self.assert_cancelled(self.backend)

    def test_second_block_rejected(self):
        self.backend.write_speaker.side_effect = [743, 0]
        self.assert_cancelled(self.backend)
        self.backend.clear_playback.assert_called_once()

    def test_stalled_queue(self):
        self.backend.playback_queued.return_value = 100
        with patch("run_agent.time.perf_counter", side_effect=[0, 1]):
            self.assert_cancelled(self.backend)
        self.backend.clear_playback.assert_called_once()

    def test_device_failure(self):
        with patch("run_agent.sd.play", side_effect=RuntimeError("offline")):
            self.assert_cancelled(None)

    def test_resampled_clip(self):
        self.assertTrue(self.agent._play_pcm_clip(np.ones(2048), 22050, active_backend=self.backend))
        self.backend.clear_capture.assert_called_once()

    def test_whole_reply_required(self):
        for text in ("Yes.", "Yes, go ahead.", "Yes please!", "Confirm", "Proceed"):
            self.assertEqual(parse_confirmation_intent(text), "confirm", text)
        for text in ("I am not sure", "Can you say yes?", "Okay, maybe later",
                     "Yes, but wait", "Yes?", "Yes 否", "Not confirmed", "Yes, wait no"):
            self.assertNotEqual(parse_confirmation_intent(text), "confirm", text)

    def test_correction_cannot_erase_refusal(self):
        self.agent.vad = Mock()
        self.agent.silence_threshold_ms = 800
        self.agent.pre_roll_ms = 300
        self.agent.verbose = False
        self.agent.min_rms = 0.002
        self.agent.disfluency_parser = Mock()
        self.agent.disfluency_parser.parse.return_value.normalized_text = "Yes."
        self.assertFalse(self.agent.request_side_effect_confirmation(
            "open_macos_app", {"app_name": "Safari"}, active_backend=self.backend,
            listen_fn=lambda **kwargs: (np.ones(512), {}),
            transcribe_fn=lambda audio: ("No, wait, yes.", 1.0, "test"),
        ))

    def test_partial_frame_preserves_last_sample(self):
        audio = np.arange(513, dtype=np.float32)
        blocks = ScriptedTurnBackend._frame_with_silence(
            audio, pre_silence_frames=0, post_silence_frames=0
        )
        np.testing.assert_array_equal(np.concatenate(blocks), np.pad(audio, (0, 511)))

    def test_waits_for_space_before_submitting_another_block(self):
        self.backend.playback_queued.side_effect = [0, 4800, 3800, 0]
        with patch("run_agent.time.sleep") as sleep:
            self.assertTrue(self.agent._play_pcm_clip(np.ones(2048), 22050, active_backend=self.backend))
        sleep.assert_called_once_with(0.01)
        self.assertEqual(self.backend.write_speaker.call_count, 2)
