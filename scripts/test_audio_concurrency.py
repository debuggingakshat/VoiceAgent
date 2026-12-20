# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Deterministic failures without microphones, models, or running servers."""
import subprocess
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import audio_ingest
from audio_backend import AudioBackend, CoreAudioVPIOBackend, WebRTCAEC3Backend
from coreaudio_vpio import CoreAudioVPIO
from streaming_pipeline import StreamingPipeline
from streaming_stt import StreamingSTT
from webrtc_aec3 import WebRTCAEC3


class AudioConcurrencyTests(unittest.TestCase):
    def test_failed_recognition_then_recovery(self):
        stt = StreamingSTT()
        self.addCleanup(stt.close)
        with patch("streaming_stt.transcribe", side_effect=OSError("unavailable")):
            stt.feed_frame(np.ones(512))
            self.assertEqual(stt.finalize(.3)[0], "")
        stt.reset()
        with patch("streaming_stt.transcribe", return_value=("next", 1, "test")):
            stt.feed_frame(np.ones(512))
            self.assertEqual(stt.finalize(.3)[0], "next")

    def test_pause_finalize_single_dispatch_and_no_stale_partial(self):
        stt = StreamingSTT(chunk_step_sec=.032)
        self.addCleanup(stt.close)
        entered, release = threading.Event(), threading.Event()

        def decode(audio, **kwargs):
            if len(audio) > 512:
                entered.set()
                release.wait(1)
                return "final", 1, "test"
            return "partial", 1, "test"

        with patch("streaming_stt.transcribe", side_effect=decode) as request:
            try:
                stt.feed_frame(np.ones(512))
                self.assertEqual(stt.finalize(1)[0], "partial")
                stt.feed_frame(np.ones(512))
                self.assertTrue(entered.wait(1))
                stt.trigger_pause()
                self.assertEqual(stt.finalize(0)[0], "")
                self.assertIsNone(stt.pending_audio)
            finally:
                release.set()
                stt.finalize(1)
            self.assertEqual(request.call_count, 2)

    def test_reset_during_finalize_cannot_read_new_turn(self):
        stt = StreamingSTT()
        self.addCleanup(stt.close)
        with stt.cv:
            stt.total_samples = 1
            stt.last_dispatched_samples = 1
        # Simulate the reset and publication while the waiter is asleep.
        waiter = threading.current_thread()
        original_wait = stt.cv.wait
        def replace(timeout):
            if threading.current_thread() is not waiter:
                return original_wait(timeout)
            stt._generation += 1
            stt.latest_transcript = "different turn"
        with patch.object(stt.cv, "wait", side_effect=replace):
            self.assertEqual(stt.finalize()[0], "")

    def test_capture_timeout_reaches_caller(self):
        with patch("coreaudio_vpio.sys.platform", "darwin"), patch("coreaudio_vpio.ensure_dylib_built"), \
                patch("coreaudio_vpio.ctypes.CDLL") as library:
            native = library.return_value
            native.vpio_init.return_value = 0
            native.vpio_is_running.return_value = 1
            native.vpio_get_mic_available.return_value = 0
            vpio = CoreAudioVPIO()
            self.addCleanup(vpio.close)
            with patch("native_audio.time.monotonic", side_effect=[0, 5]), self.assertRaises(TimeoutError):
                vpio.read_mic(512)
        for cls, field in ((CoreAudioVPIOBackend, "vpio"), (WebRTCAEC3Backend, "aec3")):
            backend = object.__new__(cls)
            setattr(backend, "_ratio", 1)
            driver = Mock()
            driver.read_mic.side_effect = TimeoutError("stalled")
            setattr(backend, field, driver)
            with self.assertRaises(TimeoutError):
                backend.read_mic()

    def test_disconnect_during_cancel_still_clears_and_wakes_workers(self):
        pipeline = StreamingPipeline(Mock())
        backend = Mock(spec=AudioBackend)
        backend.playback_queued.side_effect = OSError("device gone")
        pipeline.audio_backend = backend
        pipeline.sentence_queue.put_nowait("old turn")
        with self.assertRaisesRegex(OSError, "device gone"):
            pipeline.cancel()
        backend.clear_playback.assert_called_once()
        self.assertIsNone(pipeline.sentence_queue.get_nowait())
        self.assertIsNone(pipeline.audio_queue.get_nowait())

    def test_turn_reuse_waits_for_old_worker(self):
        pipeline = StreamingPipeline(Mock(), play_audio=False)
        worker = Mock(spec=threading.Thread)
        worker.is_alive.side_effect = [True, False]
        pipeline._turn_workers.append(worker)
        with self.assertRaisesRegex(RuntimeError, "still shutting down"):
            pipeline.reset()
        pipeline.reset()
        self.assertFalse(pipeline._turn_workers)

    def test_tts_error_reaches_caller_and_pipeline_is_reusable(self):
        voice = Mock()
        voice.config.sample_rate = 22050
        voice.synthesize.side_effect = RuntimeError("Piper failed")
        pipeline = StreamingPipeline(voice, play_audio=False)
        rescue = threading.Timer(1, pipeline.cancel)
        rescue.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "Piper failed"):
                pipeline.execute_text_turn("Speak now.")
        finally:
            rescue.cancel()
            rescue.join()
        voice.synthesize.side_effect = None
        voice.synthesize.return_value = [Mock(audio_float_array=np.ones(32, np.float32))]
        self.assertEqual(pipeline.execute_text_turn("Next.")["samples_played_total"], 32)

    def test_stalled_output_fails_and_clears(self):
        backend = Mock(spec=AudioBackend)
        backend.is_running.return_value = True
        backend.playback_queued.return_value = 1
        backend.write_speaker.return_value = 32
        voice = Mock()
        voice.config.sample_rate = 22050
        voice.synthesize.return_value = [Mock(audio_float_array=np.ones(32, np.float32))]
        pipeline = StreamingPipeline(voice)
        rescue = threading.Timer(1, pipeline.cancel)
        rescue.start()
        try:
            with patch("streaming_pipeline.PLAYBACK_STALL_SEC", 0.05, create=True):
                with self.assertRaises(TimeoutError):
                    pipeline.execute_text_turn("Next.", audio_backend=backend, keep_backend_open=True)
        finally:
            rescue.cancel()
            rescue.join()
        backend.clear_playback.assert_called()

    def test_zero_fade_and_impossible_reads(self):
        with patch("coreaudio_vpio.sys.platform", "darwin"), patch("coreaudio_vpio.ensure_dylib_built"), \
                patch("coreaudio_vpio.ctypes.CDLL") as library:
            native = library.return_value
            native.vpio_init.return_value = 0
            native.vpio_is_running.return_value = 0
            vpio = CoreAudioVPIO()
            self.addCleanup(vpio.close)
            vpio.clear_playback(0)
            native.vpio_fade_and_clear_playback.assert_called_with(0)
            with self.assertRaises(ValueError):
                vpio.read_mic(65537)

    def test_decoder_timeout_is_reported(self):
        with patch("audio_ingest.subprocess.run", side_effect=subprocess.TimeoutExpired("decoder", 1)) as run:
            with self.assertRaises(audio_ingest.AudioIngestionError):
                audio_ingest._decode_with_afconvert(Path("input"), Path("output"), 16000)
            self.assertGreater(run.call_args.kwargs["timeout"], 0)

    def test_invalid_native_rate_rejected_before_loading(self):
        with patch("webrtc_aec3.ensure_library_built", side_effect=AssertionError("unexpected load")):
            with self.assertRaises(ValueError):
                WebRTCAEC3(0)
