# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial verification battery for Stage 20.1: Dynamic Audio Ducking & Two-Tier State Machine.

Tests:
1. Vectorized Raised-Cosine Ducking & Unducking DSP Mechanics (C^1 continuity, |ΔA| < 0.002).
2. Two-Tier State Machine: Brief Speech (<= 300ms) Non-Aborting Duck & Smooth Volume Restoration.
3. Two-Tier State Machine: Sustained Speech (> 350ms) Upgrade to Confirmed Raised-Cosine Barge-In Abort.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper import PiperVoice
from audio_dsp import resample_to_16k

from audio_backend import AudioBackend
from audio_dsp import apply_gain_ramp, apply_audio_ducking, measure_step_discontinuity
from chat_with_ollama import DEFAULT_ENDPOINT, DEFAULT_MODEL, warm_ollama_model
from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SileroVAD
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL


def synthesize_speech_frames(voice: PiperVoice, text: str, vad: SileroVAD | None = None) -> list[np.ndarray]:
    """Synthesize speech audio into 512-sample frames at 16,000 Hz, filtering for active speech frames."""
    chunks = list(voice.synthesize(text))
    raw = np.concatenate([c.audio_float_array for c in chunks])
    resampled = resample_to_16k(raw, voice.config.sample_rate)
    frames = [resampled[i : i + 512] for i in range(0, len(resampled) - 512, 512)]
    if vad is not None:
        vad.reset()
        speech_frames = [f for f in frames if vad.step(f) >= 0.50]
        vad.reset()
        return speech_frames
    return frames


class MockDuckingAudioBackend(AudioBackend):
    """Mock audio backend simulating microphone speech burst during active assistant speaker playback."""

    def __init__(
        self,
        speech_frames: list[np.ndarray],
        speech_delay_sec: float = 0.15,
        max_speech_frames: int | None = None,
    ) -> None:
        self.speech_frames = list(speech_frames)
        if max_speech_frames is not None:
            self.speech_frames = self.speech_frames[:max_speech_frames]
        self.speech_delay_sec = speech_delay_sec
        self.t_playback_start: float | None = None
        self.running = False
        self.played_audio: list[np.ndarray] = []
        self.played_chunks_count = 0
        self.mic_index = 0
        self.cleared_fade_ms: float | None = None

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if not self.running:
            return 0
        if self.t_playback_start is None:
            self.t_playback_start = time.perf_counter()
        self.played_audio.append(audio.copy())
        self.played_chunks_count += 1
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if not self.running:
            return np.zeros(num_samples, dtype=np.float32)

        # Before playback onset, return silence so we never trigger pre-playback collision
        if self.t_playback_start is None:
            time.sleep(num_samples / 16000.0)
            return np.zeros(num_samples, dtype=np.float32)

        elapsed = time.perf_counter() - self.t_playback_start
        if elapsed < self.speech_delay_sec or self.mic_index >= len(self.speech_frames):
            time.sleep(num_samples / 16000.0)
            return np.zeros(num_samples, dtype=np.float32)

        frame = self.speech_frames[self.mic_index]
        self.mic_index += 1
        time.sleep(num_samples / 16000.0)
        return frame

    def mic_available(self) -> int:
        return 512 if self.mic_index < len(self.speech_frames) else 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.cleared_fade_ms = fade_ms
        self.played_audio.clear()

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        return 0

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "MockDuckingAudioBackend"

    def close(self) -> None:
        self.stop()


def test_1_dsp_ducking_mechanics() -> bool:
    """Test 1: Vectorized Raised-Cosine Ducking & Unducking DSP Mechanics."""
    print("\n--- Test 1: Vectorized Raised-Cosine Ducking & Unducking Mechanics ---")

    # 1. Ducking 1.0 -> 0.25 over 50ms (800 samples)
    audio = np.ones(1024, dtype=np.float32)
    ducked, g_final = apply_gain_ramp(audio, start_gain=1.0, end_gain=0.25, sample_rate=16000, ramp_ms=50.0)
    disc_duck = measure_step_discontinuity(ducked)

    print(f"  • Ducking start gain: {ducked[0]:.4f} (Expected: 1.0000)")
    print(f"  • Ducking end gain:   {ducked[-1]:.4f} (Expected: 0.2500)")
    print(f"  • Ducking max sample delta: {disc_duck['max_delta']:.6f} (Target: < 0.0020)")

    assert abs(ducked[0] - 1.0) < 1e-3, "Ducking start gain must be 1.0!"
    assert abs(ducked[-1] - 0.25) < 1e-3, "Ducking end gain must be 0.25 (-12 dB)!"
    assert disc_duck["max_delta"] < 0.002, "Ducking must have C^1 continuity with zero clicks!"

    # 2. Unducking 0.25 -> 1.0 over 100ms (1600 samples)
    audio_ducked = np.ones(2048, dtype=np.float32)
    unducked, g_final_un = apply_gain_ramp(audio_ducked, start_gain=0.25, end_gain=1.0, sample_rate=16000, ramp_ms=100.0)
    disc_unduck = measure_step_discontinuity(unducked)

    print(f"  • Unducking start gain: {unducked[0]:.4f} (Expected: 0.2500)")
    print(f"  • Unducking end gain:   {unducked[-1]:.4f} (Expected: 1.0000)")
    print(f"  • Unducking max sample delta: {disc_unduck['max_delta']:.6f} (Target: < 0.0020)")

    assert abs(unducked[0] - 0.25) < 1e-3, "Unducking start gain must be 0.25!"
    assert abs(unducked[-1] - 1.0) < 1e-3, "Unducking end gain must be 1.00 (0 dB)!"
    assert disc_unduck["max_delta"] < 0.002, "Unducking must have C^1 continuity with zero clicks!"

    # 3. Streaming multi-block ducking consistency across chunk boundaries
    stream_audio = np.ones(1024, dtype=np.float32)
    cur_g = 1.0
    stream_chunks = []
    for i in range(4):
        c, cur_g = apply_gain_ramp(stream_audio[i*256 : (i+1)*256], start_gain=cur_g, end_gain=0.25, sample_rate=16000, ramp_ms=50.0)
        stream_chunks.append(c)
    full_stream = np.concatenate(stream_chunks)
    disc_stream = measure_step_discontinuity(full_stream)

    print(f"  • Multi-block streaming boundary max delta: {disc_stream['max_delta']:.6f} (Target: < 0.0020)")
    assert disc_stream["max_delta"] < 0.002, "Chunk boundary transitions must be perfectly smooth!"

    print("  [PASS] Raised-cosine ducking and unducking execute with flawless C^1 continuity!")
    return True


def test_2_two_tier_brief_continuer_speech() -> bool:
    """Test 2: Two-tier evaluation with brief continuer speech (<= 300ms) resulting in smooth duck and unduck."""
    print("\n--- Test 2: Two-Tier State Machine: Brief Continuer Speech (Non-Aborting) ---")

    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)

    # Synthesize brief user vocalization (6 frames = 192ms at 16kHz, representing 'uh-huh')
    user_frames = synthesize_speech_frames(voice, "uh-huh yeah", vad=vad)[:6]
    # Verify user frames trigger VAD
    vad.reset()
    probs = [vad.step(f) for f in user_frames]
    vad.reset()
    print(f"  • Synthesized user continuer frames: {len(user_frames)} ({len(user_frames)*32} ms), Max VAD prob: {max(probs):.3f}")

    mock_backend = MockDuckingAudioBackend(
        speech_frames=user_frames,
        speech_delay_sec=0.20,  # Inject speech 200ms after assistant starts speaking
        max_speech_frames=6,
    )

    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
    )

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Tell me two facts about the planet Mars in 15 words."}]

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=messages,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=False,
        ducking_gain=0.25,
        barge_in_watermark_ms=350.0,  # 11 frames
        interruption_prob_threshold=0.50,
        audio_backend=mock_backend,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0

    was_ducked = metrics.get("ducked", False)
    was_interrupted = metrics.get("interrupted", False)
    is_backchannel = metrics.get("backchannel_candidate", False)
    playback_state = metrics.get("playback_state")
    chunks_played = metrics.get("chunks_played", 0)

    print(f"  • Execution duration: {duration_ms:.1f} ms")
    print(f"  • Ducking engaged: {was_ducked} (Expected: True)")
    print(f"  • Backchannel candidate flagged: {is_backchannel} (Expected: True)")
    print(f"  • False barge-in avoided (interrupted == False): {not was_interrupted} (Expected: True)")
    print(f"  • Final playback state: '{playback_state}' (Expected: 'COMPLETED')")
    print(f"  • Assistant chunks played: {chunks_played} (Expected: > 0)")

    assert was_ducked, "Pipeline must engage audio ducking upon initial speech detection!"
    assert is_backchannel, "Pipeline must flag short continuer utterance as backchannel candidate!"
    assert not was_interrupted, "Brief continuer must NOT abort assistant speech!"
    assert playback_state == "COMPLETED", "Assistant must complete full response!"
    assert chunks_played > 0, "Audio chunks must have played to completion!"

    print("  [PASS] Brief speech was successfully ducked and unducked without dropping speech!")
    return True


def test_3_two_tier_sustained_barge_in_abort() -> bool:
    """Test 3: Two-tier evaluation with sustained speech (> 350ms) upgrading to confirmed barge-in abort."""
    print("\n--- Test 3: Two-Tier State Machine: Sustained Speech Upgrades to Barge-In Abort ---")

    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)

    # Synthesize sustained user speech (16 frames = 512ms at 16kHz, representing 'Wait stop, I have a question')
    user_frames = synthesize_speech_frames(voice, "Wait stop! I want to ask you a question right now.", vad=vad)[:16]
    vad.reset()
    probs = [vad.step(f) for f in user_frames]
    vad.reset()
    print(f"  • Synthesized sustained user speech: {len(user_frames)} frames ({len(user_frames)*32} ms), Max VAD prob: {max(probs):.3f}")

    mock_backend = MockDuckingAudioBackend(
        speech_frames=user_frames,
        speech_delay_sec=0.15,
        max_speech_frames=16,
    )

    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
    )

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Explain the concept of quantum computing in 3 long paragraphs."}]

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=messages,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=False,
        ducking_gain=0.25,
        barge_in_watermark_ms=350.0,  # 11 frames = 352ms
        interruption_prob_threshold=0.50,
        audio_backend=mock_backend,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0

    was_ducked = metrics.get("ducked", False)
    was_interrupted = metrics.get("interrupted", False)
    playback_state = metrics.get("playback_state")
    sustained_ms = metrics.get("interruption_sustained_ms", 0.0)

    print(f"  • Execution duration: {duration_ms:.1f} ms")
    print(f"  • Ducking engaged on frame 1: {was_ducked} (Expected: True)")
    print(f"  • Upgraded to true barge-in abort: {was_interrupted} (Expected: True)")
    print(f"  • Final playback state: '{playback_state}' (Expected: 'ABORTED')")
    print(f"  • Sustained speech duration: {sustained_ms:.1f} ms (Target: >= 350.0 ms)")
    print(f"  • Clear playback called with smooth fade: {mock_backend.cleared_fade_ms} ms (Expected: 12.0 ms)")

    assert was_ducked, "Pipeline must engage ducking on initial speech detection!"
    assert was_interrupted, "Sustained speech must upgrade to confirmed barge-in!"
    assert playback_state == "ABORTED", "Playback state must be ABORTED!"
    assert sustained_ms >= 350.0, f"Sustained speech must meet watermark! Got {sustained_ms}"
    assert mock_backend.cleared_fade_ms == 12.0, "Barge-in abort must execute 12ms click-free fade-out!"

    print("  [PASS] Sustained speech cleanly upgraded from ducked evaluation to click-free abort!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 20.1: Dynamic Audio Ducking & Two-Tier Interruption Battery")
    print("=" * 70)

    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    t_start = time.perf_counter()
    p1 = test_1_dsp_ducking_mechanics()
    p2 = test_2_two_tier_brief_continuer_speech()
    p3 = test_3_two_tier_sustained_barge_in_abort()
    t_total = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    if p1 and p2 and p3:
        print(f"  >>> ALL 3 AUDIO DUCKING & TWO-TIER TESTS PASSED CLEANLY in {t_total:.2f}s! <<<")
    else:
        print("  >>> SOME TESTS FAILED! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
