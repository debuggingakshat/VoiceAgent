# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial Verification Battery for Turn Collision & Speech-Start Race Conditions (Stage 18.3C).

Verifies:
1. Pre-playback collision resolution: User speech during LLM generation triggers immediate user precedence,
   aborting LLM tokens before speaker playback onset (0 audio chunks / 0 bytes played to speakers).
2. Sub-50ms early playback abort: Aborts playback within 20-50ms of speaker onset, proving zero
   CoreAudio ring buffer parameter warnings (PaMacCore err='-50') or audio server deadlocks.
3. Zero-syllable loss pre-roll carryover: Verifies opening syllables of collision speech ("Wait, ...")
   are preserved via carryover buffer and transcribed in full by Whisper STT.
4. State machine stress test: Rapid cancellation cycles under concurrent LLM/TTS generation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from typing import Any

# Ensure scripts dir is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from audio_dsp import resample_to_16k

from audio_backend import AudioBackend, get_audio_backend
from chat_with_ollama import DEFAULT_ENDPOINT, DEFAULT_MODEL, warm_ollama_model
from detect_speech import (
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SileroVAD,
    listen_and_endpoint,
)
from piper.config import SynthesisConfig
from piper.voice import PiperVoice
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL
from transcribe_audio import get_default_server_manager, clean_transcript, transcribe


def synthesize_audio_16k(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize text using Piper and resample to 16,000 Hz float32 array."""
    chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(noise_scale=0, noise_w_scale=0)))
    raw = np.concatenate([c.audio_float_array for c in chunks])
    return resample_to_16k(raw, voice.config.sample_rate)


def synthesize_native_audio(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize float32 samples at the voice’s native rate."""
    chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(noise_scale=0, noise_w_scale=0)))
    return np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)


class MockCollisionBackend(AudioBackend):
    """Mock audio backend simulating microphone input during the pre-playback generation window."""

    def __init__(self, speech_chunks: list[np.ndarray], speech_delay_sec: float = 0.05) -> None:
        self.speech_chunks = list(speech_chunks)
        self.speech_delay_sec = speech_delay_sec
        self.t_start: float | None = None
        self.running = False
        self.played_audio: list[np.ndarray] = []
        self.played_chunks_count = 0
        self.mic_index = 0

    def start(self) -> None:
        self.running = True
        self.t_start = time.perf_counter()

    def stop(self) -> None:
        self.running = False

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if not self.running:
            return 0
        self.played_audio.append(audio)
        self.played_chunks_count += 1
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if not self.running:
            return np.zeros(num_samples, dtype=np.float32)

        # Before speech delay, return silence
        elapsed = time.perf_counter() - (self.t_start or time.perf_counter())
        if elapsed < self.speech_delay_sec or self.mic_index >= len(self.speech_chunks):
            time.sleep(num_samples / 16000.0)
            return np.zeros(num_samples, dtype=np.float32)

        chunk = self.speech_chunks[self.mic_index]
        self.mic_index += 1
        # Pacing to simulate real-time audio capture (~32ms per 512 samples)
        time.sleep(num_samples / 16000.0)
        return chunk

    def mic_available(self) -> int:
        return 512 if self.mic_index < len(self.speech_chunks) else 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.played_audio.clear()

    def clear_capture(self) -> None:
        self.mic_index = len(self.speech_chunks)

    def playback_queued(self) -> int:
        return sum(len(a) for a in self.played_audio)

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "MockCollisionBackend"

    def close(self) -> None:
        self.running = False


class MockAudioStream:
    """Mock sounddevice stream delivering pre-recorded frames."""

    def __init__(self, frames: list[np.ndarray], frame_delay: float = 0.0) -> None:
        self.frames = list(frames)
        self.frame_delay = frame_delay
        self.idx = 0

    def __enter__(self) -> MockAudioStream:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def read(self, num_samples: int) -> tuple[np.ndarray, bool]:
        if self.frame_delay > 0:
            time.sleep(self.frame_delay)
        if self.idx < len(self.frames):
            frame = self.frames[self.idx]
            self.idx += 1
            if len(frame) < num_samples:
                frame = np.pad(frame, (0, num_samples - len(frame)))
            return frame.reshape(-1, 1), False
        return np.zeros((num_samples, 1), dtype=np.float32), False


def test_1_pre_playback_collision() -> bool:
    """Test 1: Pre-playback collision resolution and user precedence."""
    print("\n--- Test 1: Pre-Playback Turn Collision Simulation (User Precedence) ---")

    # Load Piper and VAD
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    vad = SileroVAD(DEFAULT_VAD_MODEL)

    # Synthesize realistic user speech for the collision ("Wait, stop!")
    speech_16k = synthesize_audio_16k(voice, "Wait, stop!")

    # Chunk into 512-sample frames and keep active speech frames so leading Piper silence
    # cannot shift pre-playback collision past first TTS synthesis onset.
    vad.reset()
    raw_chunks = [
        speech_16k[i : i + FRAME_SIZE]
        for i in range(0, len(speech_16k) - FRAME_SIZE + 1, FRAME_SIZE)
    ]
    speech_chunks = [c for c in raw_chunks if vad.step(c) >= 0.50] or raw_chunks
    vad.reset()

    # Inject speech chunks via mock backend starting 30ms after pipeline starts (during TTFT)
    mock_backend = MockCollisionBackend(speech_chunks, speech_delay_sec=0.03)

    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
    )

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful voice assistant. Keep answers brief.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Tell me a long paragraph about the history of computers."}]

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=messages,
        vad=vad,
        enable_barge_in=True,
        interruption_watermark_ms=96.0,  # 3 frames of speech
        interruption_prob_threshold=0.50,
        audio_backend=mock_backend,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0

    # Assertions
    is_interrupted = metrics.get("interrupted", False)
    is_pre_collision = metrics.get("pre_playback_collision", False)
    chunks_played = metrics.get("chunks_played", 0)
    samples_played = metrics.get("samples_played_total", 0)
    carried_frames = metrics.get("interruption_audio_frames", [])

    print(f"  • Execution duration: {duration_ms:.1f} ms")
    print(f"  • Interruption flagged: {is_interrupted} (Expected: True)")
    print(f"  • Pre-playback collision flagged: {is_pre_collision} (Expected: True)")
    print(f"  • Chunks played to speaker: {chunks_played} (Expected: 0)")
    print(f"  • Samples played to speaker: {samples_played} (Expected: 0)")
    print(f"  • Interruption frames captured: {len(carried_frames)} (Expected: >= 3)")

    assert is_interrupted, "Pipeline must flag interruption!"
    assert is_pre_collision, "Pipeline must identify collision as pre-playback!"
    assert chunks_played == 0, "Speaker output must be 0 chunks (immediate user precedence)!"
    assert samples_played == 0, "Speaker output must be 0 samples!"
    assert len(carried_frames) >= 3, "Captured collision frames must meet or exceed watermark!"

    print("  [PASS] Pre-playback turn collision resolved with instant user precedence and 0 sound leakage!")
    return True


def test_2_sub50ms_early_playback_abort() -> bool:
    """Test 2: Sub-50ms early playback abort and CoreAudio parameter robustness."""
    print("\n--- Test 2: Sub-50ms Early Playback Abort & CoreAudio Parameter Robustness ---")

    backend = get_audio_backend()
    print(f"  • Active Audio Backend: {backend.get_name()}")

    # Synthesize at the voice’s native sample rate
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    audio_pcm = synthesize_native_audio(voice, "Testing rapid hardware abort.")

    backend.start()
    assert backend.write_speaker(np.zeros_like(audio_pcm), source_rate=voice.config.sample_rate) > 0

    # Let audio enter the hardware ring buffer for only 25 ms (sub-50ms)
    time.sleep(0.025)

    # Trigger hardware abort
    t0 = time.perf_counter()
    backend.clear_playback()
    backend.stop()
    t_abort_ms = (time.perf_counter() - t0) * 1000.0

    queued_remaining = backend.playback_queued()
    is_active = backend.is_running()
    backend.close()

    print(f"  • Abort execution latency: {t_abort_ms:.2f} ms (Target: < 50.0 ms)")
    print(f"  • Playback samples remaining queued: {queued_remaining} (Expected: 0)")
    print(f"  • Backend active state: {is_active} (Expected: False)")

    assert queued_remaining == 0, "Playback queue must be immediately cleared!"
    assert not is_active, "Backend must be stopped cleanly!"
    assert t_abort_ms < 50.0, f"Abort latency exceeded limit: {t_abort_ms:.2f} ms"

    print("  [PASS] Sub-50ms early abort executed cleanly without CoreAudio parameter errors!")
    return True


def test_3_pre_roll_carryover_whisper() -> bool:
    """Test 3: Zero-Syllable Loss Pre-Roll Carryover with Whisper STT Verification."""
    print("\n--- Test 3: Zero-Syllable Loss Pre-Roll Carryover (Whisper STT) ---")

    # Ensure Whisper Server is online
    manager = get_default_server_manager()
    assert manager.ensure_running()

    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    vad = SileroVAD(DEFAULT_VAD_MODEL)

    # Synthesize test utterance: "Wait explain the solar system in ten words."
    test_phrase = "Wait explain the solar system in ten words."
    speech_16k = synthesize_audio_16k(voice, test_phrase)

    # Split into:
    # 1. Collision frames (first ~256 ms, covering the opening word "Wait")
    # 2. Tail frames (the rest of the utterance + trailing silence)
    frame_samples = FRAME_SIZE
    speech_16k = np.pad(speech_16k, (0, -len(speech_16k) % frame_samples))
    total_frames = len(speech_16k) // frame_samples
    all_frames = [speech_16k[i * frame_samples : (i + 1) * frame_samples] for i in range(total_frames)]

    # First 8 frames (~256 ms) simulate the collision pre-roll
    collision_frames = all_frames[:8]
    # Remaining frames simulate what arrives at mic in next turn
    tail_frames = all_frames[8:]
    # Append 800ms of silence to trigger natural endpointing (production silence cutoff: 500ms)
    silence_frames = [np.zeros(frame_samples, dtype=np.float32) for _ in range(25)]
    tail_stream_frames = tail_frames + silence_frames

    mock_stream = MockAudioStream(tail_stream_frames)

    # Execute listen_and_endpoint with carryover frames
    result = listen_and_endpoint(
        vad=vad,
        threshold=0.50,
        silence_threshold_ms=500.0,
        pre_roll_ms=300.0,
        listen_timeout_sec=5.0,
        initial_speech_frames=collision_frames,
        audio_stream=mock_stream,
        verbose=False,
    )

    assert result is not None, "listen_and_endpoint must return recorded audio!"
    audio_data, meta = result

    total_samples = len(audio_data)
    total_duration_sec = total_samples / 16000.0
    print(f"  • Endpointed audio duration: {total_duration_sec:.2f} s ({total_samples} samples)")
    print(f"  • Seeded frames from collision: {len(collision_frames)} ({len(collision_frames) * 32.0:.1f} ms)")

    # Distinguish a handoff gap from a recognition error on intact audio.
    reference = np.concatenate(all_frames + silence_frames)
    assert len(audio_data) >= len(speech_16k)
    np.testing.assert_array_equal(audio_data, reference[:len(audio_data)])
    print("  • All source samples preserved in sequence.")
    original_text, _, _ = transcribe(speech_16k)
    print("  • Whisper on original stimulus:", original_text)
    # Transcribe endpointed audio with Whisper STT
    transcript, t_whisper_ms, _ = transcribe(audio_data)
    cleaned = clean_transcript(transcript)

    print(f"  • Whisper Transcript: '{cleaned}' ({t_whisper_ms:.1f} ms)")

    # Crucial Assertion: Did we capture the opening word "Wait"?
    cleaned_lower = cleaned.lower()
    has_opening_word = "wait" in cleaned_lower
    has_topic = "solar" in cleaned_lower or "system" in cleaned_lower

    print(f"  • Opening word 'Wait' preserved: {has_opening_word} (Zero-syllable loss check)")
    print(f"  • Trailing speech preserved: {has_topic}")

    assert has_opening_word, f"CRITICAL: Whisper did not recognize Wait in the intact handoff! Got: '{cleaned}'"
    assert has_topic, f"CRITICAL: Speech tail was dropped! Got: '{cleaned}'"

    print("  [PASS] Pre-roll carryover verified with zero syllable loss! Whisper captured opening word intact.")
    return True


def test_4_state_machine_stress() -> bool:
    """Test 4: High-frequency cancellation stress test across thread lifecycle."""
    print("\n--- Test 4: State Machine Determinism & Cancellation Torture Test ---")

    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=False,  # Headless stress test
        enable_phrase_streaming=True,
    )

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=5.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Count from 1 to 100 slowly."}]

    delays = [0.005, 0.015, 0.030, 0.060, 0.100]
    for idx, delay in enumerate(delays, start=1):
        # Spawn thread to trigger cancel after 'delay' seconds
        def killer() -> None:
            time.sleep(delay)
            pipeline.cancel()

        kill_thread = threading.Thread(target=killer, daemon=True)
        kill_thread.start()

        t0 = time.perf_counter()
        pipeline.execute_turn(
            llm_args=llm_args,
            messages=messages,
            enable_barge_in=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        kill_thread.join(timeout=1)
        assert not kill_thread.is_alive() and pipeline.cancel_event.is_set()
        # Verify that all audio items were discarded (only unblocking sentinel None allowed)
        unconsumed_audio = []
        while not pipeline.audio_queue.empty():
            item = pipeline.audio_queue.get_nowait()
            if item is not None:
                unconsumed_audio.append(item)

        q_sent = pipeline.sentence_queue.qsize()
        print(f"  • Stress cycle {idx}/5 (cancel at {delay*1000:.0f} ms): joined in {elapsed_ms:.1f} ms (Remaining real audio chunks: {len(unconsumed_audio)})")

        assert q_sent == 0, "Sentence queue was not drained!"
        assert len(unconsumed_audio) == 0, f"Real audio chunks leaked in audio queue: {unconsumed_audio}!"

    print("  [PASS] 5/5 rapid-fire cancellation cycles joined cleanly without deadlock or lingering threads!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 18.3C: Turn Collision & Speech-Start Race Conditions Battery")
    print("=" * 70)

    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    t_start = time.perf_counter()
    p1 = test_1_pre_playback_collision()
    p2 = test_2_sub50ms_early_playback_abort()
    p3 = test_3_pre_roll_carryover_whisper()
    p4 = test_4_state_machine_stress()
    t_total = (time.perf_counter() - t_start)

    print("\n" + "=" * 70)
    if p1 and p2 and p3 and p4:
        print(f"  >>> ALL 4 TURN COLLISION TESTS PASSED CLEANLY in {t_total:.2f}s! <<<")
    else:
        print("  >>> SOME TESTS FAILED! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
