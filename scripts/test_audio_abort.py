# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Micro-benchmark and verification tool for PortAudio stream abort and full-duplex operation.

Tests:
1. Abort call duration measures software return, excluding physical speaker cutoff.
2. Verify simultaneous 16 kHz input and 22.05 kHz tone output.
3. Check queue cancellation and estimated spoken context.
4. Optional live acoustic test: plays synthetic speech and aborts immediately when user speaks into microphone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import sounddevice as sd

from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SAMPLE_RATE as VAD_SAMPLE_RATE, SileroVAD
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL

TONE_SAMPLE_RATE = 22050


def run_abort_timing_test() -> tuple[float, bool]:
    """Test 1: Measure raw hardware abort execution latency and clean thread join."""
    print("\n[Test 1/4] Measuring PortAudio stream.abort() call duration...")

    # Generate 4.0 seconds of synthetic audio (sine tone)
    duration_sec = 4.0
    t = np.linspace(0, duration_sec, int(TONE_SAMPLE_RATE * duration_sec), endpoint=False, dtype=np.float32)
    test_audio = 0.15 * np.sin(2 * np.pi * 440.0 * t)

    abort_event = threading.Event()
    worker_error: Exception | None = None
    chunks_written = 0
    chunk_size = 1024  # ~46 ms chunks

    stream = sd.OutputStream(
        samplerate=TONE_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=chunk_size,
    )
    stream.start()

    def playback_worker() -> None:
        nonlocal worker_error, chunks_written
        offset = 0
        try:
            while offset < len(test_audio) and not abort_event.is_set():
                chunk = test_audio[offset : offset + chunk_size]
                if len(chunk) < chunk_size:
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
                stream.write(chunk)
                chunks_written += 1
                offset += chunk_size
        except Exception as err:
            # When abort() is called, PortAudio halts the stream, causing concurrent write to exit
            if not abort_event.is_set():
                worker_error = err

    thread = threading.Thread(target=playback_worker, daemon=True)
    thread.start()

    try:
        time.sleep(0.40)
        abort_event.set()
        t0 = time.perf_counter()
        stream.abort()
        abort_latency_ms = (time.perf_counter() - t0) * 1000.0
        active = stream.active
    finally:
        abort_event.set()
        thread.join(timeout=1.0)
        stream.close()
    is_clean = worker_error is None and not active and not thread.is_alive() and chunks_written > 0

    print(f"  -> Software stream.abort() completed in {abort_latency_ms:.2f} ms")
    print(f"  -> Stream active state after abort: {active} (Expected: False)")
    print(f"  -> Worker thread joined cleanly: {is_clean} (Error: {worker_error})")

    return abort_latency_ms, is_clean


def run_full_duplex_test() -> tuple[int, int, bool]:
    """Test 2: Verify simultaneous 16 kHz microphone input and 22.05 kHz speaker output."""
    print("\n[Test 2/4] Verifying concurrent Full-Duplex audio stability...")

    duration_sec = 2.0
    t = np.linspace(0, duration_sec, int(TONE_SAMPLE_RATE * duration_sec), endpoint=False, dtype=np.float32)
    output_audio = 0.10 * np.sin(2 * np.pi * 520.0 * t)

    mic_frames_captured = 0
    stop_mic = threading.Event()
    mic_error: Exception | None = None

    def mic_listener() -> None:
        nonlocal mic_frames_captured, mic_error
        try:
            with sd.InputStream(
                samplerate=VAD_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=FRAME_SIZE,
            ) as in_stream:
                while not stop_mic.is_set():
                    data, overflow = in_stream.read(FRAME_SIZE)
                    mic_frames_captured += 1
        except Exception as e:
            mic_error = e

    mic_thread = threading.Thread(target=mic_listener, daemon=True)
    mic_thread.start()

    # While mic is actively recording, write to OutputStream
    output_frames_written = 0
    try:
        with sd.OutputStream(
            samplerate=TONE_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=1024,
        ) as out_stream:
            offset = 0
            while offset < len(output_audio):
                chunk = output_audio[offset : offset + 1024]
                if len(chunk) < 1024:
                    chunk = np.pad(chunk, (0, 1024 - len(chunk)))
                out_stream.write(chunk)
                output_frames_written += 1
                offset += 1024
    finally:
        stop_mic.set()
        mic_thread.join(timeout=1.0)

    is_stable = not mic_thread.is_alive() and mic_error is None and mic_frames_captured > 30
    print(f"  -> Captured {mic_frames_captured} input frames @ 16 kHz during active playback")
    print(f"  -> Delivered {output_frames_written} output blocks @ 22.05 kHz to hardware")
    print(f"  -> Full-duplex stability verified: {is_stable} (Error: {mic_error})")

    return mic_frames_captured, output_frames_written, is_stable


def run_queue_purge_test(voice_model_path: Path) -> bool:
    """Test 3: Verify atomic queue purging, thread cancellation, and drain safety."""
    print("\n[Test 3/4] Verifying atomic queue purging and thread cancellation...")
    from streaming_pipeline import StreamingPipeline

    voice = load_piper_voice(voice_model_path)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)

    # Pre-fill queues with simulated pending sentences and audio blocks
    pipeline.sentence_queue.put("Sentence 1 to be discarded")
    pipeline.sentence_queue.put("Sentence 2 to be discarded")
    dummy_audio = np.zeros(1024, dtype=np.float32)
    pipeline.audio_queue.put(("Sentence 1", dummy_audio, 50.0, time.perf_counter()))

    # Trigger cancel()
    t0 = time.perf_counter()
    pipeline.cancel()
    t1 = time.perf_counter()
    purge_dur_ms = (t1 - t0) * 1000.0

    # Verify queues are purged
    sentence_remaining = []
    while not pipeline.sentence_queue.empty():
        item = pipeline.sentence_queue.get_nowait()
        if item is not None:
            sentence_remaining.append(item)

    audio_remaining = []
    while not pipeline.audio_queue.empty():
        item = pipeline.audio_queue.get_nowait()
        if item is not None:
            audio_remaining.append(item)

    is_purged = (len(sentence_remaining) == 0) and (len(audio_remaining) == 0) and pipeline.cancel_event.is_set()
    print(f"  -> Queue purge and cancellation completed in {purge_dur_ms:.3f} ms")
    print(f"  -> Pending sentences discarded: {is_purged} (Remaining: {sentence_remaining})")
    print(f"  -> Pending audio blocks discarded: {is_purged} (Remaining: {len(audio_remaining)})")
    print(f"  -> Atomic cancellation verified: {is_purged}")
    return is_purged


def run_partial_context_test() -> bool:
    """Test 4: Verify sample-based estimated audio-to-text mapping and partial context preservation."""
    print("\n[Test 4/4] Verifying sample-based estimated partial context preservation...")
    from text_chunker import is_stall_phrase, truncate_sentence_to_duration

    sent = "Your appointment is currently scheduled for Friday at three PM."
    total_samples = 44100  # 2.0s @ 22.05 kHz
    truncated = truncate_sentence_to_duration(sent, samples_played=22050, total_samples=total_samples)

    assert "— [interrupted]" in truncated
    assert "scheduled" in truncated or "Friday" in truncated
    assert not truncated.endswith("three PM.— [interrupted]")

    assert is_stall_phrase("Wait.") is True
    assert is_stall_phrase("Hold on") is True
    assert is_stall_phrase("Wait, what is 2+2?") is False

    print(f"  -> Truncated spoken sentence: \"{truncated}\"")
    print("  -> Partial context preservation verified: True")
    print("  -> Stall phrase edge case handled: True")
    return True


def run_live_interruption_test(voice_model_path: Path, vad_model_path: Path) -> None:
    """Interactive spoken test: agent speaks, user interrupts into mic."""
    print("\n[Live Test] Interactive Spoken Interruption (Barge-In) Test")
    print("Tip: Put on headphones. The agent will begin speaking a long paragraph.")
    print("Speak into your microphone at any time (e.g. 'Wait!' or 'Stop!') to trigger immediate abort.\n")

    print("Loading models...")
    voice = load_piper_voice(voice_model_path)
    vad = SileroVAD(vad_model_path)

    long_text = (
        "Classical mechanics describes the motion of macroscopic objects under forces like gravity "
        "and friction, using deterministic equations such as Newton's laws to predict exact trajectories. "
        "However, when exploring the atomic scale, quantum mechanics reveals that physical properties "
        "exist as probabilities, and particles can exhibit wave-particle duality and entanglement."
    )

    print("Synthesizing test speech...")
    audio_chunks = [chunk.audio_float_array for chunk in voice.synthesize(long_text)]
    full_audio = np.concatenate(audio_chunks)
    audio_dur = len(full_audio) / voice.config.sample_rate
    print(f"Synthesized {audio_dur:.2f}s of speech. Beginning full-duplex playback...")

    interrupted = False
    abort_event = threading.Event()
    t_interruption_onset: float | None = None
    t_abort_finished: float | None = None
    samples_played = 0

    out_stream = sd.OutputStream(
        samplerate=voice.config.sample_rate,
        channels=1,
        dtype="float32",
        blocksize=1024,
    )
    out_stream.start()

    def playback_thread() -> None:
        nonlocal samples_played
        offset = 0
        try:
            while offset < len(full_audio) and not abort_event.is_set():
                blk = full_audio[offset : offset + 1024]
                if len(blk) < 1024:
                    blk = np.pad(blk, (0, 1024 - len(blk)))
                out_stream.write(blk)
                samples_played += len(blk)
                offset += 1024
        except Exception:
            pass

    th = threading.Thread(target=playback_thread, daemon=True)
    th.start()

    # Concurrently monitor microphone with Silero VAD (Stage 13: 160 ms sustained watermark, prob >= 0.80)
    sustained_speech_frames = 0
    required_frames = 5  # 5 frames * 32 ms = 160 ms
    prob_threshold = 0.80

    with sd.InputStream(
        samplerate=VAD_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SIZE,
    ) as in_stream:
        while out_stream.active and not abort_event.is_set():
            data, _ = in_stream.read(FRAME_SIZE)
            chunk_flat = data.flatten()
            prob = vad.step(chunk_flat)

            if prob >= prob_threshold:
                if sustained_speech_frames == 0:
                    t_interruption_onset = time.perf_counter()
                sustained_speech_frames += 1

                if sustained_speech_frames >= required_frames:
                    # Sustained speech confirmed -> trigger immediate hardware abort!
                    interrupted = True
                    abort_event.set()
                    out_stream.abort()
                    t_abort_finished = time.perf_counter()
                    print("\n>>> BARGE-IN DETECTED! <<< User interrupted while agent was speaking!")
                    break
            else:
                # Reset counter if acoustic disturbance drops (coughs, microphone taps)
                sustained_speech_frames = 0

    th.join(timeout=1.0)
    out_stream.close()

    if interrupted and t_interruption_onset and t_abort_finished:
        stopping_latency_ms = (t_abort_finished - t_interruption_onset) * 1000.0
        played_sec = samples_played / voice.config.sample_rate
        print("\n--- Interruption Performance Metrics ---")
        print(f"Audio duration played before abort: {played_sec:.2f}s / {audio_dur:.2f}s")
        print(f"Sustained speech qualification:      {required_frames * FRAME_SIZE / VAD_SAMPLE_RATE * 1000.0:.1f} ms")
        print(f"Measured Interruption Stopping Latency: {stopping_latency_ms:.2f} ms")
        print(f"Hardware Abort Verified: Playback stopped {audio_dur - played_sec:.2f}s early!")
        print("----------------------------------------\n")
    else:
        print("\nPlayback completed without interruption.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test PortAudio abort and full-duplex interruption engine.")
    parser.add_argument("--live", action="store_true", help="run interactive spoken interruption test with microphone")
    parser.add_argument("--voice-model", type=Path, default=DEFAULT_PIPER_MODEL)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL)
    args = parser.parse_args()

    print("========================= PortAudio Abort & Full-Duplex Test =========================")

    # Run automated self-tests
    lat_ms, clean_abort = run_abort_timing_test()
    mic_frames, out_frames, duplex_ok = run_full_duplex_test()
    purge_ok = run_queue_purge_test(args.voice_model)
    context_ok = run_partial_context_test()

    assert clean_abort, "Abort test failed!"
    assert duplex_ok, "Full-duplex test failed!"
    assert purge_ok, "Queue purge test failed!"
    assert context_ok, "Partial context test failed!"

    print("\n--- Automated Full-Duplex, Abort, Queue Purging & Context Tests Passed Successfully! ---")

    if args.live:
        run_live_interruption_test(args.voice_model, args.vad_model)
    else:
        print("\nTip: To test live acoustic interruption with your microphone, pass --live:")
        print("  uv run python scripts/test_audio_abort.py --live")


if __name__ == "__main__":
    main()
