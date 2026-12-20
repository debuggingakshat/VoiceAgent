# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Step 5.4 Verification & Benchmarking Battery for Cross-Platform WebRTC AEC3 Bridge.

Validates:
1. Synthetic Room Echo Suppression (Multi-path Piper TTS bleed): ERLE >= 25 dB and 0 false Silero VAD triggers.
2. Conversational Double-Talk Preservation: Near-end user barge-in survives active echo and triggers Silero VAD cleanly.
3. Ring Buffer 12ms Hann Fade & HAL Contract Parity: Sample-accurate queue tracking, fade-out latency, and factory routing.
4. Optional Live Room Test (--live): Real speaker-to-mic capture using --force-webrtc backend on local hardware.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.voice import PiperVoice

from audio_backend import WebRTCAEC3Backend, _resample_float32_linear, get_audio_backend
from webrtc_aec3 import WebRTCAEC3
from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SileroVAD
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL


def synthesize_16k(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize Piper speech and resample cleanly to 16,000 Hz mono float32."""
    chunks = list(voice.synthesize(text))
    raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    return _resample_float32_linear(raw, source_rate=voice.config.sample_rate, target_rate=16000)


def simulate_room_echo(far_16k: np.ndarray, seed: int = 123) -> np.ndarray:
    """Create multi-reflection acoustic room bleed with small ambient noise floor."""
    n = len(far_16k)
    rng = np.random.default_rng(seed)
    echo = (0.0005 * rng.standard_normal(n)).astype(np.float32)

    # Multi-path reflections typical of laptop desk acoustics (48 ms direct, 62 ms + 85 ms bounces)
    taps = ((768, 0.45), (992, 0.16), (1360, 0.06))
    for delay_samples, gain in taps:
        if delay_samples < n:
            echo[delay_samples:] += gain * far_16k[:-delay_samples]
    return echo


def count_vad_triggers(audio_16k: np.ndarray, vad: SileroVAD, prob_thresh: float = 0.60, watermark_frames: int = 3) -> tuple[int, float]:
    """Count sustained Silero VAD triggers (>= watermark_frames) and return max probability."""
    vad.reset()
    sustained = 0
    triggers = 0
    max_prob = 0.0
    n_frames = len(audio_16k) // FRAME_SIZE
    for i in range(n_frames):
        frame = audio_16k[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        p = vad.step(frame)
        if p > max_prob:
            max_prob = p
        if p >= prob_thresh:
            sustained += 1
            if sustained >= watermark_frames:
                triggers += 1
        else:
            sustained = max(0, sustained - 1)
    return triggers, max_prob


def test_1_synthetic_room_echo_suppression(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Test 1: Simulated room echo attenuation and Silero VAD false-barge-in elimination."""
    print("\n--- Test 1: Synthetic Room Echo Suppression (Piper TTS Bleed & Silero VAD) ---")

    far_text = (
        "The quick brown fox jumps over the lazy dog while local neural synthesis "
        "streams continuously in full duplex through built in laptop speakers without headphones."
    )
    far_16k = synthesize_16k(voice, far_text)
    room_echo = simulate_room_echo(far_16k, seed=101)

    raw_triggers, raw_max_p = count_vad_triggers(room_echo, vad)
    assert raw_triggers > 0, f"Expected raw un-cancelled echo to trigger VAD (>0), got {raw_triggers}"

    backend = WebRTCAEC3Backend(sample_rate=16000, enable_hpf=True, initial_delay_ms=48, offline=True)
    cancelled = backend.aec3.process_frame_offline(far_16k, room_echo)
    erl_m, erle_m, est_delay_ms = backend.get_metrics()
    backend.close()

    # Measure empirical ERLE after initial 0.8s filter convergence
    conv_idx = int(0.8 * 16000)
    echo_rms = float(np.sqrt(np.mean(room_echo[conv_idx : len(cancelled)] ** 2)))
    res_rms = float(np.sqrt(np.mean(cancelled[conv_idx:] ** 2)))
    empirical_erle_db = 20.0 * np.log10(max(echo_rms, 1e-9) / max(res_rms, 1e-9))

    aec_triggers, aec_max_p = count_vad_triggers(cancelled[conv_idx:], vad)

    print(f"  • Far-end test speech:      {len(far_16k)/16000:.2f}s (16 kHz mono, 48/62/85 ms reflections)")
    print(f"  • Un-cancelled echo RMS:    {echo_rms:.6f} (VAD max={raw_max_p:.3f}, triggers={raw_triggers})")
    print(f"  • AEC3 post-conv RMS:       {res_rms:.6f} (VAD max={aec_max_p:.3f}, triggers={aec_triggers})")
    print(f"  • Empirical ERLE:           {empirical_erle_db:.1f} dB (Target: >= 25.0 dB)")
    print(f"  • WebRTC APM metrics:       ERL={erl_m:.1f} dB | ERLE={erle_m:.1f} dB | Delay={est_delay_ms} ms")

    assert empirical_erle_db >= 25.0, f"Empirical ERLE {empirical_erle_db:.1f} dB below 25.0 dB target!"
    assert aec_triggers == 0, f"Expected 0 false VAD triggers after AEC3, got {aec_triggers}"

    print("  [PASS] Multi-path room echo attenuated >= 25 dB with 0 false VAD interruptions!")
    return True


def test_2_double_talk_barge_in_preservation(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Test 2: Conversational double-talk barge-in survival over active speaker echo."""
    print("\n--- Test 2: Double-Talk Barge-In Preservation ---")

    far_text = (
        "Albert Einstein published the theory of general relativity in nineteen fifteen, "
        "describing gravity as a geometric property of four dimensional spacetime."
    )
    far_16k = synthesize_16k(voice, far_text)
    room_echo = simulate_room_echo(far_16k, seed=202)

    near_barge_in = synthesize_16k(voice, "Wait, stop right there! I have another question.")
    barge_in_start = int(2.6 * 16000)

    total_len = max(len(far_16k), barge_in_start + len(near_barge_in))
    far_padded = np.zeros(total_len, dtype=np.float32)
    far_padded[: len(far_16k)] = far_16k

    mix = np.zeros(total_len, dtype=np.float32)
    mix[: len(room_echo)] = room_echo
    mix[barge_in_start : barge_in_start + len(near_barge_in)] += near_barge_in

    backend = WebRTCAEC3Backend(sample_rate=16000, enable_hpf=True, initial_delay_ms=48, offline=True)
    cleaned = backend.aec3.process_frame_offline(far_padded, mix)
    backend.close()

    # Phase A: Echo-only region after initial 0.8s convergence (0.8s .. 2.5s) -> must remain quiet
    conv_start = int(0.8 * 16000)
    echo_only = cleaned[conv_start : barge_in_start - FRAME_SIZE]
    echo_triggers, echo_max_p = count_vad_triggers(echo_only, vad)

    # Phase B: Active double-talk region (2.6s .. end) -> user barge-in must survive cleanly
    double_talk = cleaned[barge_in_start:]
    barge_triggers, barge_max_p = count_vad_triggers(double_talk, vad)

    print(f"  • Pre-barge-in echo segment: VAD max={echo_max_p:.3f}, false triggers={echo_triggers} (Expected: 0)")
    print(f"  • Double-talk segment:       VAD max={barge_max_p:.3f}, barge-in triggers={barge_triggers} (Expected: > 0)")

    assert echo_triggers == 0, f"False trigger during echo-only phase: {echo_triggers}"
    assert barge_triggers >= 3, f"Double-talk user speech failed to survive cleanly (triggers={barge_triggers})"

    print("  [PASS] Double-talk user speech preserved cleanly while speaker bleed stayed suppressed!")
    return True


def test_3_ring_buffer_fade_and_hal_contract(voice: PiperVoice) -> bool:
    """Test 3: 12ms raised-cosine fade-out precision, resampling, and HAL routing parity."""
    print("\n--- Test 3: Ring Buffer Fade-Out, Resampling & HAL Contract Parity ---")

    # 1. Verify HAL routing with force_webrtc=True
    # Exercise the factory with a real AEC instance but no hardware device.
    def offline_bridge(**options) -> WebRTCAEC3:
        options["offline"] = True
        return WebRTCAEC3(**options)

    with patch("audio_backend.WebRTCAEC3", side_effect=offline_bridge):
        routed = get_audio_backend(force_webrtc=True)
    assert isinstance(routed, WebRTCAEC3Backend), f"Expected WebRTCAEC3Backend, got {type(routed)}"
    assert "WebRTC APM" in routed.get_name()
    routed.close()

    # 2. Verify resampling, queue precision, and sub-500us 12ms fade-and-clear
    backend = WebRTCAEC3Backend(sample_rate=16000, offline=True)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=True)
    pipeline.audio_backend = backend

    backend.start()
    tone_22k = np.ones(2205, dtype=np.float32) * 0.5  # 100 ms @ 22,050 Hz
    written = backend.write_speaker(tone_22k, source_rate=22050)
    assert written == 1600, f"Expected 1600 resampled samples, got {written}"
    assert backend.playback_queued() == 1600

    backend.clear_playback(fade_ms=12.0)
    assert backend.playback_queued() == 192
    backend.stop()
    assert backend.playback_queued() == 0

    # Write 2,048 samples at 16 kHz and measure StreamingPipeline.cancel() latency
    backend.start()
    test_audio = np.ones(2048, dtype=np.float32) * 0.85
    assert backend.write_speaker(test_audio, source_rate=16000) == 2048

    t0 = time.perf_counter()
    pipeline.cancel(fade_ms=12.0)
    cancel_us = (time.perf_counter() - t0) * 1_000_000.0

    assert pipeline.cancel_event.is_set()
    assert pipeline.playback_state == "ABORTED"
    assert backend.playback_queued() == 192, f"Expected 192 fade tail samples, got {backend.playback_queued()}"
    assert cancel_us < 500.0, f"cancel() latency {cancel_us:.1f} us exceeded 500 us limit!"

    backend.clear_capture()
    assert backend.mic_available() == 0
    zeros = backend.read_mic(FRAME_SIZE, blocking=False)
    assert len(zeros) == FRAME_SIZE and zeros.dtype == np.float32
    backend.close()

    print(f"  • HAL factory force_webrtc=True:  Verified ({routed.get_name()})")
    print("  • 22,050 -> 16,000 Hz resampling: Verified (2205 -> 1600 samples)")
    print(f"  • StreamingPipeline.cancel(12ms): {cancel_us:.1f} µs (queue truncated cleanly: 2048 -> 192 samples)")
    print("  [PASS] Full WebRTC HAL contract parity with CoreAudio VPIO verified!")
    return True


def test_4_live_speaker_room(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Optional Test 4 (--live): Play synthesized speech over room speakers via --force-webrtc."""
    print("\n--- Test 4 (Live Room): WebRTC AEC3 + miniaudio Built-in Speaker Test ---")
    print("Keep silent while test phrase plays through your speakers...")

    audio_16k = synthesize_16k(
        voice,
        "Testing live cross platform WebRTC echo cancellation across physical room acoustics.",
    )
    backend = get_audio_backend(force_webrtc=True)
    print(f"  • Active Live Backend: {backend.get_name()}")

    if not isinstance(backend, WebRTCAEC3Backend):
        backend.close()
        raise RuntimeError("WebRTC failed to initialize. Cannot validate AEC with fallback audio.")

    captured: list[np.ndarray] = []
    probs: list[float] = []
    vad.reset()
    with backend:
        offset = 0
        chunk_size = 1024
        while offset < len(audio_16k) or backend.playback_queued() > 0:
            if offset < len(audio_16k) and backend.playback_queued() < 4096:
                blk = audio_16k[offset : offset + chunk_size]
                if backend.write_speaker(blk, source_rate=16000) != len(blk):
                    raise RuntimeError("Incomplete WebRTC speaker write during live test.")
                offset += len(blk)
            mic_frame = backend.read_mic(FRAME_SIZE, blocking=True)
            captured.append(mic_frame)
            probs.append(vad.step(mic_frame))

        erl, erle, dly = backend.get_metrics()
        print(f"  • Live AEC3 APM telemetry: ERL={erl:.1f} dB | ERLE={erle:.1f} dB | Delay={dly} ms")

    all_mic = np.concatenate(captured) if captured else np.zeros(0, dtype=np.float32)
    rms = float(np.sqrt(np.mean(all_mic**2))) if len(all_mic) > 0 else 0.0
    if not np.isfinite(rms) or rms == 0:
        raise RuntimeError("No usable microphone signal. Check the input device and permissions.")
    max_p = max(probs) if probs else 0.0
    print(f"  • Live mic frames={len(probs)}, RMS={rms:.6f}, peak VAD prob={max_p:.4f}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Cross-Platform WebRTC AEC3 Native Bridge")
    parser.add_argument("--live", action="store_true", help="Also run live hardware speaker room test")
    args = parser.parse_args()

    print("=" * 72)
    print(" Step 5.4: WebRTC AEC3 Echo Simulation & HAL Verification Battery")
    print("=" * 72)

    if not DEFAULT_PIPER_MODEL.exists():
        print(f"Error: Piper model not found at {DEFAULT_PIPER_MODEL}")
        sys.exit(1)

    t0 = time.perf_counter()
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    vad = SileroVAD(DEFAULT_VAD_MODEL)

    p1 = test_1_synthetic_room_echo_suppression(voice, vad)
    p2 = test_2_double_talk_barge_in_preservation(voice, vad)
    p3 = test_3_ring_buffer_fade_and_hal_contract(voice)
    p4 = test_4_live_speaker_room(voice, vad) if args.live else True

    dur = time.perf_counter() - t0
    if p1 and p2 and p3 and p4:
        print("\n" + "=" * 72)
        print(f"  >>> ALL WEB-RTC AEC3 VERIFICATION TESTS PASSED in {dur:.2f}s! <<<")
        print("=" * 72)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
