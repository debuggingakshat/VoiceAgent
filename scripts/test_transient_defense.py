# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial Verification Battery for Transient Noise & Hallucination Defense (Stage 18.2C).

Tests the combined Tier 1 (DSP Transient Discriminator) and Tier 2 (Whisper Hallucination Filter) against:
1. Impulsive mechanical transients (aggressive typing, keyclicks, desk taps).
2. Low-frequency acoustic thuds & coughs (throat clearing, breath pops).
3. Short conversational speech retention ("Yes", "Stop", "Hey", "No", "Bye") verifying 100% responsiveness.
4. Silence & ambient white noise rejection.
5. Real speech embedded with bracketed acoustic descriptors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# Ensure scripts dir is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from scipy.signal import resample_poly

from detect_speech import (
    DEFAULT_VAD_MODEL,
    SAMPLE_RATE,
    SileroVAD,
    compute_dsp_metrics,
    is_impulsive_transient,
    listen_and_endpoint,
)
from piper.voice import PiperVoice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL
from transcribe_audio import clean_transcript, is_whisper_hallucination, transcribe


def generate_keystroke_train(duration_sec: float = 1.0, clicks_per_sec: int = 8) -> np.ndarray:
    """Generate synthetic train of impulsive mechanical plastic keyclicks."""
    total_samples = int(SAMPLE_RATE * duration_sec)
    audio = np.zeros(total_samples, dtype=np.float32)
    step = total_samples // clicks_per_sec

    np.random.seed(42)
    for pos in range(step // 2, total_samples - 200, step):
        # Sharp impact impulse: 120 samples of steep exponential decay broadband burst
        decay = np.exp(-np.linspace(0, 6, 120))
        impulse = np.random.randn(120).astype(np.float32) * decay * 0.45
        audio[pos : pos + 120] += impulse

    return audio


def generate_cough_thump(duration_sec: float = 1.0) -> np.ndarray:
    """Generate synthetic low-frequency acoustic thump / cough burst."""
    total_samples = int(SAMPLE_RATE * duration_sec)
    audio = np.zeros(total_samples, dtype=np.float32)

    # 400 ms burst of low-frequency rumble (80 Hz) + turbulent airflow noise
    burst_len = int(SAMPLE_RATE * 0.40)
    t = np.linspace(0, 0.40, burst_len, endpoint=False)
    decay = np.exp(-t * 9.0)
    thump = np.sin(2 * np.pi * 85.0 * t) * 0.6
    turbulence = np.random.randn(burst_len) * 0.25
    audio[:burst_len] = ((thump + turbulence) * decay).astype(np.float32)

    return audio


def synthesize_word_16k(voice: PiperVoice, word: str) -> np.ndarray:
    """Synthesize a short word using Piper and resample to 16,000 Hz."""
    chunks = list(voice.synthesize(word))
    raw = np.concatenate([c.audio_float_array for c in chunks])
    # Piper outputs 22050 Hz -> resample to 16000 Hz (ratio 320 / 441)
    resampled = resample_poly(raw, 320, 441).astype(np.float32)
    return resampled


def run_automated_adversarial_battery() -> bool:
    """Run full automated verification battery (Stage 18.2C)."""
    print("=" * 70)
    print(" Stage 18.2C: Adversarial Transient Noise & Hallucination Defense Battery")
    print("=" * 70)

    # -------------------------------------------------------------
    # Category 1: Mechanical Keystrokes & Keyclicks (Tier 1 DSP)
    # -------------------------------------------------------------
    print("\n--- Category 1: Mechanical Keystrokes & Keyclicks ---")
    keystrokes = generate_keystroke_train(duration_sec=1.0, clicks_per_sec=8)
    is_tr, m = is_impulsive_transient(keystrokes, sample_rate=SAMPLE_RATE)
    txt, lat, eng = transcribe(keystrokes)

    print(f"  • DSP Metrics: SFM = {m['sfm']:.4f} (>= 0.40), HFER = {m['hfer']:.4f} (>= 0.40), ZCR = {m['zcr']:.3f}")
    print(f"  • Tier 1 (DSP): Classified as Impulsive Transient? {is_tr}")
    print(f"  • Tier 2 (Whisper): Transcript emitted: {repr(txt)} ({lat:.1f} ms via {eng})")

    assert is_tr, "Expected keystrokes to be identified as impulsive transient by Tier 1 DSP!"
    assert txt == "", f"Expected empty transcript for keystrokes, got {repr(txt)}"
    print("  \033[32m[PASS] Keystrokes completely suppressed! 0 phantom turns generated.\033[0m")

    # -------------------------------------------------------------
    # Category 2: Low-Frequency Thuds & Coughs (Tier 2 Whisper Filter)
    # -------------------------------------------------------------
    print("\n--- Category 2: Low-Frequency Thuds & Coughs ---")
    cough = generate_cough_thump(duration_sec=1.0)
    is_tr, m = is_impulsive_transient(cough, sample_rate=SAMPLE_RATE)
    txt, lat, eng = transcribe(cough)

    print(f"  • DSP Metrics: SFM = {m['sfm']:.4f}, HFER = {m['hfer']:.4f}, ZCR = {m['zcr']:.3f}")
    print(f"  • Tier 1 (DSP): Classified as Impulsive Transient? {is_tr}")
    print(f"  • Tier 2 (Whisper): Clean transcript emitted: {repr(txt)} ({lat:.1f} ms via {eng})")

    assert txt == "", f"Expected empty transcript for cough/thump, got {repr(txt)}"
    print("  \033[32m[PASS] Coughs & thumps completely suppressed! 0 phantom turns generated.\033[0m")

    # -------------------------------------------------------------
    # Category 3: Short Speech Retention ("Yes", "Stop", "Hey", "No", "Bye")
    # -------------------------------------------------------------
    print("\n--- Category 3: Short Conversational Speech Retention (100% Responsiveness) ---")
    if not DEFAULT_PIPER_MODEL.exists():
        print(f"  Error: Piper model not found at {DEFAULT_PIPER_MODEL}")
        return False

    voice = PiperVoice.load(str(DEFAULT_PIPER_MODEL))
    short_words = ["Yes.", "Stop.", "Hey.", "No.", "Bye."]
    vad_pad = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)

    for word in short_words:
        audio = synthesize_word_16k(voice, word)
        is_tr, m = is_impulsive_transient(audio, sample_rate=SAMPLE_RATE)
        padded_audio = np.concatenate([vad_pad, audio, vad_pad])
        txt, lat, eng = transcribe(padded_audio)

        print(f"  • Word: {word:6} -> SFM={m['sfm']:.4f}, HFER={m['hfer']:.4f} -> Transient? {is_tr!s:5} -> Transcript: {repr(txt)} ({lat:.1f} ms)")
        assert not is_tr, f"Word {repr(word)} was falsely flagged as transient!"
        assert len(txt) > 0, f"Word {repr(word)} was falsely dropped by hallucination filter!"
        # Check transcript normalized match
        norm_expected = word.strip(".,!?").lower()
        norm_actual = txt.strip(".,!?").lower()
        assert norm_expected in norm_actual or norm_actual in norm_expected, (
            f"Transcript mismatch: expected {norm_expected}, got {norm_actual}"
        )

    print("  \033[32m[PASS] All 5 short speech commands preserved with 100% responsiveness!\033[0m")

    # -------------------------------------------------------------
    # Category 4: Silence & Ambient Noise Discard
    # -------------------------------------------------------------
    print("\n--- Category 4: Silence & Ambient White Noise Discard ---")
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    noise = (np.random.randn(SAMPLE_RATE) * 0.05).astype(np.float32)

    txt_silence, _, _ = transcribe(silence)
    txt_noise, _, _ = transcribe(noise)

    assert txt_silence == "", f"Expected silence to yield '', got {repr(txt_silence)}"
    assert txt_noise == "", f"Expected white noise to yield '', got {repr(txt_noise)}"
    print("  \033[32m[PASS] Silence and ambient noise safely discarded as empty string!\033[0m")

    # -------------------------------------------------------------
    # Category 5: Real Speech with Acoustic Descriptors
    # -------------------------------------------------------------
    print("\n--- Category 5: Speech Embedded with Acoustic Labels ---")
    mixed_transcript = "[Music] Tell me about the solar system."
    cleaned_mixed = clean_transcript(mixed_transcript)
    assert cleaned_mixed == "Tell me about the solar system.", f"Unexpected: {repr(cleaned_mixed)}"
    print(f"  • Input:  {repr(mixed_transcript)}")
    print(f"  • Output: {repr(cleaned_mixed)}")
    print("  \033[32m[PASS] Embedded tag stripped while user utterance was preserved intact!\033[0m")

    print("\n" + "=" * 70)
    print("  >>> ALL ADVERSARIAL STRESS TESTS PASSED WITH 100% ACCURACY! <<<")
    print("=" * 70)
    return True


def run_live_microphone_test() -> None:
    """Run an interactive 10-second live microphone stress test."""
    print("=" * 70)
    print(" Live Microphone Transient Stress Test (Stage 18.2C)")
    print("=" * 70)
    print("\nInstructions:")
    print("  1. When prompted, type aggressively on your keyboard or tap your desk.")
    print("  2. Watch the live DSP Transient Discriminator intercept and filter the spikes.")
    print("  3. Then speak a short word (e.g. 'Yes' or 'Hi') and verify it is captured.")
    print("\nInitializing Silero VAD...")
    vad = SileroVAD(DEFAULT_VAD_MODEL)

    print("\n🎤 Listening for 10 seconds. Type or tap your desk now! (Press Ctrl+C to stop)...")
    try:
        endpoint_res = listen_and_endpoint(
            vad=vad,
            threshold=0.5,
            silence_threshold_ms=800.0,
            listen_timeout_sec=10.0,
            verbose=True,
        )
        if endpoint_res is not None:
            audio, metrics = endpoint_res
            txt, lat, eng = transcribe(audio)
            print(f"\nFinal Turn Captured: {repr(txt)} ({lat:.1f} ms via {eng})")
        else:
            print("\nListening session timed out with 0 phantom turns! Transients successfully filtered.")
    except KeyboardInterrupt:
        print("\nLive test stopped by user.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Adversarial Verification Battery for Stage 18.2")
    parser.add_argument(
        "--live",
        action="store_true",
        help="run an interactive live microphone session to test keyboard typing and desk taps",
    )
    args = parser.parse_args()

    if args.live:
        run_live_microphone_test()
    else:
        success = run_automated_adversarial_battery()
        if not success:
            sys.exit(1)


if __name__ == "__main__":
    main()
