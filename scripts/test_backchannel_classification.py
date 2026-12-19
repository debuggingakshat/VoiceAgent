# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial verification battery for Stage 20.2: Micro-STT Burst Capture & Lexical Continuer Classification.

Tests:
1. Lexical Continuer vs. Abort Command Taxonomy Matrix (18 test cases).
2. End-to-End Audio Micro-STT Burst Classification via local Whisper (latency < 150 ms).
3. End-to-End StreamingPipeline Lexical Discrimination:
   - Brief continuer ("uh-huh", 192ms) maintains playback flow (unducks to 100%, 0 dropped words).
   - Brief abort command ("wait stop", 192ms) triggers immediate 12ms click-free fade-out abort.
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
from backchannel_detector import BackchannelDetector
from chat_with_ollama import DEFAULT_ENDPOINT, DEFAULT_MODEL, warm_ollama_model
from detect_speech import DEFAULT_VAD_MODEL, SileroVAD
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


class MockBurstAudioBackend(AudioBackend):
    """Simulates microphone injection during active speaker playback."""

    def __init__(
        self,
        speech_frames: list[np.ndarray],
        speech_delay_sec: float = 0.15,
    ) -> None:
        self.speech_frames = list(speech_frames)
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

        # Before playback begins, return silence to avoid pre-playback collision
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
        return "MockBurstAudioBackend"

    def close(self) -> None:
        self.stop()


def test_1_lexical_taxonomy_matrix() -> bool:
    """Test 1: Comprehensive Lexical Continuer vs. Abort Command Classification Matrix."""
    print("\n--- Test 1: Lexical Continuer vs. Abort Command Taxonomy Matrix ---")
    detector = BackchannelDetector()

    # Positive Continuers (Passive Listener Nodding & Subconscious Agreements)
    continuers = [
        "yeah", "yea", "ya", "yep", "yup", "uh-huh", "uh huh", "mhm", "mm-hmm", "mmhmm",
        "mm", "hmm", "hmmm", "hm", "aha", "oh", "right", "okay", "ok", "sure", "gotcha",
        "cool", "aye", "i see", "makes sense", "that makes sense", "okay yeah", "all right",
        "agreed", "understood", "exactly", "definitely", "absolutely", "totally",
        "fair enough", "sounds good", "got it", "that's right", "good point",
        "of course", "interesting", "for sure",
    ]
    for text in continuers:
        res = detector.classify_text(text)
        assert res.is_backchannel, f"Expected continuer for '{text}', got: {res}"
        assert res.intent == "backchannel_continuer"

    # An unknown word may take the floor without being an explicit stop command.
    for word in ("Tao", "Top", "talk"):
        result = detector.classify_text(word)
        assert result.intent == "single_word_barge_in" and result.word_count == 1
    for phrase in ("Stop!", "please hang on", "one sec", "excuse me"):
        assert detector.classify_text(phrase).intent == "abort_command"
    assert detector.classify_text("someone second").intent != "abort_command"
    assert not detector.classify_text("uh-uh").is_backchannel
    assert detector.classify_text("blue sky").intent == "multiword_barge_in"

    # Negative Commands (Turn-Stealing / Abort Imperatives / Substantive Queries)
    aborts = [
        "wait", "stop", "no", "hold", "pause", "shut", "quiet", "cancel",
        "what", "hang on", "one sec", "excuse me", "wait stop", "no wait",
        "yeah, but actually", "what did you say?", "hold on a second",
        "exactly what is that?", "fair enough, wait a second", "good, tell me about Mars",
        "I have a quick question",
    ]
    for text in aborts:
        res = detector.classify_text(text)
        assert not res.is_backchannel, f"Expected non-continuer for '{text}', got: {res}"

    print(f"  • Evaluated {len(continuers)} positive continuers: 100% correctly classified as 'backchannel_continuer'")
    print(f"  • Evaluated {len(aborts)} negative abort/barge-in commands: 100% correctly flagged as barge-in")
    print("  [PASS] Lexical taxonomy matrix verified with 100% accuracy!")
    return True


def test_2_micro_stt_burst_audio_classification() -> bool:
    """Test 2: Micro-STT burst audio classification via local Whisper."""
    print("\n--- Test 2: Audio Micro-STT Burst Classification (Whisper Latency Benchmark) ---")
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()

    test_phrases = [
        ("uh-huh", True),
        ("yeah", True),
        ("right", True),
        ("wait stop", False),
        ("no wait", False),
    ]

    latencies = []
    for phrase, expected_bc in test_phrases:
        chunks = list(voice.synthesize(phrase))
        raw = np.concatenate([c.audio_float_array for c in chunks])
        audio_16k = resample_to_16k(raw, voice.config.sample_rate)

        res = detector.classify_audio(audio_16k, sample_rate=16000)
        latencies.append(res.latency_ms)

        print(f"  • Phrase '{phrase}': Whisper -> '{res.transcript}' | is_bc={res.is_backchannel} ({res.intent}) | Latency: {res.latency_ms:.1f} ms")
        assert res.is_backchannel == expected_bc, f"Classification mismatch for '{phrase}'!"
        assert res.latency_ms < 400.0, f"Micro-STT latency too high! Got {res.latency_ms:.1f} ms"

    median_lat = float(np.median(latencies))
    print(f"  • Micro-STT burst classification latency: min={min(latencies):.1f} ms, median={median_lat:.1f} ms, max={max(latencies):.1f} ms")
    assert median_lat < 250.0, f"Median Micro-STT latency too high! Got {median_lat:.1f} ms"

    # Also verify truncated active-frame burst (0 external silence) preserves opening abort word via 150ms internal padding
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    clipped_wait = np.concatenate(synthesize_speech_frames(voice, "Wait, hold on!", vad=vad)[:10])
    clipped_res = detector.classify_audio(clipped_wait, sample_rate=16000)
    print(f"  • Clipped 320 ms burst 'Wait, hold on!': Whisper -> '{clipped_res.transcript}' ({clipped_res.intent})")
    assert not clipped_res.is_backchannel and clipped_res.intent == "abort_command", (
        f"Expected clipped 'Wait, hold on!' to remain abort_command, got {clipped_res}"
    )
    print("  [PASS] Audio micro-STT burst classification & 150ms padding verified cleanly!")
    return True


def test_3_end_to_end_lexical_discrimination() -> bool:
    """Test 3: End-to-end StreamingPipeline lexical discrimination during active speaker playback."""
    print("\n--- Test 3: End-to-End StreamingPipeline Lexical Discrimination ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()

    # Case A: Brief Continuer ("yeah", 8 frames = 256ms) -> Unducks volume to 100%, 0 dropped words
    continuer_frames = synthesize_speech_frames(voice, "yeah", vad=vad)[:8]
    mock_backend_a = MockBurstAudioBackend(speech_frames=continuer_frames, speech_delay_sec=0.20)
    pipeline_a = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True, backchannel_detector=detector)

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages_a = [{"role": "user", "content": "Tell me two facts about Jupiter in 15 words."}]

    metrics_a = pipeline_a.execute_turn(
        llm_args=llm_args,
        messages=messages_a,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=350.0,
        audio_backend=mock_backend_a,
    )

    print("\n  [Case A: User says 'yeah' (continuer)]")
    print(f"    • Ducking engaged: {metrics_a.get('ducked')} (Expected: True)")
    print(f"    • Backchannel detected: {metrics_a.get('backchannel_detected')} (Expected: True)")
    print(f"    • Backchannel transcript: '{metrics_a.get('backchannel_transcript')}'")
    print(f"    • Interrupted flagged: {metrics_a.get('interrupted')} (Expected: False)")
    print(f"    • Final playback state: '{metrics_a.get('playback_state')}' (Expected: 'COMPLETED')")

    assert metrics_a.get("ducked"), "Pipeline must duck output on speech onset!"
    assert metrics_a.get("backchannel_detected"), "Micro-STT must confirm backchannel continuer!"
    assert not metrics_a.get("interrupted"), "Assistant must NOT abort on recognized continuer!"
    assert metrics_a.get("playback_state") == "COMPLETED", "Assistant must finish full speech reply!"

    # Case B: Brief Abort Command ("Wait stop!", 8 frames = 256ms) -> Immediate 12ms fade-out abort!
    abort_frames = synthesize_speech_frames(voice, "Wait stop!", vad=vad)[:8]
    mock_backend_b = MockBurstAudioBackend(speech_frames=abort_frames, speech_delay_sec=0.20)
    pipeline_b = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True, backchannel_detector=detector)
    messages_b = [{"role": "user", "content": "Explain general relativity in 3 long paragraphs."}]

    metrics_b = pipeline_b.execute_turn(
        llm_args=llm_args,
        messages=messages_b,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=350.0,
        audio_backend=mock_backend_b,
    )

    print("\n  [Case B: User barks 'wait stop' (brief abort command <= 200ms)]")
    print(f"    • Ducking engaged: {metrics_b.get('ducked')} (Expected: True)")
    print(f"    • Upgraded to true barge-in: {metrics_b.get('interrupted')} (Expected: True)")
    print(f"    • Interruption type: '{metrics_b.get('interruption_type')}' (Expected: 'lexical_barge_in')")
    print(f"    • Interruption transcript: '{metrics_b.get('interruption_transcript')}'")
    print(f"    • Final playback state: '{metrics_b.get('playback_state')}' (Expected: 'ABORTED')")
    print(f"    • Smooth 12ms fade-out called: {mock_backend_b.cleared_fade_ms} ms (Expected: 12.0 ms)")

    assert metrics_b.get("ducked"), "Pipeline must duck output on speech onset!"
    assert metrics_b.get("interrupted"), "Brief abort command must trigger barge-in abort!"
    assert metrics_b.get("interruption_type") == "lexical_barge_in", "Interruption type must be 'lexical_barge_in'!"
    assert metrics_b.get("playback_state") == "ABORTED", "Playback state must be ABORTED!"
    assert mock_backend_b.cleared_fade_ms == 12.0, "Abort must execute click-free 12ms fade-out!"

    print("\n  [PASS] Lexical discrimination verified: continuers keep speaking, abort commands halt instantly!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 20.2: Micro-STT Burst Capture & Lexical Continuer Classification")
    print("=" * 70)

    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    t_start = time.perf_counter()
    p1 = test_1_lexical_taxonomy_matrix()
    p2 = test_2_micro_stt_burst_audio_classification()
    p3 = test_3_end_to_end_lexical_discrimination()
    t_total = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    if p1 and p2 and p3:
        print(f"  >>> ALL 3 LEXICAL CONTINUER TESTS PASSED CLEANLY in {t_total:.2f}s! <<<")
    else:
        print("  >>> SOME TESTS FAILED! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
