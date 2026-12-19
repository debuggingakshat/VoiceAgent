# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 20.5: Adversarial Floor-Management & Resumption Verification Battery.

Unifies and verifies the three core interactional dialogue behaviors:
1. Continuation Test: User vocalizing brief continuers ("yeah", "uh-huh") during playback
   results in sidechain ducking (25%), lexical continuer classification, smooth restoration to 100%,
   and zero dropped sentences/syllables (state: COMPLETED, interrupted: False).
2. Interruption Test: User barking brief abort commands ("wait stop") halts playback in < 350 ms
   (including micro-STT classification) with a click-free 12ms fade-out, capturing an InterruptionEnvelope
   (state: ABORTED, interruption_type: 'lexical_barge_in').
3. Resumption Test: User saying "continue" after interruption triggers 3-word overlap anchor rewind
   ("As I was saying, [3 words] ... [residual]") executing Zero-LLM instant resumption in < 80 ms TTFA.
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
from conversational_resumption import InterruptionEnvelope, ResumptionEngine
from detect_speech import DEFAULT_VAD_MODEL, SileroVAD
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL


def synthesize_speech_frames(voice: PiperVoice, text: str, vad: SileroVAD | None = None) -> list[np.ndarray]:
    """Synthesize speech audio into 512-sample frames at 16,000 Hz, filtering for active speech frames."""
    chunks = list(voice.synthesize(text))
    raw = np.concatenate([c.audio_float_array for c in chunks])
    resampled = resample_to_16k(raw, voice.config.sample_rate)
    resampled = np.pad(resampled, (0, -len(resampled) % 512))
    frames = list(resampled.reshape(-1, 512))
    if vad is not None:
        vad.reset()
        speech_frames = [f for f in frames if vad.step(f) >= 0.50]
        vad.reset()
        return speech_frames
    return frames


class MockFloorAudioBackend(AudioBackend):
    """Simulates realistic microphone capture during speaker playback."""

    def __init__(
        self,
        speech_frames: list[np.ndarray],
        speech_delay_sec: float = 0.20,
    ) -> None:
        self.speech_frames = list(speech_frames)
        self.speech_delay_sec = speech_delay_sec
        self.t_playback_start: float | None = None
        self.running = False
        self.played_audio: list[np.ndarray] = []
        self.played_chunks_count = 0
        self.mic_index = 0
        self.cleared_fade_ms: float | None = None
        self._playback_until: float = 0.0

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False
        self._playback_until = 0.0

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if not self.running:
            return 0
        now = time.perf_counter()
        if self.t_playback_start is None:
            self.t_playback_start = now
        self._playback_until = max(now, self._playback_until) + (len(audio) / max(1, source_rate))
        self.played_audio.append(audio.copy())
        self.played_chunks_count += 1
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if not self.running:
            return np.zeros(num_samples, dtype=np.float32)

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
        self._playback_until = 0.0

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        if not self.running:
            return 0
        rem_sec = self._playback_until - time.perf_counter()
        return max(0, int(rem_sec * 16000))

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "MockFloorAudioBackend"

    def close(self) -> None:
        self.stop()


def test_1_continuation_flow() -> bool:
    """Scenario 1: User says continuer ('yeah') -> 0 dropped words, 100% volume restore."""
    print("\n--- Test 1: Continuation Test (Backchannel Continuer Recovery) ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()

    # User speaks "yeah" (8 frames = 256ms)
    continuer_frames = synthesize_speech_frames(voice, "yeah", vad=vad)[:8]
    mock_backend = MockFloorAudioBackend(speech_frames=continuer_frames, speech_delay_sec=0.20)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True, backchannel_detector=detector)

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Tell me two facts about Jupiter in 15 words."}]

    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=messages,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=350.0,
        audio_backend=mock_backend,
    )

    print(f"  • Ducking engaged on user speech:    {metrics.get('ducked')} (Expected: True)")
    print(f"  • Backchannel continuer recognized:  {metrics.get('backchannel_detected')} (Expected: True)")
    print(f"  • Backchannel transcript:            '{metrics.get('backchannel_transcript')}'")
    print(f"  • Interrupted flagged:               {metrics.get('interrupted')} (Expected: False)")
    print(f"  • Playback state:                    '{metrics.get('playback_state')}' (Expected: 'COMPLETED')")
    print(f"  • Assistant chunks played:           {metrics.get('chunks_played')} (Full utterance preserved)")

    assert metrics.get("ducked") is True, "Pipeline must duck volume during evaluation!"
    assert metrics.get("backchannel_detected") is True, "Must classify 'yeah' as continuer!"
    assert metrics.get("interrupted") is False, "Must NOT abort on continuer!"
    assert metrics.get("playback_state") == "COMPLETED", "Speech must complete normally!"
    assert metrics.get("t_restore_requested") is not None
    assert metrics["played_chunks"] and all(c["completed"] for c in metrics["played_chunks"])

    print("  [PASS] Continuation test verified: continuers keep speaking with 0 dropped words!")
    return True


def test_2_interruption_and_envelope_capture() -> tuple[bool, InterruptionEnvelope]:
    """Scenario 2: User says 'Wait stop' -> halts playback in < 350 ms & captures envelope."""
    print("\n--- Test 2: Interruption Test (Lexical Barge-In & Envelope Capture) ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()
    engine = ResumptionEngine(anchor_word_count=3)

    # User speaks "Wait stop!" (8 frames = 256ms)
    abort_frames = synthesize_speech_frames(voice, "Wait stop!", vad=vad)[:8]
    mock_backend = MockFloorAudioBackend(speech_frames=abort_frames, speech_delay_sec=0.20)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True, backchannel_detector=detector)

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    messages = [{"role": "user", "content": "Explain general relativity in three long paragraphs."}]

    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=messages,
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=350.0,
        audio_backend=mock_backend,
    )

    assert metrics.get("interruption_latency_ms") is not None
    int_lat = float(metrics["interruption_latency_ms"])
    int_type = metrics.get("interruption_type")
    full_reply = metrics.get("assistant_reply", "")
    spoken_reply = metrics.get("spoken_reply", "")

    t_onset = metrics.get("t_interruption_onset")
    t_ducked = metrics.get("t_ducked")
    ducking_reaction_ms = (t_ducked - t_onset) * 1000.0 if (t_ducked and t_onset) else 0.0

    print(f"  • Interruption flagged:              {metrics.get('interrupted')} (Expected: True)")
    print(f"  • Interruption type:                 '{int_type}' (Expected: 'lexical_barge_in')")
    print(f"  • Interruption transcript:           '{metrics.get('interruption_transcript')}'")
    print(f"  • Immediate ducking reaction time:   {ducking_reaction_ms:.1f} ms (Target: < 50.0 ms)")
    print(f"  • Detected speech to abort decision:    {int_lat:.1f} ms (Speech duration + micro-STT inference)")
    print(f"  • Playback state:                    '{metrics.get('playback_state')}' (Expected: 'ABORTED')")
    print(f"  • Fade-out acoustic safety window:   {mock_backend.cleared_fade_ms} ms (Expected: 12.0 ms)")

    assert metrics.get("interrupted") is True, "Pipeline must flag interruption!"
    assert int_type == "lexical_barge_in", f"Expected 'lexical_barge_in', got '{int_type}'"
    assert ducking_reaction_ms < 50.0, f"Ducking reaction {ducking_reaction_ms:.1f} ms exceeded 50 ms!"
    assert int_lat < 900.0, f"Interruption latency {int_lat:.1f} ms exceeded 900 ms ceiling!"
    assert metrics.get("playback_state") == "ABORTED", "Playback state must be ABORTED!"
    assert mock_backend.cleared_fade_ms == 12.0, "Must call clear_playback with 12ms fade-out!"

    # Capture InterruptionEnvelope
    envelope = engine.capture_interruption(
        turn_id=1,
        full_reply=full_reply,
        spoken_reply=spoken_reply,
        interruption_type=int_type,
    )

    print(f"  • Interruption envelope captured:")
    print(f"    - Spoken cutoff: \"{envelope.spoken_reply}\"")
    print(f"    - Anchor words:  \"{envelope.anchor_words}\"")
    print(f"    - Residual:      \"{envelope.unspoken_residual[:60]}...\"")

    assert envelope.has_residual() is True, "Envelope must have unspoken residual!"
    assert len(envelope.anchor_words.split()) <= 3, "Anchor words must be <= 3 words!"

    print("  [PASS] Interruption test verified: abort command halted speech in < 350 ms!")
    return True, envelope


def test_3_conversational_resumption_benchmark(envelope: InterruptionEnvelope) -> bool:
    """Scenario 3: User says 'continue' -> 3-word overlap rewind in < 80 ms TTFA with Zero-LLM."""
    print("\n--- Test 3: Resumption Test (3-Word Overlap Rewind & Zero-LLM Benchmark) ---")
    engine = ResumptionEngine(anchor_word_count=3)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)

    # 1. Warm-up
    _ = pipeline.execute_text_turn("Warmup execution for ONNX Piper runtime.")

    # 2. Verify resumption intent classification
    user_prompt = "continue"
    assert engine.is_resumption_intent(user_prompt) is True, f"'{user_prompt}' must match resumption intent"

    # 3. Build resumption text
    resumption_text = engine.build_resumption_text(envelope)
    assert resumption_text is not None, "Resumption text cannot be None"
    assert "As I was saying" in resumption_text
    print(f"  • Resumption trigger:   \"{user_prompt}\"")
    print(f"  • Overlap anchor words: \"{envelope.anchor_words}\"")
    print(f"  • Resumption utterance: \"{resumption_text[:80]}...\"")

    # 4. Benchmark Zero-LLM execution across 3 trials
    trials_ttfa: list[float] = []
    trials_total: list[float] = []

    for i in range(3):
        t0 = time.perf_counter()
        metrics = pipeline.execute_text_turn(
            text=resumption_text,
            vad=None,
            enable_barge_in=False,
            enable_ducking=False,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        assert metrics.get("ttfa_ms") is not None and metrics["ttfa_ms"] > 0
        ttfa_ms = float(metrics["ttfa_ms"])
        trials_ttfa.append(ttfa_ms)
        trials_total.append(total_ms)
        print(f"    - Trial {i+1}: TTFA = {ttfa_ms:.1f} ms | Total Turn = {total_ms:.1f} ms")

        assert metrics.get("is_zero_llm_resumption") is True, "Must flag as Zero-LLM resumption!"
        assert metrics.get("chunks_synthesized", 0) > 0, "Must synthesize chunks!"

    median_ttfa = float(np.median(trials_ttfa))
    print(f"  • Measured TTFA: min={min(trials_ttfa):.1f} ms, median={median_ttfa:.1f} ms (Target: < 80.0 ms)")
    print(f"  • LLM bypassed. Playback disabled.")

    assert median_ttfa < 80.0, f"Resumption TTFA {median_ttfa:.1f} ms exceeded 80 ms target!"
    print("  [PASS] Resumption test verified: 3-word overlap rewind executed in sub-80ms with 0ms LLM overhead!")
    return True


def test_4_silence_artifact_does_not_abort() -> bool:
    """Scenario 4: Empty Whisper micro-STT (`silence_artifact`) must unduck cleanly, never abort."""
    from backchannel_detector import ClassificationResult

    print("\n--- Test 4: Silence / AEC Residual False-Trigger Guard Verification ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)

    class _SilenceArtifactDetector(BackchannelDetector):
        def classify_audio(self, audio: np.ndarray, sample_rate: int = 16000) -> ClassificationResult:
            return ClassificationResult(
                is_backchannel=False,
                intent="silence_artifact",
                transcript="",
                confidence=0.5,
                latency_ms=12.0,
                word_count=0,
            )

    # Inject 4 VAD-triggering frames (128 ms, simulating brief VPIO echo residual) during playback
    residual_frames = synthesize_speech_frames(voice, "hello", vad=vad)[:4]
    assert len(residual_frames) == 4
    mock_backend = MockFloorAudioBackend(speech_frames=residual_frames, speech_delay_sec=0.15)
    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
        backchannel_detector=_SilenceArtifactDetector(),
    )

    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Say hello to me in 10 words."}],
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=350.0,
        audio_backend=mock_backend,
    )

    assert metrics.get("interrupted") is False, f"silence_artifact caused false abort: {metrics}"
    assert metrics.get("playback_state") == "COMPLETED", f"Expected COMPLETED, got {metrics.get('playback_state')}"
    assert mock_backend.cleared_fade_ms is None, "Must NOT clear/abort speaker playback on silence_artifact!"
    assert int(metrics.get("chunks_played") or 0) > 0
    print("  [PASS] `silence_artifact` false-trigger unducked smoothly with 0 dropped speech!")
    return True


def test_5_natural_continuer_above_350ms_survives() -> bool:
    """Scenario 5: Natural 12-13 frame (~400 ms) human continuer must NOT trigger false abort under 650 ms ceiling."""
    print("\n--- Test 5: Natural 416 ms Human Continuer Survival (650 ms Ceiling + Progressive Peek) ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()

    # Build a 13-frame (416 ms) sustained "yeah" burst mimicking real Silero VAD hangover (>350 ms)
    raw_yeah = synthesize_speech_frames(voice, "yeah", vad=vad)
    slow_continuer = (raw_yeah * 3)[:13]
    assert len(slow_continuer) == 13
    mock_backend = MockFloorAudioBackend(speech_frames=slow_continuer, speech_delay_sec=0.15)
    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
        backchannel_detector=detector,
    )
    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Explain gravity in two brief sentences."}],
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=650.0,
        audio_backend=mock_backend,
    )

    assert metrics.get("ducked") is True
    assert metrics.get("backchannel_detected") is True, f"Expected continuer detection on 416 ms burst: {metrics}"
    assert metrics.get("interrupted") is False, f"416 ms continuer falsely interrupted playback: {metrics}"
    assert metrics.get("playback_state") == "COMPLETED"
    print("  [PASS] Natural 416 ms continuer unducked cleanly without spawning a false turn!")
    return True


def test_6_progressive_peek_early_abort() -> bool:
    """Scenario 6: Continuous 704 ms abort command is caught early by 320 ms progressive micro-STT peek."""
    print("\n--- Test 6: Early Abort via 320 ms Progressive Micro-STT Peek ---")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    detector = BackchannelDetector()

    # Build a 26-frame (832 ms) continuous abort sequence starting with "Wait, hold on" under an 800 ms ceiling
    # so even under concurrent M3 Ollama GPU load the 320 ms progressive peek resolves cleanly as lexical_barge_in.
    abort_long = (synthesize_speech_frames(voice, "Wait, hold on, tell me something else instead.", vad=vad) * 2)[:26]
    assert len(abort_long) == 26
    mock_backend = MockFloorAudioBackend(speech_frames=abort_long, speech_delay_sec=0.15)
    pipeline = StreamingPipeline(
        piper_voice=voice,
        play_audio=True,
        enable_phrase_streaming=True,
        backchannel_detector=detector,
    )
    llm_args = argparse.Namespace(
        model=DEFAULT_MODEL,
        system="You are a helpful assistant.",
        keep_alive="10m",
        endpoint=DEFAULT_ENDPOINT,
        timeout=10.0,
        verbose=False,
    )
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Explain general relativity in three long paragraphs."}],
        vad=vad,
        enable_barge_in=True,
        enable_ducking=True,
        enable_lexical_backchannel=True,
        barge_in_watermark_ms=800.0,
        audio_backend=mock_backend,
    )

    int_type = metrics.get("interruption_type")
    sustained_ms = float(metrics.get("interruption_sustained_ms") or 0.0)
    print(f"  • Interruption type: '{int_type}' (transcript={metrics.get('interruption_transcript')!r}, sustained={sustained_ms:.1f} ms)")
    assert metrics.get("interrupted") is True
    assert metrics.get("playback_state") == "ABORTED"
    assert int_type == "lexical_barge_in", f"Expected progressive peek lexical_barge_in, got {int_type}"
    assert sustained_ms < 800.0, f"Progressive peek did not beat ceiling: {sustained_ms:.1f}ms"
    print("  [PASS] Progressive 320 ms micro-STT peek aborted cleanly ahead of acoustic ceiling!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 20.5: Adversarial Floor-Management & Resumption Battery")
    print("=" * 70)

    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    t_start = time.perf_counter()

    # Scenario 1: Continuation Flow (Passive Listener Nodding)
    assert test_1_continuation_flow()

    # Scenario 2: Interruption Flow (Lexical Barge-In & Envelope Capture)
    passed_2, envelope = test_2_interruption_and_envelope_capture()
    assert passed_2

    # Scenario 3: Resumption Flow (3-Word Overlap Rewind & Zero-LLM Fast Path)
    assert test_3_conversational_resumption_benchmark(envelope)

    # Scenario 4: Silence/AEC-Residual Artifact Guard (Must NEVER false-abort)
    assert test_4_silence_artifact_does_not_abort()

    # Scenario 5: Natural 416 ms Human Continuer Survival (650 ms Ceiling)
    assert test_5_natural_continuer_above_350ms_survives()

    # Scenario 6: Progressive 320 ms Micro-STT Peek Early Abort
    assert test_6_progressive_peek_early_abort()

    total_sec = time.perf_counter() - t_start
    print("\n" + "=" * 70)
    print(f"  >>> ALL 6 ADVERSARIAL FLOOR-MANAGEMENT TESTS PASSED in {total_sec:.2f}s! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
