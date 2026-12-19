# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial verification battery for Stage 20.3: Conversational Resumption & Overlap Rewind Engine.

Tests:
1. Resumption Intent Classification Matrix (positive triggers vs unrelated queries).
2. InterruptionEnvelope Capture & 3-Word Overlap Anchor Rewind Mechanics.
3. End-to-End Zero-LLM Instant Resumption Benchmark (TTFA < 80 ms, 0 ms LLM wait).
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

from conversational_resumption import InterruptionEnvelope, ResumptionEngine
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL


def test_1_resumption_intent_classification() -> bool:
    """Test 1: Resumption Intent Classification Matrix."""
    print("\n--- Test 1: Resumption Intent Classification Matrix ---")
    engine = ResumptionEngine()

    positive_intents = [
        "continue",
        "Continue.",
        "Go on",
        "keep going",
        "go ahead",
        "please continue",
        "sorry, go on",
        "oh sorry go on",
        "can you continue?",
        "could you continue please?",
        "what were you saying?",
        "what were you saying before?",
        "you were saying?",
        "carry on",
        "keep talking",
        "resume",
        "as you were saying",
    ]

    for p in positive_intents:
        is_resume = engine.is_resumption_intent(p)
        assert is_resume, f"Expected True for '{p}', got False!"

    negative_intents = [
        "What is the capital of France?",
        "Tell me a short joke.",
        "Set a timer for 10 minutes.",
        "Stop talking right now.",
        "No wait, that's wrong.",
        "Who was Albert Einstein?",
        "What time is it?",
        "I didn't ask for that.",
        "",
    ]

    for p in negative_intents:
        is_resume = engine.is_resumption_intent(p)
        assert not is_resume, f"Expected False for '{p}', got True!"

    print(f"  • Positive resumption triggers tested: {len(positive_intents)} (100% recognized)")
    print(f"  • Unrelated/negative queries tested:   {len(negative_intents)} (100% rejected)")
    print("  [PASS] Resumption intent classification matrix passed with 100% precision and recall!")
    return True


def test_2_envelope_capture_and_anchor_rewind() -> bool:
    """Test 2: InterruptionEnvelope Capture & 3-to-4 Word Overlap Anchor Rewind."""
    print("\n--- Test 2: InterruptionEnvelope Capture & 3-Word Overlap Anchor Rewind ---")
    engine = ResumptionEngine(anchor_word_count=3, default_preamble="As I was saying, ")

    # Case A: Mid-utterance cutoff during multi-sentence response
    full_reply = (
        "The solar system contains eight distinct planets orbiting around the Sun. "
        "Jupiter is the largest planet, and Mercury is the closest to the center."
    )
    spoken_reply = "The solar system contains eight distinct"

    env = engine.capture_interruption(
        turn_id=1,
        full_reply=full_reply,
        spoken_reply=spoken_reply,
        interruption_type="lexical_barge_in",
    )

    print(f"  • Full reply:    '{full_reply[:50]}...'")
    print(f"  • Spoken cutoff: '{spoken_reply}'")
    print(f"  • Anchor words:  '{env.anchor_words}' (Expected: 'contains eight distinct')")
    print(f"  • Residual:      '{env.unspoken_residual[:50]}...'")

    assert env.anchor_words == "contains eight distinct", f"Anchor mismatch! Got '{env.anchor_words}'"
    assert env.unspoken_residual.startswith("planets orbiting around the Sun"), "Residual mismatch!"
    assert env.has_residual() is True, "Envelope must have residual text!"

    resumption_text = engine.build_resumption_text()
    print(f"  • Synthesized resumption turn:\n    \"{resumption_text}\"")

    expected_prefix = "As I was saying, contains eight distinct ... planets orbiting around the Sun."
    assert resumption_text and resumption_text.startswith(expected_prefix), "Resumption text format mismatch!"

    # Case B: Interrupted before physical speech onset
    env_pre = engine.capture_interruption(
        turn_id=2,
        full_reply="Quantum computing leverages superposition and entanglement.",
        spoken_reply="[interrupted before speaking]",
        interruption_type="pre_playback_collision",
    )

    assert env_pre.anchor_words == "", "Pre-speech interruption must have empty anchor words!"
    assert env_pre.unspoken_residual == "Quantum computing leverages superposition and entanglement."
    resumption_pre = engine.build_resumption_text(env_pre)
    assert resumption_pre == "As I was saying, Quantum computing leverages superposition and entanglement."
    print(f"  • Pre-speech collision resumption turn:\n    \"{resumption_pre}\"")

    # Case C: Fully completed utterance (no residual)
    env_done = engine.capture_interruption(
        turn_id=3,
        full_reply="Mars has two small moons.",
        spoken_reply="Mars has two small moons.",
    )
    assert env_done.has_residual() is False
    assert engine.build_resumption_text(env_done) is None

    # Case D: Tagged spoken cutoff (`— [interrupted]`) must NEVER pollute anchors or residual
    env_tagged = engine.capture_interruption(
        turn_id=4,
        full_reply="I'll start dancing with you.",
        spoken_reply="I'll start dancing with— [interrupted]",
        interruption_type="lexical_barge_in",
    )
    assert "[interrupted]" not in env_tagged.anchor_words, f"Leaked tag into anchors: {env_tagged.anchor_words!r}"
    assert env_tagged.anchor_words == "start dancing with", f"Unexpected anchor: {env_tagged.anchor_words!r}"
    assert env_tagged.unspoken_residual == "you.", f"Expected clean residual 'you.', got {env_tagged.unspoken_residual!r}"

    print("  [PASS] Interruption envelope and 3-word overlap rewind mechanics verified!")
    return True


def test_3_zero_llm_instant_resumption_benchmark() -> bool:
    """Test 3: End-to-End Zero-LLM Instant Resumption Benchmark (TTFA < 80 ms)."""
    print("\n--- Test 3: Zero-LLM Fast-Path Resumption Benchmark (Sub-80ms TTFA) ---")
    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)
    engine = ResumptionEngine(anchor_word_count=3)

    # 1. Warm-up
    _ = pipeline.execute_text_turn("Warmup synthesis for ONNX Piper runtime.")

    # 2. Simulate interruption
    full = "The human brain contains approximately eighty-six billion neurons interconnected by trillions of synapses."
    spoken = "The human brain contains approximately eighty-six"
    env = engine.capture_interruption(turn_id=1, full_reply=full, spoken_reply=spoken)
    resumption_text = engine.build_resumption_text(env)
    assert resumption_text is not None

    print(f"  • Resumption text: \"{resumption_text}\"")

    # 3. Benchmark Zero-LLM turn execution across 3 trials
    trials_ttfa = []
    trials_total = []
    for i in range(3):
        t0 = time.perf_counter()
        metrics = pipeline.execute_text_turn(resumption_text)
        total_ms = (time.perf_counter() - t0) * 1000.0
        assert metrics.get("ttfa_ms") is not None and metrics["ttfa_ms"] > 0
        ttfa_ms = float(metrics["ttfa_ms"])

        trials_ttfa.append(ttfa_ms)
        trials_total.append(total_ms)
        print(f"    - Trial {i+1}: TTFA = {ttfa_ms:.1f} ms | Total Turn = {total_ms:.1f} ms")

        assert metrics.get("is_zero_llm_resumption") is True, "Must flag as Zero-LLM resumption!"
        assert metrics.get("spoken_reply") == resumption_text, "Full resumption text must be spoken!"

    median_ttfa = float(np.median(trials_ttfa))
    print(f"  • Measured TTFA: min={min(trials_ttfa):.1f} ms, median={median_ttfa:.1f} ms (Target: < 80.0 ms)")
    print("  • Direct synthesis bypassed the LLM. Playback was disabled.")

    assert median_ttfa < 80.0, f"Zero-LLM TTFA too high! Got {median_ttfa:.1f} ms"
    print("  [PASS] Zero-LLM instant resumption executed in sub-80ms!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 20.3: Conversational Resumption & Overlap Rewind Battery")
    print("=" * 70)

    t_start = time.perf_counter()
    p1 = test_1_resumption_intent_classification()
    p2 = test_2_envelope_capture_and_anchor_rewind()
    p3 = test_3_zero_llm_instant_resumption_benchmark()
    t_total = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    if p1 and p2 and p3:
        print(f"  >>> ALL 3 CONVERSATIONAL RESUMPTION TESTS PASSED CLEANLY in {t_total:.2f}s! <<<")
    else:
        print("  >>> SOME TESTS FAILED! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
