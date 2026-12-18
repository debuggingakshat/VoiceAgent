# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dynamic prosodic and syntactic turn prediction for low-latency conversational endpointing.

Optimization 4 of Stage 17:
- Syntactically classifies real-time partial transcripts to distinguish complete user queries from mid-sentence pauses.
- Analyzes acoustic energy decay / prosodic boundary cues on trailing speech frames.
- Dynamically reduces VAD silence cutoff from 800 ms down to 280 ms on verified complete turns, saving ~520 ms on the critical path.
- Retains full 800 ms safety buffer on incomplete thoughts (e.g. pause stress tests) to prevent premature cutoffs during human breathing and thinking pauses.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

# Incomplete trailing conjunctions, prepositions, and relative markers
INCOMPLETE_TRAILING_WORDS = {
    "and", "or", "but", "so", "because", "if", "though", "although", "since", "while",
    "with", "to", "in", "at", "of", "for", "from", "on", "about", "by", "into", "onto",
    "that", "which", "who", "whom", "where", "whose", "like", "then", "than",
    "gonna", "wanna",
}

# Known incomplete sentence prefixes that indicate mid-thought pauses
INCOMPLETE_PREFIXES = (
    "i want to know",
    "could you tell me",
    "can you explain",
    "i was wondering",
    "tell me",
    "can you tell me",
    "i think that",
    "i mean",
    "so basically",
)

# Known complete conversational courtesies and commands
COMPLETE_PHRASES = {
    "hello", "hi", "hey", "thank you", "thanks", "goodbye", "bye", "bye bye",
    "yes", "no", "yeah", "nope", "sure", "definitely", "absolutely",
    "exit", "quit", "stop", "wait", "hold on", "clear", "reset",
    "what time is it", "how are you",
}

# Interrogative words that typically start complete questions
INTERROGATIVE_STARTERS = {
    "what", "who", "whom", "where", "when", "why", "how", "which",
    "can", "could", "would", "will", "should", "is", "are", "was", "were",
    "do", "does", "did", "have", "has", "may",
}


def compute_acoustic_energy_decay(speech_frames: list[np.ndarray], trailing_frames_count: int = 5) -> float:
    """Compute the ratio of trailing speech energy to peak turn energy.
    
    A low ratio (< 0.25) indicates acoustic release / trailing decay into silence,
    characteristic of a completed phrase or turn.
    """
    if not speech_frames or len(speech_frames) < trailing_frames_count:
        return 1.0

    # Calculate overall RMS peak
    all_samples = np.concatenate(speech_frames)
    peak_rms = float(np.sqrt(np.mean(all_samples**2))) if len(all_samples) > 0 else 1e-5
    if peak_rms < 1e-4:
        return 1.0

    # Calculate trailing frames RMS
    trailing_samples = np.concatenate(speech_frames[-trailing_frames_count:])
    trailing_rms = float(np.sqrt(np.mean(trailing_samples**2))) if len(trailing_samples) > 0 else 0.0

    return trailing_rms / peak_rms


class TurnPredictor:
    """Classifies user speech completeness to dynamically adjust VAD silence threshold."""

    def __init__(
        self,
        base_silence_ms: float = 800.0,
        fast_silence_ms: float = 288.0,
        energy_decay_threshold: float = 0.35,
    ) -> None:
        self.base_silence_ms = base_silence_ms
        self.fast_silence_ms = fast_silence_ms
        self.energy_decay_threshold = energy_decay_threshold

        self.base_frames_needed = max(1, round(base_silence_ms / 32.0))
        self.fast_frames_needed = max(1, round(fast_silence_ms / 32.0))

    def is_syntactically_complete(self, text: str) -> tuple[bool, str]:
        """Classify syntactic completeness of user transcript."""
        cleaned = text.strip()
        if not cleaned:
            return False, "empty_transcript"

        norm = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()
        words = norm.split()
        if not words:
            return False, "no_words"

        last_word = words[-1]

        # 1. Trailing conjunctions, prepositions, or relative markers always indicate incomplete speech
        if last_word in INCOMPLETE_TRAILING_WORDS:
            return False, f"trailing_continuation: '{last_word}'"

        # 2. Known incomplete prompt prefixes without sufficient follow-up
        for pfx in INCOMPLETE_PREFIXES:
            pfx_words = pfx.split()
            if norm == pfx or (norm.startswith(pfx) and len(words) <= len(pfx_words) + 1):
                return False, f"incomplete_prefix: '{pfx}'"

        # 3. Explicit terminal question mark emitted by Whisper
        if cleaned.endswith("?"):
            return True, "terminal_question_mark"

        # 4. Known complete conversational courtesies or commands
        if norm in COMPLETE_PHRASES:
            return True, f"complete_phrase: '{norm}'"

        # 5. Grammatical complete questions (starts with interrogative, >= 4 words, no trailing conjunctions)
        if words[0] in INTERROGATIVE_STARTERS and len(words) >= 4:
            return True, f"interrogative_question: '{words[0]}'"

        # 6. Imperative commands with substantive object (>= 5 words)
        if words[0] in ("tell", "explain", "describe", "give") and len(words) >= 5:
            return True, f"imperative_sentence: '{words[0]}'"

        # 7. Substantive declarative statements (>= 6 words, clean ending)
        if len(words) >= 6 and last_word not in INCOMPLETE_TRAILING_WORDS:
            return True, "substantive_declarative"

        return False, "ambiguous_short_fragment"

    def evaluate_turn(
        self,
        transcript: str,
        speech_frames: list[np.ndarray] | None = None,
    ) -> tuple[bool, float, str]:
        """Evaluate completion and return (is_complete, dynamic_silence_ms, reason)."""
        is_complete, reason = self.is_syntactically_complete(transcript)

        # Check acoustic energy decay if frames provided
        if is_complete and speech_frames and len(speech_frames) >= 5:
            decay_ratio = compute_acoustic_energy_decay(speech_frames)
            if decay_ratio > self.energy_decay_threshold:
                # Energy held high at end of speech; might be an abrupt mid-syllable cutoff
                is_complete = False
                reason = f"acoustic_energy_held_high (ratio={decay_ratio:.2f})"

        silence_ms = self.fast_silence_ms if is_complete else self.base_silence_ms
        return is_complete, silence_ms, reason

    def get_frames_needed(self, is_complete: bool) -> int:
        """Return required contiguous silence frames for VAD decision."""
        return self.fast_frames_needed if is_complete else self.base_frames_needed


def run_self_tests() -> bool:
    """Run verification unit tests for TurnPredictor."""
    print("--- Running TurnPredictor Unit Tests ---")
    predictor = TurnPredictor(base_silence_ms=800.0, fast_silence_ms=288.0)

    # Test 1: Complete questions
    assert predictor.is_syntactically_complete("What causes ocean tides?")[0] is True
    assert predictor.is_syntactically_complete("How far is the Moon from Earth?")[0] is True
    print("  [Pass 1/6] Complete questions detected with fast silence")

    # Test 2: Incomplete mid-sentence pause phrases
    assert predictor.is_syntactically_complete("I want to know")[0] is False
    assert predictor.is_syntactically_complete("Could you tell me")[0] is False
    assert predictor.is_syntactically_complete("If a train leaves Chicago at sixty miles per hour and")[0] is False
    print("  [Pass 2/6] Incomplete mid-sentence pause phrases preserved with safety buffer")

    # Test 3: Conversational greetings and commands
    assert predictor.is_syntactically_complete("Hello.")[0] is True
    assert predictor.is_syntactically_complete("Thank you.")[0] is True
    assert predictor.is_syntactically_complete("Goodbye")[0] is True
    print("  [Pass 3/6] Conversational courtesies and single-turn commands verified")

    # Test 4: Imperative requests
    assert predictor.is_syntactically_complete("Tell me about the planet Jupiter.")[0] is True
    assert predictor.is_syntactically_complete("Can you explain how airplanes stay in the air?")[0] is True
    print("  [Pass 4/6] Imperative requests classified correctly")

    # Test 5: Trailing prepositions and conjunctions
    assert predictor.is_syntactically_complete("Because the moon is")[0] is False
    assert predictor.is_syntactically_complete("We were looking for")[0] is False
    print("  [Pass 5/6] Open prepositions and conjunctions rejected from fast cutoff")

    # Test 6: Acoustic energy decay calculation
    silent_frames = [np.zeros(512, dtype=np.float32) for _ in range(5)]
    loud_frames = [np.ones(512, dtype=np.float32) * 0.5 for _ in range(5)]
    decay_ratio = compute_acoustic_energy_decay(loud_frames + silent_frames)
    assert decay_ratio < 0.1, f"Expected low decay ratio for trailing silence, got {decay_ratio}"
    print(f"  [Pass 6/6] Acoustic energy roll-off calculation verified (ratio: {decay_ratio:.3f})")

    print("\n--- All 6 TurnPredictor Unit Tests Passed Successfully! ---")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn Predictor for dynamic endpointing.")
    parser.add_argument("--test", action="store_true", help="Run self-tests.")
    args = parser.parse_args()

    if args.test:
        success = run_self_tests()
        sys.exit(0 if success else 1)
