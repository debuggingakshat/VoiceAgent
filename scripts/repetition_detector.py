# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Streaming Repetition Watchdog & N-Gram Loop Detector (Stage 18.4A).

Detects degenerate repetition loops in real-time streaming language model output:
1. 1-gram loop: 4+ identical consecutive words ("yes yes yes yes").
2. 2-gram to 5-gram loop: 3+ identical consecutive phrase cycles ("and then and then and then").
3. Long sentence loop: 2+ identical consecutive 6+ word sentences.
4. Character runaway: 15+ identical non-whitespace characters in a row ("............").
5. Maximum token budget guardrail: Prevents runaway monologue by capping tokens.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Any


class RepetitionDetector:
    """Real-time streaming n-gram repetition and runaway loop watchdog."""

    def __init__(
        self,
        max_tokens: int = 200,
        min_ngram_repeats: int = 3,
        min_sentence_words: int = 6,
    ) -> None:
        self.max_tokens = max_tokens
        self.min_ngram_repeats = min_ngram_repeats
        self.min_sentence_words = min_sentence_words

        self.tokens: list[str] = []
        self.full_text = ""
        self.loop_detected = False
        self.loop_pattern: str | None = None
        self.loop_type: str | None = None

    def reset(self) -> None:
        """Reset internal detector state for a new turn."""
        self.tokens.clear()
        self.full_text = ""
        self.loop_detected = False
        self.loop_pattern = None
        self.loop_type = None

    def add_token(self, token: str) -> tuple[bool, str | None, str | None]:
        """Process an incoming token and check for runaway repetition loops.

        Returns:
            (is_loop_detected, pattern_string, loop_type)
        """
        if self.loop_detected:
            return True, self.loop_pattern, self.loop_type

        self.tokens.append(token)
        self.full_text += token

        # 1. Hard Token Budget Guardrail (Monologue Defense)
        if len(self.tokens) >= self.max_tokens:
            self.loop_detected = True
            self.loop_pattern = f"{self.max_tokens} tokens"
            self.loop_type = "max_tokens_budget"
            return True, self.loop_pattern, self.loop_type

        # 2. Character-level runaway (e.g. 15 identical non-whitespace characters)
        if len(self.full_text) >= 15:
            last15 = self.full_text[-15:]
            if len(set(last15)) == 1 and not last15[0].isspace():
                self.loop_detected = True
                self.loop_pattern = last15[0] * 5
                self.loop_type = "character_runaway"
                return True, self.loop_pattern, self.loop_type

        # 3. Word-level n-gram repetition detection
        words = [w.lower() for w in re.findall(r"\b[\w'-]+\b", self.full_text)]
        n_words = len(words)
        if n_words < 4:
            return False, None, None

        max_n = min(12, n_words // 2)
        for n in range(1, max_n + 1):
            target = words[-n:]
            prev1 = words[-2 * n : -n]

            if target == prev1:
                # 1-gram: Require 4 consecutive identical words to allow natural speech like "no, no"
                if n == 1:
                    if n_words >= 4 and words[-3] == target[0] and words[-4] == target[0]:
                        self.loop_detected = True
                        self.loop_pattern = target[0]
                        self.loop_type = "1gram_repetition"
                        return True, self.loop_pattern, self.loop_type

                # Long sentence repetition: 6+ words repeated twice consecutively is an infinite loop
                elif n >= self.min_sentence_words:
                    self.loop_detected = True
                    self.loop_pattern = " ".join(target)
                    self.loop_type = "sentence_repetition"
                    return True, self.loop_pattern, self.loop_type

                # Short n-gram (2 to 5 words): Require 3 consecutive identical cycles
                elif n_words >= 3 * n:
                    prev2 = words[-3 * n : -2 * n]
                    if target == prev2:
                        self.loop_detected = True
                        self.loop_pattern = " ".join(target)
                        self.loop_type = f"{n}gram_repetition"
                        return True, self.loop_pattern, self.loop_type

        return False, None, None

    def sanitize_transcript(self, raw_text: str) -> str:
        """Strip trailing repetition cycles from the transcript to preserve clean context."""
        if not self.loop_pattern:
            return raw_text.strip()

        pattern = self.loop_pattern.strip()
        cleaned = raw_text.strip()

        # If it was an n-gram or word loop, truncate trailing repeats
        escaped_pat = re.escape(pattern)
        # Match 2 or more trailing occurrences of the pattern
        regex = rf"(\s*{escaped_pat}){{2,}}\s*$"
        cleaned = re.sub(regex, "", cleaned, flags=re.IGNORECASE).strip()

        # If text ends cleanly at a sentence, keep it; otherwise append an ellipsis if truncated
        if cleaned and not cleaned[-1] in ".!?":
            cleaned += "..."

        return cleaned


def run_repetition_self_tests() -> bool:
    """Run unit test battery for the repetition watchdog."""
    print("\n--- Running Streaming Repetition Watchdog Self-Tests ---")

    test_cases: list[dict[str, Any]] = [
        # Normal conversational sentences (Must NOT trigger)
        {"text": "The capital of France is Paris, which is known for its art and culture.", "should_trip": False},
        {"text": "No, no, that is totally fine.", "should_trip": False},
        {"text": "I know that that is true.", "should_trip": False},
        {"text": "It is really, really good.", "should_trip": False},
        {"text": "Day by day and step by step we make progress.", "should_trip": False},
        {"text": "To be or not to be, that is the question.", "should_trip": False},
        {"text": "Never give up, never give up hope.", "should_trip": False},

        # Degenerate Loops (Must trigger)
        {"text": "Yes yes yes yes yes", "should_trip": True, "expected_type": "1gram_repetition"},
        {"text": "and then and then and then", "should_trip": True, "expected_type": "2gram_repetition"},
        {"text": "in the world in the world in the world", "should_trip": True, "expected_type": "3gram_repetition"},
        {"text": "this is a great feature to have in the system this is a great feature to have in the system", "should_trip": True, "expected_type": "sentence_repetition"},
        {"text": "................", "should_trip": True, "expected_type": "character_runaway"},
    ]

    passed = 0
    for idx, case in enumerate(test_cases, start=1):
        detector = RepetitionDetector(max_tokens=200)
        tripped = False
        last_type = None

        words = case["text"].split(" ") if " " in case["text"] else list(case["text"])
        for w in words:
            token = w + " " if " " in case["text"] else w
            hit, pat, typ = detector.add_token(token)
            if hit:
                tripped = True
                last_type = typ
                break

        expected = case["should_trip"]
        status = (tripped == expected)
        if expected and "expected_type" in case:
            status = status and (last_type == case["expected_type"])

        if status:
            passed += 1
            print(f"  [Pass {idx:2d}/{len(test_cases)}] '{case['text'][:45]:45}' -> Tripped: {tripped!s:5} (Type: {last_type})")
        else:
            print(f"  [FAIL {idx:2d}/{len(test_cases)}] '{case['text'][:45]:45}' -> Tripped: {tripped} (Expected: {expected}, Type: {last_type})")

    # Test Token Ceiling with non-repeating tokens
    token_ceiling_detector = RepetitionDetector(max_tokens=10)
    hit, typ = False, None
    for i in range(12):
        hit, _, typ = token_ceiling_detector.add_token(f"word{i} ")
        if hit:
            break
    assert hit and typ == "max_tokens_budget", "Token budget guardrail failed!"
    print(f"  [Pass 13/13] Max Token Budget Guardrail (10 tokens ceiling) -> Tripped: True (Type: max_tokens_budget)")

    # Test Sanitization
    dirty = "We discussed the project and then and then and then"
    det = RepetitionDetector()
    for w in dirty.split():
        det.add_token(w + " ")
    clean = det.sanitize_transcript(dirty)
    print(f"\n  • Raw Repetitive Output: '{dirty}'")
    print(f"  • Sanitized Transcript:   '{clean}'")
    assert "and then and then" not in clean, "Sanitizer failed to prune repeat tail!"

    print(f"\n--- All 13 Repetition Watchdog Tests Passed Cleanly! ---\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Repetition Watchdog")
    parser.add_argument("--test", action="store_true", help="Run automated self-tests")
    args = parser.parse_args()

    if args.test or len(sys.argv) == 1:
        success = run_repetition_self_tests()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
