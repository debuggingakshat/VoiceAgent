# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cognitive NLP: Conversational Self-Correction & False Start Disfluency Parser.

Decomposes spontaneous disfluent human turns into the tripartite linguistic structure
(Levelt 1983, Shriberg 1994):
    Utterance = Prefix + Reparandum + Interregnum + Repair + Continuation

Where:
    - Reparandum: Abandoned or retracted entity/clause to discard ("Paris", "2 PM").
    - Interregnum: Conversational pivot marker ("wait no", "actually make it", "scratch that").
    - Repair: Intended replacement entity or full clause ("Tokyo", "4 PM").
    - Prefix: Context leading up to the reparandum ("What is the weather in ").
    - Continuation: Terminal punctuation or remaining clause ("?").

Provides dual-mode resolution:
    - Mode A (Strict Normalization): Prunes retracted entity/intent for clean LLM input.
    - Mode B (Structural Prompt Steering): Injects explicit attention steering tags.
Runs deterministically in sub-0.1ms with zero LLM overhead.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import sys
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# Common prepositions that bind nominal/adverbial entities to their clause prefix
PREPOSITIONS: frozenset[str] = frozenset({
    "in", "to", "at", "for", "on", "from", "with", "of", "about", "into", "towards",
    "by", "as", "like", "than", "between", "through", "over", "under", "around"
})

# Clause-initiating interrogatives, auxiliaries, and imperatives
CLAUSE_STARTERS: frozenset[str] = frozenset({
    "what", "whats", "where", "wheres", "when", "whens", "who", "whos", "why", "whys",
    "how", "hows", "tell", "explain", "show", "give", "can", "could", "would", "will",
    "is", "are", "do", "does", "did", "set", "make", "book", "find", "search", "list",
    "open", "close", "launch", "add", "read", "check", "cancel"
})

# Conversational pivot marker patterns categorized by linguistic intent
# 1. Total intent pivot: completely cancels and replaces previous query
RE_INTENT_PIVOT = re.compile(
    r"(?P<boundary>\.\.\.|[-–—,;.?!]|\s+|^)\s*"
    r"(?P<pivot>"
    r"(?:actually\s*,?\s*)?(?:scratch\s+that|never\s*mind(?:\s+that|\s+what\s+i\s+said)?|"
    r"forget\s+(?:that|it|about\s+that)|cancel\s+that|ignore\s+that|strike\s+that|on\s+second\s+thought)"
    r")(?:\s*[-–—,;.?!]\s*|\s+)",
    re.IGNORECASE,
)

# 2. Retraction & correction: entity or phrase revision
RE_CORRECTION_PIVOT = re.compile(
    r"(?P<boundary>\.\.\.|[-–—,;.?!]|\s+)\s*"
    r"(?P<pivot>"
    r"wait[\s,.;?!—–-]+no|no[\s,.;?!—–-]+wait|wait[\s,.;?!—–-]+not|"
    r"no[\s,.;?!—–-]+actually|wait[\s,.;?!—–-]+actually|actually[\s,.;?!—–-]+wait|"
    r"hold\s+on[\s,.;?!—–-]+no|hold\s+on[\s,.;?!—–-]+wait|"
    r"(?:(?:oh\s+)?sorry[\s,.;?!—–-]+)?(?:i\s+meant?|what\s+i\s+meant\s+(?:to\s+say\s+)?was)|"
    r"(?:actually[\s,.;?!—–-]+)?(?:make\s+that|make\s+it)|"
    r"(?:(?<=\.\.\.)|(?<=[,;.?!–—\-]))\s*(?:actually|in\s+fact|better\s+yet|or\s+rather|rather)|"
    r"(?:(?<=\.\.\.)|(?<=[,;.?!–—\-]))\s*no\s*,\s*"
    r")(?:\s*[-–—,;.?!]\s*|\s+)",
    re.IGNORECASE,
)

# 3. False start / abrupt hesitation restart
RE_FALSE_START_PIVOT = re.compile(
    r"(?P<boundary>\.\.\.|[-–—,;.?!])\s*"
    r"(?P<pivot>wait|hold\s+on)\s*,\s*",
    re.IGNORECASE,
)


# Repair resolution modes
MODE_NORMALIZE = "normalize"  # Mode A: Strict normalization (prunes retracted clause/entity)
MODE_STEERING = "steering"    # Mode B: Structural prompt steering (injects attention guidance tag)
MODE_HYBRID = "hybrid"        # Hybrid: Mode A for unambiguous replacements, Mode B for complex clauses


@dataclass(frozen=True)
class DisfluencyResult:
    """Structured breakdown of a conversational disfluency parse."""

    original_text: str
    is_disfluent: bool
    reparandum: str
    interregnum: str
    repair: str
    prefix: str
    continuation: str
    normalized_text: str
    pivot_category: str  # "entity_correction", "intent_pivot", "clause_revision", "false_start", "none"
    confidence: float
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_steering_prompt(self, include_original: bool = False) -> str:
        """Mode B: Injects a structural attention tag guiding the LLM."""
        if not self.is_disfluent:
            return self.original_text
        tag = (
            f"[Self-Correction: User amended query mid-utterance. "
            f"Retracted: '{self.reparandum}'. "
            f"Amendment: '{self.repair}'. "
            f"Fulfill ONLY this amended request: '{self.normalized_text}']"
        )
        if include_original:
            return f"{tag}\n{self.original_text}"
        return f"{tag} {self.normalized_text}"


class DisfluencyParser:
    """Parses spontaneous human speech disfluencies and repairs them deterministically."""

    def __init__(self) -> None:
        pass

    def parse(self, text: str) -> DisfluencyResult:
        """Decompose a user turn into prefix, reparandum, interregnum, repair, and normalized output.
        
        Executes in < 0.1ms via compiled deterministic regexes and constituent heuristics.
        """
        t0 = time.perf_counter()
        raw_text = text.strip()
        if not raw_text:
            return DisfluencyResult(
                original_text=text,
                is_disfluent=False,
                reparandum="",
                interregnum="",
                repair="",
                prefix="",
                continuation="",
                normalized_text="",
                pivot_category="none",
                confidence=1.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Search for total intent pivots ("scratch that", "never mind", etc.)
        match_intent = RE_INTENT_PIVOT.search(raw_text)
        if match_intent:
            pre = raw_text[:match_intent.start()].strip()
            # Only count as disfluency if there was substantive speech prior to the pivot
            if pre:
                interregnum = match_intent.group("pivot").strip()
                post = raw_text[match_intent.end():].strip()
                
                # Strip terminal punctuation for continuation
                m_punct = re.search(r"([.?!]+)$", post)
                continuation = m_punct.group(1) if m_punct else ""
                post_content = post[:-len(continuation)].strip() if continuation else post

                # Capitalize first letter of normalized text
                normalized = post_content + continuation
                if normalized and normalized[0].islower():
                    normalized = normalized[0].upper() + normalized[1:]

                latency_ms = (time.perf_counter() - t0) * 1000.0
                return DisfluencyResult(
                    original_text=text,
                    is_disfluent=True,
                    reparandum=pre,
                    interregnum=interregnum,
                    repair=post_content,
                    prefix="",
                    continuation=continuation,
                    normalized_text=normalized,
                    pivot_category="intent_pivot",
                    confidence=0.98,
                    latency_ms=latency_ms,
                )

        # 2. Search for entity/phrase correction pivots ("wait no", "actually make it", etc.)
        match_corr = RE_CORRECTION_PIVOT.search(raw_text)
        if match_corr:
            pre = raw_text[:match_corr.start()].strip()
            if pre:
                interregnum = match_corr.group("pivot").strip()
                post = raw_text[match_corr.end():].strip()
                res = self._resolve_entity_or_clause_repair(
                    pre=pre,
                    post=post,
                    interregnum=interregnum,
                    original_text=text,
                    t0=t0,
                )
                if res is not None:
                    return res

        # 3. Search for false starts ("Can you... wait, tell me about Einstein")
        match_fs = RE_FALSE_START_PIVOT.search(raw_text)
        if match_fs:
            pre = raw_text[:match_fs.start()].strip()
            if pre:
                interregnum = match_fs.group("pivot").strip()
                post = raw_text[match_fs.end():].strip()
                m_punct = re.search(r"([.?!]+)$", post)
                continuation = m_punct.group(1) if m_punct else ""
                post_content = post[:-len(continuation)].strip() if continuation else post

                normalized = post_content + continuation
                if normalized and normalized[0].islower():
                    normalized = normalized[0].upper() + normalized[1:]

                latency_ms = (time.perf_counter() - t0) * 1000.0
                return DisfluencyResult(
                    original_text=text,
                    is_disfluent=True,
                    reparandum=pre,
                    interregnum=interregnum,
                    repair=post_content,
                    prefix="",
                    continuation=continuation,
                    normalized_text=normalized,
                    pivot_category="false_start",
                    confidence=0.92,
                    latency_ms=latency_ms,
                )

        # Clean, non-disfluent turn
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DisfluencyResult(
            original_text=text,
            is_disfluent=False,
            reparandum="",
            interregnum="",
            repair="",
            prefix="",
            continuation="",
            normalized_text=raw_text,
            pivot_category="none",
            confidence=1.0,
            latency_ms=latency_ms,
        )

    def normalize(self, text: str) -> str:
        """Mode A: Strict normalization returning clean query with disfluency pruned."""
        return self.parse(text).normalized_text

    def format_steering_prompt(self, text: str, include_original: bool = False) -> str:
        """Mode B: Injects structural prompt steering tag if disfluent, or returns original text."""
        return self.parse(text).to_steering_prompt(include_original=include_original)

    def resolve_turn(
        self,
        text: str,
        mode: str = MODE_NORMALIZE,
    ) -> tuple[str, DisfluencyResult]:
        """Resolve a conversational turn under Mode A (normalization), Mode B (steering), or Hybrid.

        Args:
            text: Raw speech-to-text transcript.
            mode: Resolution mode ('normalize', 'steering', or 'hybrid').

        Returns:
            Tuple of (prepared_prompt_text, DisfluencyResult).
        """
        result = self.parse(text)
        if not result.is_disfluent:
            return result.original_text, result

        if mode == MODE_NORMALIZE:
            return result.normalized_text, result
        elif mode == MODE_STEERING:
            return result.to_steering_prompt(), result
        elif mode == MODE_HYBRID:
            # High-confidence simple entity replacements and intent pivots use strict normalization (Mode A)
            # Complex clause revisions receive structural steering tags (Mode B)
            if (
                result.pivot_category in ("entity_correction", "intent_pivot")
                and result.confidence >= 0.95
            ):
                return result.normalized_text, result
            return result.to_steering_prompt(), result
        else:
            raise ValueError(
                f"Unknown resolution mode: {mode!r}. Expected 'normalize', 'steering', or 'hybrid'."
            )

    def _resolve_entity_or_clause_repair(
        self,
        pre: str,
        post: str,
        interregnum: str,
        original_text: str,
        t0: float,
    ) -> DisfluencyResult | None:
        """Resolves whether a correction pivot amends an entity, a phrase, or an entire clause."""
        pre_clean = pre.strip()
        post_clean = post.strip()
        if not post_clean:
            return None

        # Extract terminal punctuation from post to preserve for the final normalized sentence
        m_punct = re.search(r"([.?!]+)$", post_clean)
        continuation = m_punct.group(1) if m_punct else ""
        post_content = post_clean[:-len(continuation)].strip() if continuation else post_clean

        # Check if post begins with a frame like "make that", "make it", "let's do"
        m_frame = re.match(
            r"^(?:(?:actually\s*,?\s*)?(?:make\s+(?:that|it)|do|lets\s+do|let\s+us\s+do))\s+",
            post_content,
            re.IGNORECASE,
        )
        if m_frame:
            # Consume frame into interregnum
            interregnum = f"{interregnum} {m_frame.group(0).strip()}".strip()
            post_content = post_content[m_frame.end():].strip()

        words_post = post_content.split()
        first_post_word = (
            re.sub(r"[^\w]", "", words_post[0].lower()) if words_post else ""
        )
        words_pre = pre_clean.split()
        first_pre_word = (
            re.sub(r"[^\w]", "", words_pre[0].lower()) if words_pre else ""
        )

        # Case A: Post is a full clause, question, or parallel verb revision (e.g., "open Safari")
        if first_post_word in CLAUSE_STARTERS and (
            len(words_post) >= 3 or (len(words_post) >= 2 and first_post_word == first_pre_word)
        ):
            normalized = post_content + continuation
            if normalized and normalized[0].islower():
                normalized = normalized[0].upper() + normalized[1:]
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return DisfluencyResult(
                original_text=original_text,
                is_disfluent=True,
                reparandum=pre_clean,
                interregnum=interregnum,
                repair=post_content,
                prefix="",
                continuation=continuation,
                normalized_text=normalized,
                pivot_category="clause_revision",
                confidence=0.96,
                latency_ms=latency_ms,
            )

        # Case B: Prepositional binding in pre (e.g., "weather in Paris" -> "weather in Tokyo")
        tokens_pre = pre_clean.split()
        prep_idx = -1
        for i in range(len(tokens_pre) - 1, -1, -1):
            clean_tok = re.sub(r"[^\w]", "", tokens_pre[i].lower())
            if clean_tok in PREPOSITIONS:
                prep_idx = i
                break

        if prep_idx != -1 and prep_idx < len(tokens_pre) - 1:
            prefix = " ".join(tokens_pre[: prep_idx + 1]) + " "
            reparandum = " ".join(tokens_pre[prep_idx + 1 :])
            reparandum_clean = re.sub(r"[,;.?!–—\-]+$", "", reparandum)
            repair = post_content
            normalized = prefix + repair + continuation
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return DisfluencyResult(
                original_text=original_text,
                is_disfluent=True,
                reparandum=reparandum_clean,
                interregnum=interregnum,
                repair=repair,
                prefix=prefix,
                continuation=continuation,
                normalized_text=normalized,
                pivot_category="entity_correction",
                confidence=0.97,
                latency_ms=latency_ms,
            )

        # Case C: Shared tail tokens (e.g. "3 tickets" vs "5 tickets")
        if len(tokens_pre) >= 2 and len(words_post) >= 2:
            clean_last_pre = re.sub(r"[^\w]", "", tokens_pre[-1].lower())
            clean_last_post = re.sub(r"[^\w]", "", words_post[-1].lower())
            if clean_last_pre == clean_last_post:
                n = len(words_post)
                prefix = " ".join(tokens_pre[:-n]) + (" " if len(tokens_pre) > n else "")
                reparandum = " ".join(tokens_pre[-n:])
                reparandum_clean = re.sub(r"[,;.?!–—\-]+$", "", reparandum)
                repair = post_content
                normalized = prefix + repair + continuation
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return DisfluencyResult(
                    original_text=original_text,
                    is_disfluent=True,
                    reparandum=reparandum_clean,
                    interregnum=interregnum,
                    repair=repair,
                    prefix=prefix,
                    continuation=continuation,
                    normalized_text=normalized,
                    pivot_category="entity_correction",
                    confidence=0.95,
                    latency_ms=latency_ms,
                )

        # Case D: Single-entity pre (e.g., "Paris... wait no, Tokyo")
        if len(tokens_pre) == 1:
            reparandum_clean = re.sub(r"[,;.?!–—\-]+$", "", tokens_pre[0])
            normalized = post_content + continuation
            if normalized and normalized[0].islower():
                normalized = normalized[0].upper() + normalized[1:]
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return DisfluencyResult(
                original_text=original_text,
                is_disfluent=True,
                reparandum=reparandum_clean,
                interregnum=interregnum,
                repair=post_content,
                prefix="",
                continuation=continuation,
                normalized_text=normalized,
                pivot_category="entity_correction",
                confidence=0.95,
                latency_ms=latency_ms,
            )

        # Case E: Default tail replacement (final entity of multi-word pre)
        prefix = " ".join(tokens_pre[:-1]) + " "
        reparandum = tokens_pre[-1]
        reparandum_clean = re.sub(r"[,;.?!–—\-]+$", "", reparandum)
        repair = post_content
        normalized = prefix + repair + continuation
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DisfluencyResult(
            original_text=original_text,
            is_disfluent=True,
            reparandum=reparandum_clean,
            interregnum=interregnum,
            repair=repair,
            prefix=prefix,
            continuation=continuation,
            normalized_text=normalized,
            pivot_category="entity_correction",
            confidence=0.92,
            latency_ms=latency_ms,
        )


if __name__ == "__main__":
    print("=" * 70)
    print(" DisfluencyParser Interactive Self-Verification Battery")
    print("=" * 70)

    parser = DisfluencyParser()

    test_examples = [
        # Entity retractions with prepositions
        ("What's the weather in Paris... wait no, Tokyo?", "What's the weather in Tokyo?"),
        ("Book a flight to Boston, no wait, New York.", "Book a flight to New York."),
        ("Set meeting for 2 PM... actually make it 4 PM.", "Set meeting for 4 PM."),
        ("Tell me about lions, wait no, tigers.", "Tell me about tigers."),
        ("Order pizza with mushrooms, sorry I meant pepperoni.", "Order pizza with pepperoni."),
        # Entity retractions with shared tails
        ("I want 3 tickets, sorry I meant 5 tickets.", "I want 5 tickets."),
        # Single entity utterances
        ("Paris... wait no, Tokyo.", "Tokyo."),
        # Intent pivots (total query replacement)
        ("Explain quantum computing... scratch that, tell me a quick joke.", "Tell me a quick joke."),
        ("What is the time? Never mind that, who won the game?", "Who won the game?"),
        ("How far is Mars? On second thought, tell me about Venus.", "Tell me about Venus."),
        # Full clause revisions
        ("What's the weather in Paris, no wait, what's the weather in Tokyo?", "What's the weather in Tokyo?"),
        # False starts
        ("Can you... wait, tell me about Einstein.", "Tell me about Einstein."),
        # Clean turns (non-disfluent)
        ("What is the capital of Japan?", "What is the capital of Japan?"),
        ("Actually, what is your name?", "Actually, what is your name?"),
        ("I actually like programming in Python.", "I actually like programming in Python."),
        ("Wait, what time does the store open?", "Wait, what time does the store open?"),
    ]

    all_passed = True
    latencies = []
    for raw, expected in test_examples:
        res = parser.parse(raw)
        latencies.append(res.latency_ms)
        status = "PASS" if res.normalized_text == expected else "FAIL"
        if status == "FAIL":
            all_passed = False
        print(f"[{status}] Original:   {raw}")
        print(f"       Normalized: {res.normalized_text}")
        if res.is_disfluent:
            print(f"       Category:   {res.pivot_category} (confidence: {res.confidence:.2f}, {res.latency_ms*1000:.1f}µs)")
            print(f"       Structure:  reparandum='{res.reparandum}' | interregnum='{res.interregnum}' | repair='{res.repair}'")
            print(f"       Steering:   {res.to_steering_prompt()}")
        print("-" * 70)

    # Validate Mode A, Mode B, and Hybrid via resolve_turn
    print("\n--- Verifying Dual-Mode Resolution (Stage 22.2) ---")
    sample_text = "What's the weather in Paris... wait no, Tokyo?"
    mode_a_text, _ = parser.resolve_turn(sample_text, mode=MODE_NORMALIZE)
    mode_b_text, _ = parser.resolve_turn(sample_text, mode=MODE_STEERING)
    mode_h_text, _ = parser.resolve_turn(sample_text, mode=MODE_HYBRID)

    assert mode_a_text == "What's the weather in Tokyo?", f"Mode A failed: {mode_a_text}"
    assert "[Self-Correction:" in mode_b_text and "Tokyo" in mode_b_text, f"Mode B failed: {mode_b_text}"
    assert mode_h_text == "What's the weather in Tokyo?", f"Hybrid failed: {mode_h_text}"
    print("[PASS] Mode A (Strict Normalization):    ", mode_a_text)
    print("[PASS] Mode B (Prompt Steering):         ", mode_b_text)
    print("[PASS] Mode Hybrid (Auto-Disambiguation):", mode_h_text)

    median_lat = sorted(latencies)[len(latencies) // 2]
    print(f"\nAll tests passed: {all_passed}")
    print(f"Median parsing latency: {median_lat*1000:.1f}µs ({median_lat:.4f} ms)")
