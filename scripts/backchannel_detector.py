# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lexical and Acoustic Backchannel Continuer Classification for Conversational Speech AI.

Distinguishes passive conversational continuers ("uh-huh", "yeah", "mhm", "right", "okay")
from active turn-stealing barge-in interruptions ("wait", "stop", "no", "what did you say?").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

from transcribe_audio import transcribe


DEFAULT_MICRO_BURST_PAD_MS = 150.0
# Conservative heuristics for the local base.en model, not calibrated probabilities.
WEAK_TOKEN_MAX_SAMPLES = 6 * 512  # 192 ms at 16 kHz before padding
WEAK_TOKEN_THRESHOLD = 0.001


# Sociolinguistic listener continuers (Aizuchi, subconscious agreements & nodding tokens)
DEFAULT_BACKCHANNEL_CONTINUERS: frozenset[str] = frozenset({
    # Core vocalizations & Whisper spelling variants
    "yes",
    "yeah",
    "yea",
    "ya",
    "yep",
    "yup",
    "aye",
    "uh-huh",
    "uh huh",
    "uhhuh",
    "uhuh",
    "mhm",
    "mm-hmm",
    "mmhmm",
    "mm-hm",
    "mm hm",
    "mhmm",
    "mm",
    "hmm",
    "hmmm",
    "hm",
    "aha",
    "ah",
    "oh",
    # Single-word acknowledgments & subconscious agreements
    "right",
    "okay",
    "ok",
    "sure",
    "gotcha",
    "cool",
    "alright",
    "true",
    "correct",
    "indeed",
    "agree",
    "agreed",
    "understand",
    "understood",
    "exactly",
    "precisely",
    "definitely",
    "absolutely",
    "totally",
    "certainly",
    "obviously",
    "naturally",
    "fair",
    "fine",
    "nice",
    "great",
    "good",
    "sweet",
    "interesting",
    "awesome",
    "wonderful",
    "roger",
    "copy",
    # Natural 2-3 word agreement & active-listening phrases
    "all right",
    "i see",
    "i understand",
    "i agree",
    "makes sense",
    "that makes sense",
    "got it",
    "i got it",
    "for sure",
    "of course",
    "sounds good",
    "fair enough",
    "good point",
    "that s true",
    "thats true",
    "that s right",
    "thats right",
    "oh okay",
    "oh yeah",
    "oh i see",
    "right on",
    "totally agree",
})

# Conversational abort imperatives & turn-stealing markers
DEFAULT_ABORT_COMMANDS: frozenset[str] = frozenset({
    "wait",
    "stop",
    "no",
    "hold",
    "pause",
    "shut",
    "quiet",
    "cancel",
    "what",
    "hang on",
    "one sec",
    "excuse me",
    "but",
    "dont",
})


@dataclass(frozen=True)
class ClassificationResult:
    """Structured outcome of lexical/acoustic backchannel classification."""
    is_backchannel: bool
    intent: str
    transcript: str
    confidence: float
    latency_ms: float
    word_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_backchannel": self.is_backchannel,
            "intent": self.intent,
            "transcript": self.transcript,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "word_count": self.word_count,
        }


class BackchannelDetector:
    """Classifies user micro-speech bursts as passive continuers or active barge-in interruptions."""

    def __init__(
        self,
        continuers: set[str] | frozenset[str] | None = None,
        abort_commands: set[str] | frozenset[str] | None = None,
        pad_ms: float = DEFAULT_MICRO_BURST_PAD_MS,
    ) -> None:
        self.continuers = frozenset(continuers) if continuers is not None else DEFAULT_BACKCHANNEL_CONTINUERS
        self.abort_commands = frozenset(abort_commands) if abort_commands is not None else DEFAULT_ABORT_COMMANDS
        self.pad_ms = max(0.0, float(pad_ms))

    @staticmethod
    def normalize_text(text: str) -> str:
        """Strip punctuation, normalize whitespace, and convert to lower case."""
        # Preserve contractions as one token so "don't" matches "dont".
        text = re.sub(r"(?<=\w)['’](?=\w)", "", text)
        cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
        # Keep hyphenated acknowledgements such as uh-huh intact.
        return re.sub(r"\s+", " ", cleaned).strip()

    def classify_text(self, text: str, latency_ms: float = 0.0) -> ClassificationResult:
        """Classify a transcription string into backchannel continuer vs true barge-in."""
        clean = self.normalize_text(text)
        words = clean.split()
        word_count = len(words)

        # Case 1: Empty or acoustic artifact
        if not words:
            return ClassificationResult(
                is_backchannel=False,
                intent="silence_artifact",
                transcript=text,
                confidence=0.5,
                latency_ms=latency_ms,
                word_count=0,
            )

        # Case 2: Turn-seizing abort command word detected (e.g. "wait", "stop", "no", "yeah, but...")
        # Match whole phrases at token boundaries, including "hang on" and "one sec".
        padded = f" {clean} "
        if any(f" {command} " in padded for command in self.abort_commands):
            return ClassificationResult(
                is_backchannel=False,
                intent="abort_command",
                transcript=text,
                confidence=0.95,
                latency_ms=latency_ms,
                word_count=word_count,
            )

        # Case 3: Exact match for multi-word continuer phrase (e.g. "uh huh", "i see", "makes sense")
        if clean in self.continuers:
            return ClassificationResult(
                is_backchannel=True,
                intent="backchannel_continuer",
                transcript=text,
                confidence=0.98,
                latency_ms=latency_ms,
                word_count=word_count,
            )

        # Case 4: Short 1-2 word utterance where all individual tokens are recognized continuers
        # (e.g. "yeah okay", "right cool", "mhm yeah")
        if word_count <= 2 and all(w in self.continuers for w in words):
            return ClassificationResult(
                is_backchannel=True,
                intent="backchannel_continuer",
                transcript=text,
                confidence=0.92,
                latency_ms=latency_ms,
                word_count=word_count,
            )

        # Case 5: Multi-word utterance or non-continuer vocabulary (e.g. "I have a question", "Actually tell me...")
        return ClassificationResult(
            is_backchannel=False,
            intent="single_word_barge_in" if word_count == 1 else "multiword_barge_in",
            transcript=text,
            confidence=0.90,
            latency_ms=latency_ms,
            word_count=word_count,
        )

    def classify_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> ClassificationResult:
        """Transcribe micro-audio burst with pre/post silence padding and classify lexical intent."""
        pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return ClassificationResult(
                is_backchannel=False,
                intent="empty_audio",
                transcript="",
                confidence=0.0,
                latency_ms=0.0,
                word_count=0,
            )

        # Ensure audio is 16,000 Hz mono float32 for Whisper
        if sample_rate != 16000:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(16000, sample_rate)
            pcm = resample_poly(pcm, 16000 // g, sample_rate // g).astype(np.float32)

        short_burst = pcm.size <= WEAK_TOKEN_MAX_SAMPLES
        # Padding changes decoder context. It cannot recover sounds lost during segmentation.
        pad_samples = round(16000.0 * (self.pad_ms / 1000.0))
        if pad_samples > 0:
            sil = np.zeros(pad_samples, dtype=np.float32)
            pcm = np.concatenate((sil, pcm, sil))

        t0 = time.perf_counter()
        scores: list[float] = []
        if short_burst:
            transcript, _, _ = transcribe(pcm, token_scores=scores)
        else:
            transcript, _, _ = transcribe(pcm)
        stt_latency_ms = (time.perf_counter() - t0) * 1000.0

        result = self.classify_text(transcript, latency_ms=stt_latency_ms)
        # A single extremely weak token is insufficient evidence to take the
        # floor. Preserve explicit commands and backchannels, even at low scores.
        if (result.intent == "single_word_barge_in" and len(scores) == 1
                and 0 <= scores[0] < WEAK_TOKEN_THRESHOLD):
            return ClassificationResult(
                is_backchannel=False, intent="silence_artifact", transcript="",
                confidence=0.0, latency_ms=stt_latency_ms, word_count=0,
            )
        return result


def get_default_backchannel_detector() -> BackchannelDetector:
    """Return a singleton instance of BackchannelDetector."""
    return BackchannelDetector()
