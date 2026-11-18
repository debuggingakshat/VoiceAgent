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


# Sociolinguistic listener continuers (Aizuchi / nodding tokens)
DEFAULT_BACKCHANNEL_CONTINUERS: frozenset[str] = frozenset({
    "yes",
    "yeah",
    "yep",
    "yup",
    "uh-huh",
    "uh huh",
    "uhhuh",
    "mhm",
    "mm-hmm",
    "mmhmm",
    "mm",
    "right",
    "okay",
    "ok",
    "sure",
    "gotcha",
    "cool",
    "aye",
    "ah",
    "i see",
    "makes sense",
    "alright",
    "true",
    "correct",
    "indeed",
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
    ) -> None:
        self.continuers = frozenset(continuers) if continuers is not None else DEFAULT_BACKCHANNEL_CONTINUERS
        self.abort_commands = frozenset(abort_commands) if abort_commands is not None else DEFAULT_ABORT_COMMANDS

    @staticmethod
    def normalize_text(text: str) -> str:
        """Strip punctuation, normalize whitespace, and convert to lower case."""
        # Replace non-word/non-hyphen characters with space
        cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
        # Collapse multiple spaces and hyphens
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
        for w in words:
            if w in self.abort_commands:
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
            intent="multiword_barge_in",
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
        """Transcribe micro-audio burst with local Whisper and classify lexical intent."""
        if len(audio) == 0:
            return ClassificationResult(
                is_backchannel=False,
                intent="empty_audio",
                transcript="",
                confidence=0.0,
                latency_ms=0.0,
                word_count=0,
            )

        # Ensure audio is 16,000 Hz mono for Whisper
        if sample_rate != 16000 and len(audio) > 0:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(16000, sample_rate)
            audio = resample_poly(audio, 16000 // g, sample_rate // g).astype(np.float32)

        t0 = time.perf_counter()
        transcript, _, _ = transcribe(audio)
        stt_latency_ms = (time.perf_counter() - t0) * 1000.0

        return self.classify_text(transcript, latency_ms=stt_latency_ms)


def get_default_backchannel_detector() -> BackchannelDetector:
    """Return a singleton instance of BackchannelDetector."""
    return BackchannelDetector()
