# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Resume saved speech at a nearby sentence or clause without another LLM call."""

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


# Conversational resumption intent regular expression
RESUMPTION_REGEX = re.compile(
    r"^(?:(?:oh|sorry|oh\s+sorry|please|can\s+you|could\s+you|yeah|ok|okay)\s+)*"
    r"(?:continue|go\s+on|keep\s+going|go\s+ahead|carry\s+on|keep\s+talking|resume|"
    r"finish(?:\s+what\s+you\s+were\s+saying)?|"
    r"what\s+were\s+you\s+saying(?:\s+before)?|"
    r"(?:what\s+did\s+you\s+say|you\s+were\s+saying|as\s+you\s+were\s+saying))"
    r"(?:\s+(?:please|before|earlier))?$",
    re.IGNORECASE,
)


MAX_REWIND = 12
_SENTENCE = re.compile(r"""[.!?…]+["'”’)]*\s+|\n""")
_CLAUSE = re.compile(r"""[,:;]["'”’)]*\s+|[—–]|\s-\s""")
_TITLE = re.compile(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|e\.g|i\.e|[a-z])\.$", re.I)


def restart_index(text: str, tokens: list[re.Match[str]], cutoff: int, fallback: int) -> int:
    """Return a token index. Only search the already spoken side of the cut."""
    if cutoff == len(tokens):
        return cutoff
    clause = None
    for i in range(cutoff, max(0, cutoff - MAX_REWIND - 1), -1):
        left = tokens[i - 1].end()
        gap = text[left:tokens[i].start()]
        if _SENTENCE.search(gap) and not _TITLE.search(text[:left + 1]):
            return i
        if clause is None and _CLAUSE.search(gap):
            clause = i
    if cutoff <= MAX_REWIND:
        return 0
    if clause is not None:
        if clause < cutoff and tokens[clause].group().lower() == "and":
            return clause + 1
        return clause
    start = cutoff - fallback
    # Avoid starting in the middle of contractions, hyphenated words or numbers.
    while start and not any(c.isspace() for c in text[tokens[start - 1].end():tokens[start].start()]):
        start -= 1
    return start if cutoff - start <= MAX_REWIND else cutoff - fallback


@dataclass
class InterruptionEnvelope:
    """State snapshot captured when an assistant utterance is aborted mid-speech."""

    turn_id: int
    full_assistant_reply: str
    spoken_reply: str
    anchor_words: str
    unspoken_residual: str
    interruption_type: str = "barge_in"
    timestamp: float = 0.0
    restart_offset: int = 0

    def has_residual(self) -> bool:
        """Check if there is meaningful unspoken text remaining to resume."""
        return any(c.isalnum() for c in self.unspoken_residual)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResumptionEngine:
    """Manages conversational interruption envelopes and generates overlap resumption turns."""

    def __init__(
        self,
        anchor_word_count: int = 5,
        default_preamble: str = "As I was saying, ",
    ) -> None:
        self.anchor_word_count = max(1, min(6, anchor_word_count))
        self.default_preamble = default_preamble
        self.active_envelope: InterruptionEnvelope | None = None

    @staticmethod
    def is_resumption_intent(text: str) -> bool:
        """Check if user transcript matches conversational resumption intent (R)."""
        clean = re.sub(r"[^\w\s]", " ", text.lower()).strip()
        clean = re.sub(r"\s+", " ", clean)
        if not clean:
            return False
        return bool(RESUMPTION_REGEX.match(clean))

    def capture_interruption(
        self,
        turn_id: int,
        full_reply: str,
        spoken_reply: str,
        interruption_type: str = "barge_in",
    ) -> InterruptionEnvelope:
        """Construct and store an InterruptionEnvelope from an aborted turn."""
        full_clean = full_reply.strip()
        raw_spoken = spoken_reply.strip()

        spoken_clean = re.sub(
            r"\s*—?\s*\[interrupted(?:\s+before\s+speaking)?\]\s*$",
            "", raw_spoken, flags=re.IGNORECASE,
        ).rstrip("— ").strip()
        tokens = list(re.finditer(r"\w+", full_clean))
        spoken = re.findall(r"\w+", spoken_clean)
        cutoff = len(spoken)
        # Uncertain alignment must never drop potentially unheard words.
        if [t.group().casefold() for t in tokens[:cutoff]] != [w.casefold() for w in spoken]:
            cutoff = 0
        start = restart_index(full_clean, tokens, cutoff, self.anchor_word_count)
        end = tokens[cutoff - 1].end() if cutoff else 0
        residual = full_clean[end:].lstrip(" ,;:.-!?…") if cutoff else full_clean
        anchor_words = full_clean[tokens[start].start():end] if start < cutoff else ""

        envelope = InterruptionEnvelope(
            turn_id=turn_id,
            full_assistant_reply=full_clean,
            spoken_reply=spoken_clean,
            anchor_words=anchor_words,
            unspoken_residual=residual,
            interruption_type=interruption_type,
            timestamp=time.perf_counter(),
            restart_offset=tokens[start].start() if 0 < start < len(tokens) else 0,
        )
        self.active_envelope = envelope
        return envelope

    def build_resumption_text(
        self,
        envelope: InterruptionEnvelope | None = None,
        preamble: str | None = None,
    ) -> str | None:
        """Synthesize conversational overlap resumption text combining anchor and residual."""
        target_env = envelope or self.active_envelope
        if target_env is None or not target_env.has_residual():
            return None

        lead = preamble if preamble is not None else self.default_preamble
        # Slice the original text to preserve punctuation at the join.
        body = target_env.full_assistant_reply[target_env.restart_offset:]
        if lead and body.startswith(lead):
            return body
        return (lead + body).strip()

    def recapture(self, previous: InterruptionEnvelope, spoken: str, turn_id: int,
                  interruption_type: str) -> InterruptionEnvelope:
        """Map resumed playback back to the original reply, ignoring repeated words."""
        playback = self.build_resumption_text(previous) or ""
        heard = re.findall(r"\w+", spoken.split("[interrupted", 1)[0].casefold())
        expected = re.findall(r"\w+", playback.casefold())
        original = previous.full_assistant_reply
        tokens = list(re.finditer(r"\w+", original))
        remaining = len(re.findall(r"\w+", previous.unspoken_residual))
        # The preamble and rewind precede the same suffix as the original.
        progress = len(heard) - (len(expected) - remaining)
        if progress <= 0 or heard != expected[:len(heard)]:
            self.active_envelope = previous
            return previous
        end = tokens[len(tokens) - remaining + progress - 1].end()
        return self.capture_interruption(turn_id, original, original[:end], interruption_type)

    def clear(self) -> None:
        """Clear active envelope upon normal turn completion or new topic query."""
        self.active_envelope = None


def get_default_resumption_engine() -> ResumptionEngine:
    """Create a fresh resumption engine for one conversation."""
    return ResumptionEngine()
