# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Conversational Resumption & Overlap Rewind Engine for Spoken Dialogue.

Provides Zero-LLM instant conversational resumption when a turn is interrupted:
1. Captures an `InterruptionEnvelope` upon confirmed barge-in (spoken text, anchor words, unspoken residual).
2. Detects user conversational resume intents ("continue", "go on", "keep going", "what were you saying?").
3. Synthesizes a 3-to-4 word overlap anchor ("As I was saying, [3 words] ... [residual]")
   bypassing LLM generation when a saved continuation exists.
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

    def has_residual(self) -> bool:
        """Check if there is meaningful unspoken text remaining to resume."""
        return any(c.isalnum() for c in self.unspoken_residual)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResumptionEngine:
    """Manages conversational interruption envelopes and generates overlap resumption turns."""

    def __init__(
        self,
        anchor_word_count: int = 3,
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

        # Handle case where user interrupted before physical speech began
        if raw_spoken in ("", "[interrupted before speaking]"):
            envelope = InterruptionEnvelope(
                turn_id=turn_id,
                full_assistant_reply=full_clean,
                spoken_reply="",
                anchor_words="",
                unspoken_residual=full_clean,
                interruption_type=interruption_type,
                timestamp=time.perf_counter(),
            )
            self.active_envelope = envelope
            return envelope

        # Strip UI interruption marker (`— [interrupted]`) so anchors and residual matching stay exact
        spoken_clean = re.sub(
            r"\s*—?\s*\[interrupted(?:\s+before\s+speaking)?\]\s*$",
            "",
            raw_spoken,
            flags=re.IGNORECASE,
        ).rstrip("— ").strip()
        if not spoken_clean:
            envelope = InterruptionEnvelope(
                turn_id=turn_id,
                full_assistant_reply=full_clean,
                spoken_reply="",
                anchor_words="",
                unspoken_residual=full_clean,
                interruption_type=interruption_type,
                timestamp=time.perf_counter(),
            )
            self.active_envelope = envelope
            return envelope

        # The playback estimate can omit punctuation or normalize whitespace.
        # Align whole words at the beginning, never a repeated phrase later on.
        tokens = list(re.finditer(r"\w+", full_clean))
        spoken = re.findall(r"\w+", spoken_clean)
        if spoken and [t.group().casefold() for t in tokens[:len(spoken)]] == [w.casefold() for w in spoken]:
            residual = full_clean[tokens[len(spoken) - 1].end():].lstrip(" ,;:.-!?…")
            anchor_words = " ".join(spoken_clean.split()[-self.anchor_word_count:])
        else:
            # An uncertain alignment must not silently skip unspoken content.
            residual = full_clean
            anchor_words = ""

        envelope = InterruptionEnvelope(
            turn_id=turn_id,
            full_assistant_reply=full_clean,
            spoken_reply=spoken_clean,
            anchor_words=anchor_words,
            unspoken_residual=residual,
            interruption_type=interruption_type,
            timestamp=time.perf_counter(),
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
        if lead and target_env.full_assistant_reply.startswith(lead):
            # A second interruption can land during the generated introduction.
            if not target_env.anchor_words or len(target_env.spoken_reply) <= len(lead):
                return target_env.full_assistant_reply
            spoken_body = target_env.spoken_reply[len(lead):].replace(" ... ", " ")
            anchor = " ".join(spoken_body.rstrip(" .").split()[-self.anchor_word_count:])
        else:
            anchor = target_env.anchor_words
        if anchor:
            # Repeat a short anchor to restore context.
            resumption = f"{lead}{anchor} ... {target_env.unspoken_residual}"
        else:
            # Utterance was interrupted before speech onset
            resumption = f"{lead}{target_env.unspoken_residual}"

        return resumption.strip()

    def clear(self) -> None:
        """Clear active envelope upon normal turn completion or new topic query."""
        self.active_envelope = None


def get_default_resumption_engine() -> ResumptionEngine:
    """Return a singleton instance of ResumptionEngine."""
    return ResumptionEngine()
