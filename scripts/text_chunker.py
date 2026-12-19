# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Streaming sentence and phrase boundary chunker for real-time TTS pipelining.

Accumulates streamed LLM tokens into complete, natural speakable chunks.
- Prevents premature splits on titles/abbreviations (e.g. Dr., Mr., vs.) and decimal numbers (e.g. 3.14).
- Respects acronyms (e.g. U.S., A.I.) while detecting true sentence ends when followed by capitalized words.
- Falls back to clause or word boundaries for long sentences to prevent audio playback stalls.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Any

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from synthesize_speech import sanitize_text_for_tts

# Titles and honorifics that NEVER end a sentence, even when followed by a capital letter
HONORIFIC_TITLES = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "gen", "col",
    "capt", "sgt", "lt", "dept", "univ", "st", "vs",
}

# Regex to detect acronyms like U.S., U.K., A.I., e.g., i.e.
ACRONYM_PATTERN = re.compile(r"^(?:[A-Za-z]\.){2,}$")

# Abbreviations that can end a sentence IF followed by an uppercase letter
TERMINAL_ABBREVIATIONS = {
    "am", "pm", "etc", "inc", "ltd", "corp", "approx", "est",
}

# Common conversational stall / hold phrases used during interruptions
STALL_PHRASES = {
    "wait", "wait a second", "wait a minute", "wait a moment",
    "hold on", "hang on", "one second", "one moment",
    "just a second", "just a moment", "stop", "pause",
    "give me a second", "give me a minute", "shh",
}


def is_stall_phrase(text: str) -> bool:
    """Detect if a user utterance is a short hold/pause request rather than a query.
    
    Examples:
        - "Wait." -> True (user wants the agent to pause)
        - "Hold on please." -> True
        - "Wait, can we move it to Monday?" -> False (user asked a substantive question)
    """
    words = re.findall(r"[\w']+", text.lower())
    # Strip only conversational framing. A follow-up question must survive.
    phrase = " ".join(words)
    phrase = re.sub(r"^(?:(?:yeah|yes|ok|okay|but|please) )+", "", phrase)
    phrase = phrase.removesuffix(" please")
    return phrase in STALL_PHRASES or phrase in {
        "wait wait stop", "wait wait", "stop stop", "stop talking",
        "hold on a second", "hold on a minute", "hang on a second",
    }


def truncate_sentence_to_duration(
    sentence: str,
    samples_played: int,
    total_samples: int,
    interrupted_tag: str = "— [interrupted]",
) -> str:
    """Map played audio samples to words actually vocalized before interruption.

    Args:
        sentence: The text of the sentence chunk that was playing.
        samples_played: Audio samples delivered to hardware before abort.
        total_samples: Total audio samples synthesized for this sentence.
        interrupted_tag: Marker appended to the truncated text to inform LLM context.

    Returns:
        The vocalized portion of the sentence, or empty string if aborted before speaking.
    """
    clean_sent = sentence.strip()
    if not clean_sent or total_samples <= 0 or samples_played <= 0:
        return ""
    if samples_played >= total_samples:
        return clean_sent

    fraction = min(1.0, max(0.0, samples_played / total_samples))
    words = clean_sent.split()
    if not words:
        return ""

    num_words = max(1, round(fraction * len(words)))
    vocalized_words = words[:num_words]
    truncated_text = " ".join(vocalized_words)

    # Clean trailing punctuation before adding interruption dash
    truncated_text = re.sub(r"[,;:\.\?!]+$", "", truncated_text)
    return f"{truncated_text}{interrupted_tag}"


def is_sentence_boundary(word_with_dot: str, following_char: str, is_final: bool) -> bool:
    """Determine whether a period at the end of word_with_dot is a true sentence boundary."""
    if is_final and not following_char:
        return True

    clean = word_with_dot.lower().replace(".", "")

    # 1. Honorific titles are never sentence boundaries
    if clean in HONORIFIC_TITLES:
        return False

    # 2. Single-letter initials (like "J. Smith" or "W. Bush") are not sentence boundaries
    if len(clean) == 1 and clean.isalpha():
        return False

    # 3. Numbers with decimals (e.g. 3.14, $5.50)
    if re.match(r"^\$?\d+(?:\.\d+)?$", word_with_dot):
        return False

    # 4. Acronyms (e.g. U.S., e.g.) or abbreviations like etc., pm, am:
    if ACRONYM_PATTERN.match(word_with_dot) or clean in TERMINAL_ABBREVIATIONS:
        return following_char.isupper() if following_char else is_final

    # 5. Standard word ending in period
    if following_char:
        return following_char.isupper() or following_char in "\"'\n("

    return is_final


class TextChunker:
    """Accumulates streaming tokens and yields speakable phrases and sentences."""

    def __init__(
        self,
        min_words_clause: int = 10,
        max_words_force_split: int = 22,
        sanitize: bool = True,
        enable_phrase_streaming: bool = False,
        first_chunk_min_words: int = 3,
        first_chunk_max_words: int = 5,
    ) -> None:
        self.min_words_clause = min_words_clause
        self.max_words_force_split = max_words_force_split
        self.sanitize = sanitize
        self.enable_phrase_streaming = enable_phrase_streaming
        self.first_chunk_min_words = first_chunk_min_words
        self.first_chunk_max_words = first_chunk_max_words
        self.buffer: str = ""
        self.is_first_chunk: bool = True

    def reset(self) -> None:
        """Clear the internal accumulator."""
        self.buffer = ""
        self.is_first_chunk = True

    def add_token(self, token: str) -> list[str]:
        """Add a streaming token to the accumulator and return any completed chunks."""
        self.buffer += token
        return self._extract_chunks(is_final=False)

    def flush(self) -> list[str]:
        """Flush any remaining text in the buffer as the final chunk upon stream completion."""
        chunks = self._extract_chunks(is_final=True)
        remainder = self.buffer.strip()
        if remainder:
            cleaned = sanitize_text_for_tts(remainder) if self.sanitize else remainder
            if cleaned:
                chunks.append(cleaned)
            self.buffer = ""
        return chunks

    def _extract_chunks(self, is_final: bool) -> list[str]:
        chunks: list[str] = []
        while True:
            split_idx = self._find_split_point(self.buffer, is_final=is_final)
            if split_idx is None:
                break
            raw_chunk = self.buffer[:split_idx].strip()
            self.buffer = self.buffer[split_idx:].lstrip()

            cleaned = sanitize_text_for_tts(raw_chunk) if self.sanitize else raw_chunk
            if cleaned:
                chunks.append(cleaned)
                self.is_first_chunk = False
        return chunks

    def _find_split_point(self, text: str, is_final: bool) -> int | None:
        """Find the earliest safe split boundary in the given text buffer."""
        if not text.strip():
            return None

        # Rule 1: Explicit newlines always mark phrase/paragraph boundaries
        nl_pos = text.find("\n")
        if nl_pos != -1:
            return nl_pos + 1

        # Rule 2: Terminal punctuation (. ? !)
        for match in re.finditer(r"([.?!])(\s*|$)", text):
            punc = match.group(1)
            pos = match.end(1)
            after = text[pos:].lstrip()
            following_char = after[0] if after else ""

            # If there is no following character and the stream is not finished,
            # wait for the next token to ensure we don't prematurely split an abbreviation.
            if not following_char and not is_final:
                continue

            # '?' and '!' are unambiguous sentence boundaries
            if punc in ("?", "!"):
                return pos

            # For '.', inspect the preceding word
            prefix = text[:pos]
            last_word = prefix.split()[-1] if prefix.split() else ""
            if is_sentence_boundary(last_word, following_char, is_final):
                return pos

        # Rule 2B: First-chunk phrase streaming (early 3-5 word clause dispatch for TTFA reduction)
        if self.enable_phrase_streaming and self.is_first_chunk:
            # Check early clause break: comma, semicolon, colon, em-dash
            match_clause = re.search(r"([,;:\u2014]|\s-\s)(\s*|$)", text)
            if match_clause:
                pos = match_clause.end(1)
                prefix_words = text[:pos].split()
                if len(prefix_words) >= 1:
                    after = text[pos:].lstrip()
                    if after or is_final:
                        return pos

            # Check word count threshold (3 to 5 words) on word boundary
            words = text.split()
            if len(words) >= self.first_chunk_max_words:
                target_count = min(self.first_chunk_max_words, max(self.first_chunk_min_words, 4))
                target_words = words[:target_count]
                pattern = r"^\s*" + r"\s+".join(re.escape(w) for w in target_words)
                m = re.match(pattern, text)
                if m:
                    pos = m.end()
                    after = text[pos:]
                    if after.startswith(" ") or after.startswith("\t") or is_final or len(words) > target_count:
                        return pos

        # Rule 3: Secondary clause boundaries for long sentences (comma, semicolon, colon, dash)
        words = text.split()
        if len(words) >= self.min_words_clause:
            for match in re.finditer(r"([,;:\u2014]|\s-\s)(\s*|$)", text):
                pos = match.end(1)
                clause_words = text[:pos].split()
                # Ensure the preceding clause has enough substantive words (>= 6 words)
                if len(clause_words) >= 6:
                    after = text[pos:].lstrip()
                    if after or is_final:
                        return pos

        # Rule 4: Run-on safety split if sentence exceeds max_words_force_split without punctuation
        if len(words) >= self.max_words_force_split:
            target_words = words[:self.min_words_clause]
            pattern = r"^\s*" + r"\s+".join(re.escape(w) for w in target_words)
            m = re.match(pattern, text)
            if m:
                return m.end()

        return None


def run_self_tests() -> None:
    """Run thorough unit tests validating chunking, abbreviations, numbers, and fallbacks."""
    print("--- Running TextChunker Unit Tests ---")
    chunker = TextChunker()

    # Test 1: Standard multi-sentence input
    s1 = "Water boils at 100 degrees Celsius. Steam expands rapidly! Does that make sense?"
    chunks = []
    for char in s1:
        chunks.extend(chunker.add_token(char))
    chunks.extend(chunker.flush())
    assert len(chunks) == 3, f"Test 1 failed: expected 3 chunks, got {len(chunks)}: {chunks}"
    assert chunks[0] == "Water boils at 100 degrees Celsius."
    assert chunks[1] == "Steam expands rapidly!"
    assert chunks[2] == "Does that make sense?"
    print("  [Pass 1/8] Standard multi-sentence splitting (. ? !)")

    # Test 2: Titles and honorifics (Dr., Mr., Prof.)
    chunker.reset()
    s2 = "Dr. Smith and Mr. Jones met Prof. Higgins at the clinic."
    chunks = []
    for tok in s2.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) == 1, f"Test 2 failed: expected 1 chunk, got {len(chunks)}: {chunks}"
    assert "Dr. Smith" in chunks[0]
    print("  [Pass 2/8] Honorific titles preserved without premature splitting (Dr., Mr., Prof.)")

    # Test 3: Acronyms and decimals (U.S., 3.14, $10.50)
    chunker.reset()
    s3 = "The U.S. rocket cost $3.14 million. The launch succeeded."
    chunks = []
    for tok in s3.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) == 2, f"Test 3 failed: expected 2 chunks, got {len(chunks)}: {chunks}"
    assert chunks[0] == "The U.S. rocket cost $3.14 million."
    assert chunks[1] == "The launch succeeded."
    print("  [Pass 3/8] Acronyms and decimal numbers handled correctly (U.S., $3.14)")

    # Test 4: Terminal abbreviations followed by uppercase (PM., etc.)
    chunker.reset()
    s4 = "The train arrives at 4 PM. We will depart immediately."
    chunks = []
    for tok in s4.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) == 2, f"Test 4 failed: expected 2 chunks, got {len(chunks)}: {chunks}"
    assert chunks[0] == "The train arrives at 4 PM."
    assert chunks[1] == "We will depart immediately."
    print("  [Pass 4/8] Terminal abbreviations (PM., etc.) split when ending a sentence")

    # Test 5: Clause fallback on long sentences with commas
    chunker.reset()
    s5 = (
        "Speech recognition converts audio into text, "
        "while speech synthesis converts text back into spoken sound, "
        "enabling voice assistants to communicate naturally."
    )
    chunks = []
    for tok in s5.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) >= 2, f"Test 5 failed: expected >= 2 chunks, got {len(chunks)}: {chunks}"
    print(f"  [Pass 5/8] Long sentence clause fallback ({len(chunks)} clauses yielded)")

    # Test 6: Run-on sentence without any punctuation
    chunker.reset()
    s6 = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four"
    chunks = []
    for tok in s6.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) >= 2, f"Test 6 failed: expected force split, got {len(chunks)}: {chunks}"
    print(f"  [Pass 6/8] Run-on sentence force-split safety ({len(chunks)} chunks yielded)")

    # Test 7: Sanitization (emojis and markdown stripped)
    chunker.reset()
    s7 = "Hello **world**! 😊 How are you?"
    chunks = []
    for tok in s7.split(" "):
        chunks.extend(chunker.add_token(tok + " "))
    chunks.extend(chunker.flush())
    assert len(chunks) == 2
    assert "😊" not in chunks[0]
    assert "**" not in chunks[0]
    assert chunks[0] == "Hello world!"
    print("  [Pass 7/8] Integrated text sanitization (emojis and markdown removed)")

    # Test 8: Partial buffer flush and clean reset
    chunker.reset()
    chunker.add_token("An unfinished sentence without dot")
    assert len(chunker.buffer) > 0
    flushed = chunker.flush()
    assert len(flushed) == 1
    assert flushed[0] == "An unfinished sentence without dot"
    assert len(chunker.buffer) == 0
    chunker.reset()
    assert len(chunker.buffer) == 0
    print("  [Pass 8/10] Partial buffer flush and clean reset verified")

    # Test 9: Sample-accurate sentence truncation for partial context preservation
    test_sent = "Your appointment is currently scheduled for Friday at three PM."
    t_full = truncate_sentence_to_duration(test_sent, 44100, 44100)
    assert t_full == test_sent, f"Expected full sentence, got {t_full}"
    t_zero = truncate_sentence_to_duration(test_sent, 0, 44100)
    assert t_zero == "", f"Expected empty on 0 samples, got {t_zero}"
    t_half = truncate_sentence_to_duration(test_sent, 22050, 44100)
    assert "scheduled— [interrupted]" in t_half or "Friday— [interrupted]" in t_half, f"Got: {t_half}"
    print(f"  [Pass 9/10] Sample-accurate sentence truncation verified (Half: \"{t_half}\")")

    # Test 10: Stall phrase detection vs full query discrimination
    assert is_stall_phrase("Wait.") is True
    assert is_stall_phrase("Hold on please.") is True
    assert is_stall_phrase("Wait wait stop!") is True
    assert is_stall_phrase("Wait, can we move it to Monday?") is False
    assert is_stall_phrase("What time is the flight?") is False
    print("  [Pass 10/11] Stall phrase detection vs substantive query discrimination verified")

    # Test 11: Phrase-level streaming (3-5 word early dispatch)
    phrase_chunker = TextChunker(enable_phrase_streaming=True)
    s11 = "Planes fly using wings that generate lift from air movement. Engines provide thrust."
    p_chunks = []
    for tok in s11.split(" "):
        p_chunks.extend(phrase_chunker.add_token(tok + " "))
    p_chunks.extend(phrase_chunker.flush())
    assert len(p_chunks) >= 2, f"Expected phrase chunks, got {p_chunks}"
    assert len(p_chunks[0].split()) <= 5, f"Expected first phrase <= 5 words, got {p_chunks[0]}"
    print(f"  [Pass 11/11] Phrase-level streaming verified (First phrase: \"{p_chunks[0]}\", {len(p_chunks[0].split())} words)")

    print("\n--- All 11 TextChunker Unit Tests Passed Successfully! ---")


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Text Chunker for TTS Pipelining.")
    parser.add_argument("--test", action="store_true", help="Run comprehensive unit tests.")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return

    # Interactive simulation from stdin
    print("Enter text to simulate streaming chunk extraction (Ctrl+D to finish):")
    chunker = TextChunker()
    try:
        for line in sys.stdin:
            for word in line.split(" "):
                chunks = chunker.add_token(word + " ")
                for c in chunks:
                    print(f"  -> [Chunk]: \"{c}\"")
        for c in chunker.flush():
            print(f"  -> [Final Chunk]: \"{c}\"")
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
