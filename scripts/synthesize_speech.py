# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Synthesize speech locally from text using Piper and play or save the audio."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import time
from typing import Any
import wave

import numpy as np
import sounddevice as sd
from piper.voice import PiperVoice


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models/piper/en_US-lessac-medium.onnx"


def sanitize_text_for_tts(text: str) -> str:
    """Strip emojis, internal UI tags, markdown formatting, and redundant whitespace before TTS synthesis."""
    # Remove emojis and miscellaneous pictographs/symbols
    emoji_pattern = re.compile(
        r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\ufe00-\ufe0f]|[\u200d]"
    )
    cleaned = emoji_pattern.sub("", text)
    # Strip internal interruption markers so Piper never speaks UI tags aloud
    cleaned = re.sub(r"\s*—?\s*\[interrupted(?:\s+before\s+speaking)?\]", "", cleaned, flags=re.IGNORECASE)
    # Strip markdown symbols (*, _, ~, #, `)
    cleaned = re.sub(r"[*_~#`]", "", cleaned)
    # Collapse multiple whitespace and newlines into single spaces
    return re.sub(r"\s+", " ", cleaned).strip()


def save_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> None:
    """Save raw 16-bit PCM bytes to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)  # 16-bit = 2 bytes
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)


def synthesize_and_play(
    voice: PiperVoice,
    text: str,
    output_path: Path | None = None,
    play_audio: bool = True,
) -> dict[str, Any]:
    """Synthesize text into speech chunks, optionally play and save, and return timing metrics."""
    cleaned_text = sanitize_text_for_tts(text)
    if not cleaned_text:
        print("Empty text provided (or text contained only emojis); skipping synthesis.")
        return {}

    t_synth_start = time.perf_counter()
    chunks = []
    first_chunk_time: float | None = None

    for chunk in voice.synthesize(cleaned_text):
        if first_chunk_time is None:
            first_chunk_time = (time.perf_counter() - t_synth_start) * 1000.0
        chunks.append(chunk)

    t_synth_end = time.perf_counter()
    total_synth_ms = (t_synth_end - t_synth_start) * 1000.0

    if not chunks:
        print("No audio chunks produced.")
        return {}

    # Concatenate all chunks for playback / saving
    combined_float = np.concatenate([c.audio_float_array for c in chunks])
    combined_int16 = np.concatenate([c.audio_int16_array for c in chunks])
    sample_rate = voice.config.sample_rate
    audio_duration_sec = len(combined_float) / sample_rate
    rtf = (total_synth_ms / 1000.0) / audio_duration_sec if audio_duration_sec > 0 else 0.0

    print(f"\n--- Synthesis Result ---")
    print(f"Text: \"{cleaned_text}\"")
    print(f"Chunks produced: {len(chunks)}")
    print(f"Audio duration: {audio_duration_sec:.2f} s ({len(combined_float)} frames @ {sample_rate} Hz mono)")
    print(f"Time to first audio chunk (TTFA): {first_chunk_time:.2f} ms")
    print(f"Total synthesis duration: {total_synth_ms:.2f} ms")
    print(f"Real-Time Factor (RTF): {rtf:.3f} ({(1.0 / rtf):.1f}x real-time speed)" if rtf > 0 else "RTF: N/A")

    if output_path is not None:
        save_pcm16_wav(output_path, combined_int16.tobytes(), sample_rate, channels=1)
        print(f"Saved audio: {output_path}")

    t_play_start: float | None = None
    t_play_end: float | None = None
    if play_audio:
        print("Playing audio through default output...")
        t_play_start = time.perf_counter()
        sd.play(combined_float, sample_rate)
        sd.wait()
        t_play_end = time.perf_counter()
        play_ms = (t_play_end - t_play_start) * 1000.0
        print(f"Playback finished in {play_ms:.2f} ms.")

    t_first_chunk = t_synth_start + ((first_chunk_time or total_synth_ms) / 1000.0)

    return {
        "ttfa_ms": first_chunk_time or total_synth_ms,
        "total_synth_ms": total_synth_ms,
        "audio_duration_sec": audio_duration_sec,
        "rtf": rtf,
        "t_synth_start": t_synth_start,
        "t_first_chunk": t_first_chunk,
        "t_synth_end": t_synth_end,
        "t_play_start": t_play_start,
        "t_play_end": t_play_end,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize text to speech locally using Piper."
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="text sentence to synthesize into speech",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"path to Piper ONNX voice model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional WAV path to save the synthesized audio",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="disable audio playback through speakers/headphones",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="keep voice loaded in RAM and synthesize multiple typed sentences",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model.is_file():
        raise SystemExit(
            f"Voice model file not found: {args.model}\n"
            f"Run the model download command first: "
            f"curl -L -o {args.model} ... and {args.model}.json ..."
        )

    print(f"Loading voice model: {args.model}...")
    t0 = time.perf_counter()
    try:
        voice = PiperVoice.load(str(args.model))
    except Exception as error:
        raise SystemExit(f"Failed to load Piper voice model: {error}") from error
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Voice model loaded in {load_ms:.2f} ms (Sample rate: {voice.config.sample_rate} Hz).")

    play_audio = not args.no_play

    if args.interactive:
        print("\nInteractive TTS started. Type a sentence to hear it spoken. Type /exit to quit.")
        turn = 0
        while True:
            try:
                user_text = input("\nText to speak: ").strip()
            except EOFError:
                print("\nExiting interactive TTS.")
                break

            if not user_text:
                continue
            if user_text == "/exit":
                print("Exiting interactive TTS.")
                break

            turn += 1
            out = Path(f"recordings/derived/tts_interactive_{turn}.wav") if args.output else None
            synthesize_and_play(voice, user_text, output_path=out, play_audio=play_audio)
        return

    if not args.text:
        raise SystemExit("Provide text to synthesize or pass --interactive.")

    synthesize_and_play(voice, args.text, output_path=args.output, play_audio=play_audio)


if __name__ == "__main__":
    main()
