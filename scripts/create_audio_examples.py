# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Create private examples of clipping and incorrect sample-rate metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from play_audio import load_pcm16_wav
from record_audio import save_wav


CLIPPING_GAIN = 8.0
WRONG_SAMPLE_RATE = 16_000


def create_examples(source_path: Path, output_directory: Path) -> None:
    """Create derived examples without modifying the source recording."""
    samples, source_rate = load_pcm16_wav(source_path)
    output_directory.mkdir(parents=True, exist_ok=True)

    amplified = samples * CLIPPING_GAIN
    clipped_fraction = float(np.mean(np.abs(amplified) > 1.0))
    clipped_path = output_directory / f"{source_path.stem}_clipped.wav"
    save_wav(clipped_path, amplified, source_rate)

    wrong_rate_path = output_directory / f"{source_path.stem}_wrong_rate.wav"
    save_wav(wrong_rate_path, samples, WRONG_SAMPLE_RATE)

    source_duration = len(samples) / source_rate
    wrong_duration = len(samples) / WRONG_SAMPLE_RATE

    print(f"Source unchanged: {source_path}")
    print(f"Clipped example: {clipped_path}")
    print(f"Applied gain: {CLIPPING_GAIN:g}x")
    print(f"Samples exceeding full scale before clipping: {clipped_fraction:.2%}")
    print(f"Wrong-rate example: {wrong_rate_path}")
    print(f"Sample data: unchanged ({len(samples)} frames)")
    print(f"Source timing: {source_rate} Hz -> {source_duration:.3f} seconds")
    print(
        f"Incorrect timing: {WRONG_SAMPLE_RATE} Hz -> {wrong_duration:.3f} seconds"
    )
    print("No audio was played.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create private clipping and wrong-rate WAV examples."
    )
    parser.add_argument("source", type=Path, help="source PCM 16-bit WAV file")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("recordings/derived"),
        help="ignored destination directory (default: recordings/derived)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_examples(args.source, args.output_directory)


if __name__ == "__main__":
    main()
