# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Create a properly resampled PCM 16-bit WAV copy for speech processing."""

from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from play_audio import load_pcm16_wav
from record_audio import save_wav


DEFAULT_TARGET_RATE = 16_000
PROCESSED_DIRECTORY = Path("recordings/processed")


def default_output_path(source_path: Path, target_rate: int) -> Path:
    """Build an ignored output path that identifies the target sample rate."""
    return PROCESSED_DIRECTORY / f"{source_path.stem}_{target_rate}hz.wav"


def resample_audio(
    source_path: Path,
    output_path: Path,
    target_rate: int,
) -> None:
    """Resample a PCM WAV along its time axis and save a separate copy."""
    if target_rate <= 0:
        raise ValueError("Target sample rate must be greater than zero.")

    samples, source_rate = load_pcm16_wav(source_path)
    common_factor = gcd(source_rate, target_rate)
    up_factor = target_rate // common_factor
    down_factor = source_rate // common_factor

    if source_rate == target_rate:
        resampled = samples.copy()
    else:
        resampled = resample_poly(
            samples,
            up=up_factor,
            down=down_factor,
            axis=0,
        ).astype(np.float32, copy=False)

    expected_frames = round(len(samples) * target_rate / source_rate)
    if len(resampled) != expected_frames:
        raise RuntimeError(
            f"Expected {expected_frames} frames, received {len(resampled)}."
        )

    save_wav(output_path, resampled, target_rate)

    source_duration = len(samples) / source_rate
    output_duration = len(resampled) / target_rate
    peak = float(np.max(np.abs(resampled))) if resampled.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(resampled)))) if resampled.size else 0.0

    print(f"Source unchanged: {source_path}")
    print(f"Source format: {source_rate} Hz, {len(samples)} frames")
    print(f"Resampling ratio: up={up_factor}, down={down_factor}")
    print(f"Saved privately: {output_path}")
    print(f"Output format: {target_rate} Hz, {len(resampled)} frames")
    print(f"Source duration: {source_duration:.3f} seconds")
    print(f"Output duration: {output_duration:.3f} seconds")
    print(f"Peak amplitude: {peak:.4f}")
    print(f"RMS amplitude: {rms:.4f}")
    print("No audio was played.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a filtered, resampled PCM 16-bit WAV copy."
    )
    parser.add_argument("source", type=Path, help="source PCM 16-bit WAV file")
    parser.add_argument(
        "--target-rate",
        type=int,
        default=DEFAULT_TARGET_RATE,
        help="target sample rate in Hz (default: 16000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="private output WAV path (default: recordings/processed/<name>_<rate>hz.wav)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or default_output_path(args.source, args.target_rate)
    resample_audio(args.source, output_path, args.target_rate)


if __name__ == "__main__":
    main()
