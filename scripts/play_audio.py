# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inspect or play a mono/stereo PCM 16-bit WAV file."""

from __future__ import annotations

import argparse
from pathlib import Path
import wave

import numpy as np
import sounddevice as sd


def load_pcm16_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a PCM 16-bit WAV file as normalized float32 samples."""
    if not path.is_file():
        raise FileNotFoundError(f"Recording does not exist: {path}")

    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()
        raw_audio = wav_file.readframes(frame_count)

    if sample_width != 2 or compression != "NONE":
        raise ValueError("Expected an uncompressed PCM 16-bit WAV file.")
    if channels not in (1, 2):
        raise ValueError(f"Expected mono or stereo audio, received {channels} channels.")

    pcm16 = np.frombuffer(raw_audio, dtype="<i2")
    samples = pcm16.astype(np.float32).reshape(-1, channels) / 32768.0
    return samples, sample_rate


def describe(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Print the properties needed to validate playback input."""
    duration = len(samples) / sample_rate
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    print(f"File: {path}")
    print(f"Format: {sample_rate} Hz, {samples.shape[1]} channel(s), PCM 16-bit WAV")
    print(f"Duration: {duration:.3f} seconds")
    print(f"Peak amplitude: {peak:.4f}")
    print(f"RMS amplitude: {rms:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect or play a PCM 16-bit WAV file.")
    parser.add_argument("path", type=Path, help="path to the private WAV recording")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="validate and describe the file without playing audio",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples, sample_rate = load_pcm16_wav(args.path)
    describe(args.path, samples, sample_rate)

    if args.inspect_only:
        print("Inspection complete. No audio was played.")
        return

    output_device = sd.query_devices(kind="output")
    sd.check_output_settings(
        device=None,
        channels=samples.shape[1],
        dtype="float32",
        samplerate=sample_rate,
    )
    print(f"Output device: {output_device['name']}")
    print("Playing now...")
    sd.play(samples, sample_rate, blocking=True)
    print("Playback complete.")


if __name__ == "__main__":
    main()
