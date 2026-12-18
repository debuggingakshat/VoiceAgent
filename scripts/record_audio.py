# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Record a short mono WAV file from a selected or default microphone."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import wave

import numpy as np
import sounddevice as sd


DEFAULT_DURATION_SECONDS = 5.0
RECORDINGS_DIRECTORY = Path("recordings/raw")


def default_output_path() -> Path:
    """Return a timestamped path so an earlier recording is not overwritten."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RECORDINGS_DIRECTORY / f"recording_{timestamp}.wav"


def float32_to_pcm16(samples: np.ndarray) -> np.ndarray:
    """Convert normalized float samples to little-endian signed 16-bit PCM."""
    clipped = np.clip(samples, -1.0, 1.0)
    return np.rint(clipped * 32767).astype("<i2")


def save_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Save mono signed 16-bit PCM samples in a WAV container."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing recording: {path}")

    pcm16 = float32_to_pcm16(samples)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def resolve_input_device(selector: str | None) -> tuple[int | None, dict]:
    """Resolve an optional index or case-insensitive name to an input device."""
    if selector is None:
        return None, dict(sd.query_devices(kind="input"))

    devices = sd.query_devices()
    if selector.isdecimal():
        index = int(selector)
        if index >= len(devices) or devices[index]["max_input_channels"] < 1:
            raise ValueError(f"Device index {index} is not a valid input device.")
        return index, dict(devices[index])

    normalized_selector = selector.casefold()
    matches = [
        (index, dict(device))
        for index, device in enumerate(devices)
        if device["max_input_channels"] > 0
        and normalized_selector in device["name"].casefold()
    ]
    if not matches:
        raise ValueError(f"No input device matched {selector!r}.")
    if len(matches) > 1:
        names = ", ".join(f"{index}: {device['name']}" for index, device in matches)
        raise ValueError(f"Input device name is ambiguous; matches: {names}")
    return matches[0]


def record(
    duration_seconds: float,
    output_path: Path,
    input_device: str | None = None,
) -> None:
    """Capture audio from the selected/default input and save it as WAV."""
    if duration_seconds <= 0:
        raise ValueError("Recording duration must be greater than zero.")

    device_index, device = resolve_input_device(input_device)
    sample_rate = int(round(device["default_samplerate"]))
    frame_count = round(sample_rate * duration_seconds)

    sd.check_input_settings(
        device=device_index,
        channels=1,
        dtype="float32",
        samplerate=sample_rate,
    )

    print(f"Input device: {device['name']}")
    print(f"Format: {sample_rate} Hz, mono, float32")
    print(f"Recording now for {duration_seconds:g} seconds. Please speak...")
    samples = sd.rec(
        frame_count,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocking=True,
        device=device_index,
    )
    print("Recording complete.")

    save_wav(output_path, samples, sample_rate)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0

    print(f"Saved privately: {output_path}")
    print(f"Captured shape: {samples.shape}")
    print(f"Peak amplitude: {peak:.4f}")
    print(f"RMS amplitude: {rms:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record five seconds of mono audio from a selected/default microphone."
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="input device index or unique name fragment (default: macOS default input)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION_SECONDS,
        help="recording duration in seconds (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="private WAV path (default: timestamped file under recordings/raw)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record(
        args.duration,
        args.output or default_output_path(),
        input_device=args.input_device,
    )


if __name__ == "__main__":
    main()
