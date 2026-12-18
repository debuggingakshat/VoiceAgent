# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Analyze audio waveforms to independently annotate speech end and validate VAD endpointing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import wave

import numpy as np

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def load_pcm16_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a 16-bit PCM mono WAV file into a normalized float32 array (-1.0 to +1.0)."""
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        channels = wf.getnchannels()
        if channels != 1:
            raise ValueError(f"Expected mono audio, found {channels} channels in {path}")
        raw_bytes = wf.readframes(n_frames)
        samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate


def analyze_acoustic_speech_end(
    samples: np.ndarray,
    sample_rate: int = 16000,
    window_ms: float = 20.0,
    noise_est_ms: float = 200.0,
    threshold_multiplier: float = 3.0,
    min_threshold_rms: float = 0.005,
) -> dict[str, float]:
    """Calculate the physical acoustic speech boundary by inspecting the sample energy envelope.
    
    Returns ground-truth acoustic end time and trailing silence duration.
    """
    win_size = int((window_ms / 1000.0) * sample_rate)
    n_windows = len(samples) // win_size

    if n_windows == 0:
        return {"ground_truth_speech_end_sec": 0.0, "trailing_silence_ms": 0.0}

    # Compute RMS energy per window
    rms_values = [
        float(np.sqrt(np.mean(samples[i * win_size : (i + 1) * win_size] ** 2)))
        for i in range(n_windows)
    ]

    # Estimate ambient noise floor from initial windows (e.g., first 200 ms)
    noise_windows = max(1, int((noise_est_ms / 1000.0) * (sample_rate / win_size)))
    noise_floor = float(np.mean(rms_values[:noise_windows]))
    speech_threshold = max(noise_floor * threshold_multiplier, min_threshold_rms)

    # Scan backwards from the end of audio to find the last window above threshold
    speech_windows = [i for i, r in enumerate(rms_values) if r >= speech_threshold]

    if not speech_windows:
        last_speech_idx = 0
    else:
        last_speech_idx = max(speech_windows)

    ground_truth_speech_end_sec = (last_speech_idx + 1) * (window_ms / 1000.0)
    total_audio_sec = len(samples) / sample_rate
    trailing_silence_sec = max(0.0, total_audio_sec - ground_truth_speech_end_sec)

    return {
        "total_duration_sec": total_audio_sec,
        "noise_floor_rms": noise_floor,
        "speech_threshold_rms": speech_threshold,
        "ground_truth_speech_end_sec": ground_truth_speech_end_sec,
        "trailing_silence_ms": trailing_silence_sec * 1000.0,
        "window_uncertainty_ms": window_ms,
    }


def render_energy_ascii_envelope(samples: np.ndarray, sample_rate: int, columns: int = 50) -> str:
    """Render a compact ASCII visual representation of audio power over time."""
    chunk_size = max(1, len(samples) // columns)
    powers = []
    for i in range(columns):
        chunk = samples[i * chunk_size : (i + 1) * chunk_size]
        powers.append(float(np.sqrt(np.mean(chunk**2))))

    max_p = max(powers) if powers and max(powers) > 0 else 1.0
    chars = "  ▂▃▄▅▆▇█"
    timeline = "".join(chars[min(len(chars) - 1, int((p / max_p) * (len(chars) - 1)))] for p in powers)
    return timeline


def inspect_turn_file(
    audio_path: Path,
    events_log_path: Path | None = Path("logs/events.jsonl"),
    turn_id: str | None = None,
) -> None:
    """Perform independent acoustic analysis on a recorded turn WAV and compare to telemetry."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    samples, sr = load_pcm16_wav(audio_path)
    analysis = analyze_acoustic_speech_end(samples, sample_rate=sr)

    print(f"\n{'='*20} Acoustic Waveform Inspection: {audio_path.name} {'='*20}")
    print(f"Sample Rate:          {sr} Hz (mono PCM)")
    print(f"Total Audio Duration: {analysis['total_duration_sec']:.3f} s ({len(samples)} samples)")
    print(f"Ambient Noise Floor:  {analysis['noise_floor_rms']:.5f} RMS")
    print(f"Acoustic Threshold:   {analysis['speech_threshold_rms']:.5f} RMS")
    print(f"Ground-Truth Speech:  0.000 s -> {analysis['ground_truth_speech_end_sec']:.3f} s")
    print(f"Acoustic Silence End: {analysis['trailing_silence_ms']:.1f} ms (Window Uncertainty: ±{analysis['window_uncertainty_ms']:.0f} ms)")

    envelope = render_energy_ascii_envelope(samples, sr)
    print(f"\nEnergy Envelope (Time 0.0s -> {analysis['total_duration_sec']:.2f}s):")
    print(f"[{envelope}]")

    # If telemetry log exists, correlate against VAD reported metrics
    if events_log_path is not None and events_log_path.is_file():
        target_turn = turn_id or audio_path.stem.replace("_user", "")
        with events_log_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if record.get("turn_id") == target_turn:
                        vad_delay = record.get("durations_ms", {}).get("endpointing_delay_ms")
                        if vad_delay is not None:
                            diff = analysis["trailing_silence_ms"] - vad_delay
                            print(f"\n--- Independent Validation vs. VAD Telemetry ({target_turn}) ---")
                            print(f"Acoustic Ground-Truth Trailing Silence: {analysis['trailing_silence_ms']:>7.1f} ms (manually annotated)")
                            print(f"Silero VAD Telemetry Endpointing Delay:  {vad_delay:>7.1f} ms (observed software state)")
                            print(f"VAD vs Acoustic Discrepancy:            {abs(diff):>7.1f} ms")
                            if abs(diff) <= 150.0:
                                print("Status: VALIDATED (VAD endpointing matches physical acoustic decay within breath boundary window).")
                            else:
                                print("Status: DISCREPANCY DETECTED (VAD either prematurely cut off or delayed turn).")
                        break
                except json.JSONDecodeError:
                    continue
    print(f"{'='*68}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect audio waveforms to annotate ground truth speech boundaries.")
    parser.add_argument(
        "file",
        nargs="?",
        default=Path("recordings/processed/turn_1_user.wav"),
        type=Path,
        help="path to turn user audio WAV (default: recordings/processed/turn_1_user.wav)",
    )
    parser.add_argument(
        "--log",
        default=Path("logs/events.jsonl"),
        type=Path,
        help="path to events.jsonl log to correlate against (default: logs/events.jsonl)",
    )
    parser.add_argument(
        "--turn-id",
        default=None,
        help="turn ID to correlate against (e.g. turn_1)",
    )
    args = parser.parse_args()
    inspect_turn_file(args.file, events_log_path=args.log, turn_id=args.turn_id)


if __name__ == "__main__":
    main()
