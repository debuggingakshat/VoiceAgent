# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Quiet-room VPIO self-interruption check. No raw mic reference, so no ERLE estimate."""

from __future__ import annotations

import argparse
import time

import numpy as np
import sounddevice as sd

from audio_backend import CoreAudioVPIOBackend
from detect_speech import FRAME_SIZE, SAMPLE_RATE, SileroVAD
from piper_loader import load_piper_voice
from streaming_pipeline import StreamingPipeline
from synthesize_speech import DEFAULT_MODEL_PATH


class ProbeBackend(CoreAudioVPIOBackend):
    written = 0

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        count = super().write_speaker(audio * 0.16, source_rate)
        self.written += count
        return count


class ProbeVAD(SileroVAD):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[tuple[float, float, float]] = []

    def step(self, chunk: np.ndarray) -> float:
        probability = super().step(chunk)
        self.frames.append((time.perf_counter(), probability, float(np.mean(chunk**2))))
        return probability


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Run the live check (default)")
    parser.parse_args()
    devices = [sd.query_devices(kind=k)["name"] for k in ("input", "output")]
    print("Stay quiet during playback. Devices:", devices)
    if not ("MacBook" in devices[0] and "MacBook" in devices[1] and "Speaker" in devices[1]):
        raise SystemExit("Select built-in MacBook microphone and speakers for this acoustic check.")
    pipeline = StreamingPipeline(load_piper_voice(DEFAULT_MODEL_PATH))
    vad = ProbeVAD()
    backend = ProbeBackend()
    with backend:
        time.sleep(0.4)
        backend.clear_capture()
        metrics = pipeline.execute_text_turn(
            "This is an automated acoustic echo test. "
            "The microphone is listening while the assistant speaks through the speakers.",
            vad=vad, audio_backend=backend, keep_backend_open=True,
        )
        pending = backend.playback_queued()
        running = backend.is_running()
    onset = metrics.get("t_playback_onset")
    active = [(p, power) for t, p, power in vad.frames if onset is not None and t >= onset]
    duration = backend.written / backend.playback_rate
    coverage = len(active) * FRAME_SIZE / SAMPLE_RATE
    print(f"Submitted {duration:.2f}s, monitored {coverage:.2f}s, pending {pending} samples")
    if (not running or duration < 1 or coverage < duration * 0.9 or not active
            or not np.isfinite(active).all() or not any(power for _, power in active)
            or metrics.get("mic_monitor_error")):
        raise SystemExit("Inconclusive playback or microphone coverage. Check the audio route.")
    print(f"Mic RMS {np.sqrt(np.mean([power for _, power in active])):.6f}, "
          f"peak speech probability {max(p for p, _ in active):.4f}")
    print({key: metrics.get(key) for key in ("playback_state", "ducked", "interrupted")})
    if pending or metrics["playback_state"] != "COMPLETED" or metrics["ducked"] or metrics["interrupted"]:
        raise SystemExit("Unexpected playback outcome. Check room noise and repeat in silence.")
    print("No ducking or interruption detected. Confirm that playback was audible.")


if __name__ == "__main__":
    main()
