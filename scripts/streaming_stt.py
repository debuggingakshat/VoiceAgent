# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Streaming and rolling chunked Speech-to-Text (STT) engine for low-latency conversational interaction.

Optimization 2 of Stage 16:
- Feeds sliding audio frames (32 ms @ 16 kHz) into an internal accumulator during active speech.
- Periodically dispatches progressive in-flight transcription every `chunk_step_sec` (e.g. 500 ms) in a background worker thread.
- Emits real-time partial transcripts as the user speaks.
- Triggers eager pause pre-dispatch upon VAD speech pause onset, overlapping Whisper inference with the VAD silence countdown.
- Reuses completed recognition at the endpoint. Outstanding work may still add latency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from typing import Callable
import wave

import numpy as np

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from transcribe_audio import (
    DEFAULT_SERVER_URL,
    transcribe,
)


class StreamingSTT:
    """Manages asynchronous progressive rolling-window STT during speech capture."""

    def __init__(
        self,
        chunk_step_sec: float = 0.5,
        server_url: str = DEFAULT_SERVER_URL,
        on_partial_transcript: Callable[[str], None] | None = None,
    ) -> None:
        self.chunk_step_sec = chunk_step_sec
        self.server_url = server_url
        self.on_partial_transcript = on_partial_transcript

        self.buffer: list[np.ndarray] = []
        self.total_samples: int = 0
        self.last_dispatched_samples: int = 0
        self.samples_completed: int = 0

        self.latest_transcript: str = ""
        self.partials: list[tuple[float, str]] = []

        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)

        self.pending_audio: np.ndarray | None = None
        self.pending_sample_count: int = 0
        self._generation = 0
        self._failed = False
        self.running: bool = True

        self.worker_thread = threading.Thread(
            target=self._worker_loop,
            name="StreamingSTTWorker",
            daemon=True,
        )
        self.worker_thread.start()

    def _worker_loop(self) -> None:
        """Background worker thread continuously processing queued audio slices."""
        while self.running:
            with self.cv:
                while self.running and self.pending_audio is None:
                    self.cv.wait(timeout=0.08)
                if not self.running:
                    break

                generation = self._generation
                audio_to_transcribe = self.pending_audio
                sample_count = self.pending_sample_count
                self.pending_audio = None

            if audio_to_transcribe is None:
                continue

            # Execute transcription via resident loopback outside the lock
            try:
                text, _, _ = transcribe(
                    audio_to_transcribe,
                    server_url=self.server_url,
                    speech_confirmed=True,
                    allow_cli_fallback=False,
                )
            except Exception:
                with self.cv:
                    if not self.running or generation != self._generation:
                        continue
                # If server fails, try with CLI fallback
                try:
                    text, _, _ = transcribe(
                        audio_to_transcribe,
                        server_url=self.server_url,
                        speech_confirmed=True,
                        allow_cli_fallback=True,
                    )
                except Exception:
                    # A failed slice must not kill the only worker or publish an older partial.
                    with self.cv:
                        if self.running and generation == self._generation:
                            self.samples_completed = sample_count
                            self.latest_transcript = ""
                            self._failed = True
                            self.cv.notify_all()
                    continue

            with self.cv:
                if not self.running or generation != self._generation:
                    continue
                self._failed = False
                self.latest_transcript = text
                sec = sample_count / 16000.0
                self.partials.append((sec, text))
                if sample_count > self.samples_completed:
                    self.samples_completed = sample_count
                self.cv.notify_all()

            if self.on_partial_transcript and text:
                try:
                    self.on_partial_transcript(text)
                except Exception:
                    pass

    def feed_frame(self, frame: np.ndarray) -> None:
        """Feed one 512-sample (32 ms) audio frame into the accumulator."""
        flat = frame.flatten().astype(np.float32)
        with self.cv:
            if not self.running:
                return
            self.buffer.append(flat)
            self.total_samples += len(flat)

            # Check if rolling step threshold is reached
            step_samples = int(self.chunk_step_sec * 16000)
            if self.total_samples - self.last_dispatched_samples >= step_samples:
                self._dispatch_locked()

    def trigger_pause(self) -> None:
        """Trigger an eager pre-dispatch when VAD detects initial pause."""
        with self.cv:
            if self.running and self.samples_completed < self.total_samples:
                self._dispatch_locked()

    def _dispatch_locked(self) -> None:
        """Queue the accumulated audio for background worker execution."""
        if not self.buffer or self.last_dispatched_samples >= self.total_samples:
            return
        self.pending_audio = np.concatenate(self.buffer)
        self.pending_sample_count = self.total_samples
        self.last_dispatched_samples = self.total_samples
        self.cv.notify_all()

    def get_partial_transcript(self) -> str:
        """Return the latest available partial transcript."""
        with self.cv:
            return self.latest_transcript

    def finalize(self, timeout_sec: float = 3.0) -> tuple[str, float]:
        """Return an empty string if the full turn did not finish."""
        text, elapsed = self.finalize_checked(timeout_sec)
        return text or "", elapsed

    def finalize_checked(self, timeout_sec: float = 3.0) -> tuple[str | None, float]:
        """None means incomplete, distinct from a successful silence decision."""
        t0 = time.perf_counter()
        with self.cv:
            generation = self._generation
            # If the complete speech buffer has not been dispatched yet, dispatch it now
            if self.running and self.samples_completed < self.total_samples:
                if self.pending_audio is None or self.pending_sample_count < self.total_samples:
                    self._dispatch_locked()

                # Block until worker completes up to total_samples or timeout occurs
                deadline = time.perf_counter() + timeout_sec
                while (self.running and generation == self._generation
                       and self.samples_completed < self.total_samples and time.perf_counter() < deadline):
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self.cv.wait(timeout=min(0.05, remaining))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if (not self.running or generation != self._generation or self._failed
                    or self.samples_completed < self.total_samples):
                return None, elapsed_ms
            return self.latest_transcript, elapsed_ms

    def reset(self) -> None:
        """Reset internal buffers for a new conversational turn."""
        with self.cv:
            self._generation += 1
            self._failed = False
            self.cv.notify_all()
            self.buffer.clear()
            self.total_samples = 0
            self.last_dispatched_samples = 0
            self.samples_completed = 0
            self.latest_transcript = ""
            self.partials.clear()
            self.pending_audio = None
            self.pending_sample_count = 0

    def close(self) -> None:
        """Terminate worker thread and clean up resources."""
        with self.cv:
            self.running = False
            self.cv.notify_all()
        self.reset()
        if self.worker_thread is not threading.current_thread() and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)


def run_unit_tests() -> bool:
    """Run verification unit tests for StreamingSTT."""
    print("Running StreamingSTT unit tests...")

    test_wav = "recordings/benchmark/prompt_01_01_hello.wav"
    try:
        with wave.open(test_wav, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception as e:
        print(f"Skipping test: could not load {test_wav} ({e})")
        return False

    stt = StreamingSTT(chunk_step_sec=0.4)

    # 1. Feed frames progressively
    for i in range(0, len(samples), 512):
        chunk = samples[i : i + 512]
        stt.feed_frame(chunk)
        time.sleep(0.01)

    # 2. Trigger pause pre-dispatch
    stt.trigger_pause()

    # 3. Simulate short silence countdown (e.g. 300 ms)
    time.sleep(0.3)

    # 4. Finalize
    text, lat_ms = stt.finalize()
    stt.close()

    print(f"  Test 1: Finalized in {lat_ms:.2f} ms with text: \"{text}\"")
    assert len(text) > 0, "Expected non-empty transcript"
    assert lat_ms < 150.0, f"Expected finalize latency < 150ms, got {lat_ms:.2f} ms"
    print("  All StreamingSTT unit tests passed successfully!\n")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Streaming STT engine.")
    parser.add_argument("--test", action="store_true", help="Run self-tests.")
    args = parser.parse_args()

    if args.test:
        success = run_unit_tests()
        sys.exit(0 if success else 1)
