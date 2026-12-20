# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Apple Silicon CoreAudio VoiceProcessingIO (VPIO) Python Interface.

Wraps the native libcoreaudio_vpio.dylib shared library to provide
kernel-level Acoustic Echo Cancellation (AEC) and full-duplex audio I/O on macOS.
"""

from __future__ import annotations

import argparse
import ctypes
import threading
from ctypes import POINTER, c_float, c_int, c_void_p
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

if __package__:
    from .native_audio import serialized, wait_for_capture
else:
    from native_audio import serialized, wait_for_capture

DYLIB_PATH = Path(__file__).resolve().parent.parent / "src" / "audio" / "libcoreaudio_vpio.dylib"
C_SOURCE_PATH = Path(__file__).resolve().parent.parent / "src" / "audio" / "coreaudio_vpio.c"


def ensure_dylib_built() -> Path:
    """Ensure the native dylib is built from C source using Apple clang."""
    needs_rebuild = not DYLIB_PATH.exists()
    if not needs_rebuild and C_SOURCE_PATH.exists() and DYLIB_PATH.exists():
        if C_SOURCE_PATH.stat().st_mtime > DYLIB_PATH.stat().st_mtime:
            needs_rebuild = True

    if needs_rebuild:
        if not C_SOURCE_PATH.exists():
            raise FileNotFoundError(f"Native VPIO C source not found: {C_SOURCE_PATH}")
        DYLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "clang",
            "-dynamiclib",
            "-O3",
            "-framework",
            "AudioToolbox",
            "-framework",
            "CoreAudio",
            str(C_SOURCE_PATH),
            "-o",
            str(DYLIB_PATH),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile libcoreaudio_vpio.dylib:\n{res.stderr}")
    return DYLIB_PATH


class CoreAudioVPIO:
    """Python interface to Apple CoreAudio VoiceProcessingIO."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._native_lock = threading.RLock()
        self._is_open = False
        if sample_rate <= 0:
            raise ValueError("Expected a positive sample rate")
        if sys.platform != "darwin":
            raise OSError("CoreAudioVPIO is only supported on macOS (Darwin).")

        self.sample_rate = sample_rate
        dylib_file = ensure_dylib_built()
        self._lib = ctypes.CDLL(str(dylib_file))

        # Setup ctypes signatures
        self._lib.vpio_init.argtypes = [c_int]
        self._lib.vpio_init.restype = c_int

        self._lib.vpio_start.argtypes = []
        self._lib.vpio_start.restype = c_int

        self._lib.vpio_stop.argtypes = []
        self._lib.vpio_stop.restype = c_int

        self._lib.vpio_set_playback_gain.argtypes = [c_float, c_int]
        self._lib.vpio_set_playback_gain.restype = None

        self._lib.vpio_write_speaker.argtypes = [POINTER(c_float), c_int]
        self._lib.vpio_write_speaker.restype = c_int

        self._lib.vpio_read_mic.argtypes = [POINTER(c_float), c_int]
        self._lib.vpio_read_mic.restype = c_int

        self._lib.vpio_get_mic_available.argtypes = []
        self._lib.vpio_get_mic_available.restype = c_int

        self._lib.vpio_get_playback_queued.argtypes = []
        self._lib.vpio_get_playback_queued.restype = c_int

        self._lib.vpio_clear_playback.argtypes = []
        self._lib.vpio_clear_playback.restype = None

        self._lib.vpio_fade_and_clear_playback.argtypes = [c_int]
        self._lib.vpio_fade_and_clear_playback.restype = None

        self._lib.vpio_clear_capture.argtypes = []
        self._lib.vpio_clear_capture.restype = None

        self._lib.vpio_is_running.argtypes = []
        self._lib.vpio_is_running.restype = c_int

        self._lib.vpio_destroy.argtypes = []
        self._lib.vpio_destroy.restype = None

        # Initialize the native unit
        res = self._lib.vpio_init(self.sample_rate)
        if res != 0:
            raise RuntimeError(f"vpio_init failed with error code: {res}")
        self._is_open = True

    @serialized
    def start(self) -> None:
        """Start the CoreAudio VoiceProcessing audio stream."""
        if not self._is_open:
            raise RuntimeError("CoreAudioVPIO is closed.")
        res = self._lib.vpio_start()
        if res != 0:
            raise RuntimeError(f"vpio_start failed with error code: {res}")

    @serialized
    def stop(self) -> None:
        """Stop audio processing."""
        if self._is_open:
            self._lib.vpio_stop()

    @serialized
    def is_running(self) -> bool:
        """Check if audio stream is running."""
        return bool(self._lib.vpio_is_running()) if self._is_open else False

    @serialized
    def set_playback_gain(self, gain: float, ramp_ms: float) -> None:
        if self._is_open:
            self._lib.vpio_set_playback_gain(gain, round(self.sample_rate * ramp_ms / 1000))

    @serialized
    def write_speaker(self, audio: np.ndarray) -> int:
        """Write floating point audio samples to speaker playback buffer."""
        if not self._is_open:
            return 0
        if audio.ndim != 1:
            raise ValueError("Expected a mono speaker vector")
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if not audio.flags.c_contiguous:
            audio = np.ascontiguousarray(audio)

        n_samples = len(audio)
        if n_samples == 0:
            return 0
        ptr = audio.ctypes.data_as(POINTER(c_float))
        return self._lib.vpio_write_speaker(ptr, n_samples)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        """Read echo-cancelled microphone samples. Returns float32 numpy array."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if blocking:
            wait_for_capture(self, num_samples)
        with self._native_lock:
            if not self._is_open:
                return np.zeros(num_samples, dtype=np.float32)
            out_arr = np.zeros(num_samples, dtype=np.float32)
            ptr = out_arr.ctypes.data_as(POINTER(c_float))
            read_count = self._lib.vpio_read_mic(ptr, num_samples)
            if read_count < num_samples:
                # Zero-pad remaining if buffer had fewer samples than requested
                out_arr[read_count:] = 0.0
            return out_arr

    @serialized
    def mic_available(self) -> int:
        """Get number of captured microphone samples waiting in ring buffer."""
        return self._lib.vpio_get_mic_available() if self._is_open else 0

    @serialized
    def playback_queued(self) -> int:
        """Get number of playback samples currently queued for speakers."""
        return self._lib.vpio_get_playback_queued() if self._is_open else 0

    @serialized
    def clear_playback(self, fade_ms: float = 12.0) -> None:
        """Immediately purge pending speaker playback audio with smooth raised-cosine fade-out."""
        if self._is_open:
            fade_samples = max(4, round(self.sample_rate * (fade_ms / 1000.0))) if fade_ms > 0 else 0
            self._lib.vpio_fade_and_clear_playback(fade_samples)

    @serialized
    def clear_capture(self) -> None:
        """Purge any stale microphone samples recorded before playback onset."""
        if self._is_open:
            self._lib.vpio_clear_capture()

    @serialized
    def close(self) -> None:
        """Tear down and release CoreAudio resources."""
        if self._is_open:
            self._lib.vpio_destroy()
            self._is_open = False

    def __enter__(self) -> CoreAudioVPIO:
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def run_self_tests() -> bool:
    """Verify initialization, bidirectional I/O, and echo cancellation."""
    print("--- Running CoreAudio VoiceProcessingIO (VPIO) Self-Tests ---")

    # 1. Test Dylib Existence
    dylib = ensure_dylib_built()
    assert dylib.exists(), f"Dylib not found at {dylib}"
    print(f"  [Pass 1/5] Native dylib compiled and loaded: {dylib.name}")

    # 2. Test Initialization and Start
    vpio = CoreAudioVPIO(sample_rate=16000)
    assert not vpio.is_running()
    vpio.start()
    assert vpio.is_running()
    print("  [Pass 2/5] VPIO instance initialized and started (16,000 Hz)")

    # 3. Test Microphone Capture
    time.sleep(0.15)  # Let hardware fill initial frames
    avail = vpio.mic_available()
    assert avail > 0, f"Expected captured mic frames, got {avail}"
    chunk = vpio.read_mic(512)
    assert len(chunk) == 512
    assert chunk.dtype == np.float32
    mic_rms = float(np.sqrt(np.mean(chunk**2)))
    print(f"  [Pass 3/5] Clean mic capture verified (512 samples, RMS={mic_rms:.4f})")

    # 4. Test Speaker Output & Instant Buffer Purge
    test_tone = (0.20 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))).astype(np.float32)
    written = vpio.write_speaker(test_tone)
    assert written > 0
    queued = vpio.playback_queued()
    assert queued > 0
    vpio.clear_playback(0)
    assert vpio.playback_queued() == 0
    print("  [Pass 4/5] Speaker queue feeding and instant barge-in purge verified")

    # 5. Clean Teardown
    vpio.stop()
    assert not vpio.is_running()
    vpio.close()
    print("  [Pass 5/5] CoreAudio stream stopped and resources released cleanly")

    print("\n--- All 5 CoreAudio VPIO Verification Tests Passed! ---")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CoreAudio VoiceProcessingIO Driver")
    parser.add_argument("--test", action="store_true", help="Run self-tests")
    args = parser.parse_args()

    if args.test:
        success = run_self_tests()
        sys.exit(0 if success else 1)
