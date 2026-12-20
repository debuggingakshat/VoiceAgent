# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Cross-Platform WebRTC AEC3 + miniaudio Python Interface.

Wraps the native libwebrtc_aec3 shared library to provide software Acoustic Echo
Cancellation (AEC3), High-Pass Filtering, and full-duplex audio I/O on Linux, Windows,
and macOS (--force-webrtc), plus deterministic offline frame processing for CI/tests.
"""

from __future__ import annotations

import argparse
import ctypes
import threading
from ctypes import POINTER, byref, c_double, c_float, c_int, c_void_p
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

AUDIO_SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "audio"
BUILD_DIR = AUDIO_SRC_DIR / "build"
WEBRTC_CPP_PATH = AUDIO_SRC_DIR / "webrtc_aec3.cpp"
MINIAUDIO_C_PATH = AUDIO_SRC_DIR / "miniaudio_impl.c"
CMAKE_PATH = AUDIO_SRC_DIR / "CMakeLists.txt"


def get_library_path() -> Path:
    """Return platform-specific shared library path in src/audio/."""
    if sys.platform == "darwin":
        return AUDIO_SRC_DIR / "libwebrtc_aec3.dylib"
    if sys.platform == "win32":
        return AUDIO_SRC_DIR / "webrtc_aec3.dll"
    return AUDIO_SRC_DIR / "libwebrtc_aec3.so"


def ensure_library_built() -> Path:
    """Ensure the native WebRTC AEC3 shared library is compiled via CMake."""
    lib_path = get_library_path()
    source_files = (WEBRTC_CPP_PATH, MINIAUDIO_C_PATH, CMAKE_PATH)

    needs_rebuild = not lib_path.exists()
    if not needs_rebuild and lib_path.exists():
        lib_mtime = lib_path.stat().st_mtime
        if any(p.exists() and p.stat().st_mtime > lib_mtime for p in source_files):
            needs_rebuild = True

    if needs_rebuild:
        for required in source_files:
            if not required.exists():
                raise FileNotFoundError(f"Required WebRTC bridge file not found: {required}")

        repo_root = AUDIO_SRC_DIR.parent.parent
        ext_aec3 = repo_root / "external" / "webrtc-aec3"
        ext_ma = repo_root / "external" / "miniaudio" / "miniaudio.h"
        if not ext_aec3.exists() or not ext_ma.exists():
            raise FileNotFoundError(
                "Missing external WebRTC AEC3 / miniaudio dependencies under external/. "
                "See docs/setup.md."
            )

        configure_cmd = [
            "cmake",
            "-S",
            str(AUDIO_SRC_DIR),
            "-B",
            str(BUILD_DIR),
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        res_cfg = subprocess.run(configure_cmd, capture_output=True, text=True, timeout=600)
        if res_cfg.returncode != 0:
            raise RuntimeError(f"CMake configure failed for webrtc_aec3:\n{res_cfg.stderr}")

        build_cmd = ["cmake", "--build", str(BUILD_DIR), "--config", "Release", "-j"]
        res_bld = subprocess.run(build_cmd, capture_output=True, text=True, timeout=600)
        if res_bld.returncode != 0:
            raise RuntimeError(f"CMake build failed for webrtc_aec3:\n{res_bld.stderr}")

        if not lib_path.exists():
            raise FileNotFoundError(f"CMake build succeeded but expected library missing at {lib_path}")

    return lib_path


class WebRTCAEC3:
    """Python interface to native C++ WebRTC AEC3 + miniaudio duplex engine."""

    def __init__(
        self,
        sample_rate: int = 16000,
        enable_hpf: bool = True,
        initial_delay_ms: int = 0,
        offline: bool = False,
    ) -> None:
        self._native_lock = threading.RLock()
        self._handle: int | None = None
        if sample_rate not in (16000, 32000, 48000):
            raise ValueError("WebRTC AEC3 expects 16, 32 or 48 kHz")
        self.sample_rate = sample_rate
        self.enable_hpf = enable_hpf
        self.initial_delay_ms = initial_delay_ms
        self.offline = offline

        lib_path = ensure_library_built()
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_abi()

        creator = self._lib.aec3_create_offline if offline else self._lib.aec3_create
        handle: int | None = creator(
            self.sample_rate,
            1 if self.enable_hpf else 0,
            self.initial_delay_ms,
        )
        if not handle:
            mode_str = "offline" if offline else "live duplex"
            raise RuntimeError(f"Failed to initialize WebRTC AEC3 ({mode_str} mode at {sample_rate} Hz).")

        self._handle = handle

    def _bind_abi(self) -> None:
        lib = self._lib

        lib.aec3_create.argtypes = [c_int, c_int, c_int]
        lib.aec3_create.restype = c_void_p

        lib.aec3_create_offline.argtypes = [c_int, c_int, c_int]
        lib.aec3_create_offline.restype = c_void_p

        lib.aec3_start.argtypes = [c_void_p]
        lib.aec3_start.restype = c_int

        lib.aec3_stop.argtypes = [c_void_p]
        lib.aec3_stop.restype = c_int

        lib.aec3_write_speaker.argtypes = [c_void_p, POINTER(c_float), c_int]
        lib.aec3_write_speaker.restype = c_int

        lib.aec3_read_mic.argtypes = [c_void_p, POINTER(c_float), c_int]
        lib.aec3_read_mic.restype = c_int

        lib.aec3_mic_available.argtypes = [c_void_p]
        lib.aec3_mic_available.restype = c_int

        lib.aec3_playback_queued.argtypes = [c_void_p]
        lib.aec3_playback_queued.restype = c_int

        lib.aec3_clear_playback.argtypes = [c_void_p, c_int]
        lib.aec3_clear_playback.restype = None

        lib.aec3_clear_capture.argtypes = [c_void_p]
        lib.aec3_clear_capture.restype = None

        lib.aec3_is_running.argtypes = [c_void_p]
        lib.aec3_is_running.restype = c_int

        lib.aec3_set_stream_delay_ms.argtypes = [c_void_p, c_int]
        lib.aec3_set_stream_delay_ms.restype = None

        lib.aec3_get_metrics.argtypes = [c_void_p, POINTER(c_double), POINTER(c_double), POINTER(c_int)]
        lib.aec3_get_metrics.restype = c_int

        lib.aec3_process_frame_offline.argtypes = [
            c_void_p,
            POINTER(c_float),
            POINTER(c_float),
            POINTER(c_float),
            c_int,
        ]
        lib.aec3_process_frame_offline.restype = c_int

        lib.aec3_destroy.argtypes = [c_void_p]
        lib.aec3_destroy.restype = None

    @serialized
    def start(self) -> None:
        """Start audio capture/playback processing."""
        if self._handle is None:
            raise RuntimeError("WebRTCAEC3 handle is closed.")
        res = self._lib.aec3_start(self._handle)
        if res != 0:
            raise RuntimeError(f"aec3_start failed with error code: {res}")

    @serialized
    def stop(self) -> None:
        """Stop audio capture/playback processing and clear pending speaker queue."""
        if self._handle is not None:
            self._lib.aec3_stop(self._handle)

    @serialized
    def is_running(self) -> bool:
        """Return True if the duplex stream is active."""
        if self._handle is None:
            return False
        return bool(self._lib.aec3_is_running(self._handle))

    @serialized
    def write_speaker(self, audio: np.ndarray) -> int:
        """Write 16 kHz float32 audio samples into the playback ring buffer."""
        if self._handle is None:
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
        return int(self._lib.aec3_write_speaker(self._handle, ptr, n_samples))

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        """Read echo-cancelled float32 microphone samples."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if blocking:
            wait_for_capture(self, num_samples)
        with self._native_lock:
            if self._handle is None:
                return np.zeros(num_samples, dtype=np.float32)
            out_arr = np.zeros(num_samples, dtype=np.float32)
            ptr = out_arr.ctypes.data_as(POINTER(c_float))
            read_count = int(self._lib.aec3_read_mic(self._handle, ptr, num_samples))
            if read_count < num_samples:
                out_arr[read_count:] = 0.0
            return out_arr

    @serialized
    def mic_available(self) -> int:
        """Return number of captured microphone samples waiting in capture_ring."""
        if self._handle is None:
            return 0
        return int(self._lib.aec3_mic_available(self._handle))

    @serialized
    def playback_queued(self) -> int:
        """Return number of playback samples currently queued for speakers."""
        if self._handle is None:
            return 0
        return int(self._lib.aec3_playback_queued(self._handle))

    @serialized
    def clear_playback(self, fade_ms: float = 12.0) -> None:
        """Apply smooth raised-cosine fade-out and purge pending playback samples."""
        if self._handle is not None:
            fade_samples = max(4, round(self.sample_rate * (fade_ms / 1000.0))) if fade_ms > 0 else 0
            self._lib.aec3_clear_playback(self._handle, fade_samples)

    @serialized
    def clear_capture(self) -> None:
        """Purge stale captured microphone samples."""
        if self._handle is not None:
            self._lib.aec3_clear_capture(self._handle)

    @serialized
    def set_stream_delay_ms(self, delay_ms: int) -> None:
        """Provide external audio buffer delay hint in milliseconds."""
        if self._handle is not None:
            self._lib.aec3_set_stream_delay_ms(self._handle, delay_ms)

    @serialized
    def get_metrics(self) -> tuple[float, float, int]:
        """Return (erl_db, erle_db, estimated_delay_ms) from WebRTC AEC3."""
        if self._handle is None:
            return 0.0, 0.0, 0
        erl = c_double(0.0)
        erle = c_double(0.0)
        delay = c_int(0)
        rc = self._lib.aec3_get_metrics(self._handle, byref(erl), byref(erle), byref(delay))
        if rc != 0:
            return 0.0, 0.0, 0
        return float(erl.value), float(erle.value), delay.value

    @serialized
    def process_frame_offline(self, far_audio: np.ndarray, near_audio: np.ndarray) -> np.ndarray:
        """Process matching far-end/near-end arrays in 10 ms frames without opening hardware audio."""
        if self._handle is None:
            raise RuntimeError("WebRTCAEC3 handle is closed.")
        if far_audio.ndim != 1 or near_audio.ndim != 1:
            raise ValueError("Expected mono vectors")
        n = min(len(far_audio), len(near_audio))
        frame_step = self.sample_rate // 100
        usable = (n // frame_step) * frame_step
        if usable == 0:
            return np.zeros(0, dtype=np.float32)

        far_c = np.ascontiguousarray(far_audio[:usable], dtype=np.float32)
        near_c = np.ascontiguousarray(near_audio[:usable], dtype=np.float32)
        out_c = np.zeros(usable, dtype=np.float32)

        processed = int(
            self._lib.aec3_process_frame_offline(
                self._handle,
                far_c.ctypes.data_as(POINTER(c_float)),
                near_c.ctypes.data_as(POINTER(c_float)),
                out_c.ctypes.data_as(POINTER(c_float)),
                usable,
            )
        )
        return out_c[: max(0, processed)]

    @serialized
    def close(self) -> None:
        """Destroy native resources cleanly."""
        if self._handle is not None:
            self._lib.aec3_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> WebRTCAEC3:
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
    """Verify native build, offline AEC3 echo suppression, and fade-out queue semantics."""
    print("--- Running WebRTC AEC3 Native Bridge Self-Tests ---")

    lib = ensure_library_built()
    assert lib.exists(), f"Shared library not found at {lib}"
    print(f"  [Pass 1/4] Native library built & located: {lib.name}")

    aec = WebRTCAEC3(sample_rate=16000, enable_hpf=True, initial_delay_ms=40, offline=True)
    aec.start()
    assert aec.is_running()
    print("  [Pass 2/4] Offline WebRTC AEC3 instance started (16,000 Hz, HPF enabled)")

    # Synthetic 40 ms delayed speech-modulated echo over 3.0s
    # (WebRTC AEC3 targets non-stationary broadband/harmonic signals with speech-like syllabic modulation)
    sr = 16000
    n = sr * 3
    rng = np.random.default_rng(7)
    t = np.arange(n, dtype=np.float32) / sr
    syllable_env = np.maximum(0.0, np.sin(2 * np.pi * 3.2 * t))
    far = (
        syllable_env
        * (
            0.22 * np.sin(2 * np.pi * 190 * t)
            + 0.14 * np.sin(2 * np.pi * 430 * t)
            + 0.08 * np.sin(2 * np.pi * 870 * t)
            + 0.12 * rng.standard_normal(n)
        )
    ).astype(np.float32)
    d = int(0.040 * sr)
    near = np.zeros(n, dtype=np.float32)
    near[d:] = 0.45 * far[:-d]

    out = aec.process_frame_offline(far, near)
    echo_rms = float(np.sqrt(np.mean(near[sr:] ** 2)))
    res_rms = float(np.sqrt(np.mean(out[sr:] ** 2)))
    erle_db = 20.0 * np.log10(max(echo_rms, 1e-9) / max(res_rms, 1e-9))
    assert erle_db > 20.0, f"Expected substantial speech echo attenuation (>20 dB), got {erle_db:.1f} dB"
    erl_m, erle_m, dly_m = aec.get_metrics()
    print(f"  [Pass 3/4] Offline AEC3 verified (Empirical ERLE={erle_db:.1f} dB | APM ERL={erl_m:.1f} dB, ERLE={erle_m:.1f} dB, delay={dly_m} ms)")

    # Speaker queue & 12 ms Hann fade test
    tone = np.ones(2048, dtype=np.float32) * 0.25
    assert aec.write_speaker(tone) == 2048
    assert aec.playback_queued() == 2048
    aec.clear_playback(fade_ms=12.0)
    assert aec.playback_queued() == 192
    aec.stop()
    assert aec.playback_queued() == 0
    aec.close()
    print("  [Pass 4/4] Speaker queue, 12ms raised-cosine fade purge, and clean teardown verified")

    print("\n--- All 4 WebRTC AEC3 Bridge Self-Tests Passed! ---")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebRTC AEC3 + miniaudio Driver")
    parser.add_argument("--test", action="store_true", help="Run non-hardware self-tests")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)
