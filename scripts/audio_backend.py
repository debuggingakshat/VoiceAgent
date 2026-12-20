# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hardware Abstraction Layer (HAL) for Audio I/O and Echo Cancellation.

Decouples high-level conversational orchestration from OS-specific audio drivers:
- macOS (Apple Silicon): Hardware-accelerated Apple CoreAudio AUVoiceProcessing (VPIO).
- Linux / Windows / --force-webrtc: Cross-platform native WebRTC AEC3 + miniaudio bridge.
- Fallback: Standard output-only sounddevice stream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
import sys
from functools import lru_cache
from math import gcd
from threading import Lock
from typing import Any

import numpy as np
from scipy.signal import firwin, lfilter, resample_poly

try:
    from coreaudio_vpio import CoreAudioVPIO
    from webrtc_aec3 import WebRTCAEC3
except ImportError:
    from scripts.coreaudio_vpio import CoreAudioVPIO  # type: ignore
    from scripts.webrtc_aec3 import WebRTCAEC3  # type: ignore


def _resample_float32_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Fast linear resampler (~0.04 ms for 1024 samples) ensuring float32 contiguous output."""
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    if source_rate == target_rate or len(audio) == 0:
        return audio

    n_src = len(audio)
    n_tgt = round(n_src * (target_rate / source_rate))
    if n_tgt <= 0:
        return np.zeros(0, dtype=np.float32)

    t_src = np.linspace(0.0, 1.0, n_src, endpoint=False, dtype=np.float32)
    t_tgt = np.linspace(0.0, 1.0, n_tgt, endpoint=False, dtype=np.float32)
    return np.interp(t_tgt, t_src, audio).astype(np.float32)


@lru_cache(maxsize=1)
def _cori_filter() -> np.ndarray:
    """Cache the float32 FIR used by resample_poly for 320/147 conversion."""
    return firwin(6401, 1 / 320, window=("kaiser", 5.0)).astype(np.float32)


def playback_blocks(backend: AudioBackend, audio: np.ndarray, rate: int) -> Generator[tuple[np.ndarray, int, int], None, None]:
    """Yield speaker frames and matching source counts for resumption."""
    if isinstance(backend, CoreAudioVPIOBackend) and (rate, backend.playback_rate) == (22050, 48000):
        # Each 147 input samples map exactly to 320 output frames. Align windows
        # to this grid and discard overlap so the FIR sees real neighbors at seams.
        stride = 7 * 147
        for start in range(0, len(audio), stride):
            end = min(start + stride, len(audio))
            left = max(0, start - 147)
            window = audio[left:end + 147]
            converted = resample_poly(window, 320, 147, window=_cori_filter())
            offset = (start - left) // 147 * 320
            block = converted[offset:offset + 7 * 320]
            yield np.clip(block, -1.0, 1.0, out=block), 48000, end - start
        return

    if isinstance(backend, CoreAudioVPIOBackend):
        samples = backend.prepare_playback(audio, rate)
        output_rate = backend.playback_rate
    else:
        samples, output_rate = audio, rate
    size = max(1, round(1024 * output_rate / rate))
    previous = 0
    for start in range(0, len(samples), size):
        block = samples[start:start + size]
        end = start + len(block)
        source_end = len(audio) if end == len(samples) else round(end * rate / output_rate)
        yield block, output_rate, source_end - previous
        previous = source_end


def queue_limit(backend: AudioBackend) -> int:
    """Maintain a 256 ms high-water mark in native speaker frames."""
    return round(backend.playback_rate * 0.256) if isinstance(backend, CoreAudioVPIOBackend) else 4096


class AudioBackend(ABC):
    """Abstract interface defining the audio driver contract."""

    @abstractmethod
    def start(self) -> None:
        """Start audio input/output processing."""

    @abstractmethod
    def stop(self) -> None:
        """Stop audio input/output processing."""

    def set_render_gain(self, gain: float, ramp_ms: float) -> bool:
        """Return True if this backend applies gain to already queued audio."""
        return False

    @abstractmethod
    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        """Return accepted backend frames after resampling, or zero on failure."""

    @abstractmethod
    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        """Read captured (and echo-cancelled) float32 microphone samples at 16,000 Hz."""

    @abstractmethod
    def mic_available(self) -> int:
        """Return number of captured microphone samples waiting in input buffer."""

    @abstractmethod
    def clear_playback(self, fade_ms: float = 12.0) -> None:
        """Purge any pending playback audio with smooth click-free fade-out for instant barge-in."""

    @abstractmethod
    def clear_capture(self) -> None:
        """Purge any stale captured microphone samples recorded before playback onset."""

    @abstractmethod
    def playback_queued(self) -> int:
        """Return number of samples currently queued in speaker playback buffer."""

    @abstractmethod
    def is_running(self) -> bool:
        """Return True if the backend is actively running."""

    def supports_capture(self) -> bool:
        """Return True if `read_mic()` yields captured microphone frames."""
        return True

    @abstractmethod
    def get_name(self) -> str:
        """Return human-readable backend name."""

    @abstractmethod
    def close(self) -> None:
        """Clean up underlying system resources."""

    def __enter__(self) -> AudioBackend:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self.stop()
        finally:
            self.close()


@contextmanager
def active_audio_session(
    backend: AudioBackend,
    *,
    keep_open: bool = False,
) -> Generator[AudioBackend, None, None]:
    """Run one turn against `backend` while honoring caller vs session-persistent ownership.

    When `keep_open=False` (legacy one-shot turns), starts `backend` and tears it down
    completely (`stop()` + `close()`) upon exit.
    When `keep_open=True` (session-persistent coordinator), avoids calling `close()` between
    turns so underlying C/C++ CoreAudio VPIO or WebRTC AEC3 contexts remain initialized;
    if the caller had `backend` already running before the turn, it also remains running.
    """
    was_running = backend.is_running()
    try:
        if not was_running:
            backend.start()
        yield backend
    finally:
        if not keep_open:
            try:
                backend.stop()
            finally:
                backend.close()
        elif not was_running:
            backend.stop()


class CoreAudioVPIOBackend(AudioBackend):
    """macOS hardware-accelerated VoiceProcessingIO driver."""

    def __init__(self, sample_rate: int = 16000, *, playback_rate: int = 48000) -> None:
        if sample_rate <= 0 or (sample_rate != playback_rate and (sample_rate, playback_rate) != (16000, 48000)):
            raise ValueError("VPIO requires a 1:1 or 3:1 capture ratio")
        self.sample_rate = sample_rate
        self.playback_rate = playback_rate
        self._ratio = playback_rate // sample_rate
        # Preserve filter history across VAD frames. Delay is 48 samples (1 ms).
        self._taps = firwin(97, 7500, fs=48000).astype(np.float32)
        self._state = np.zeros(len(self._taps) - 1, dtype=np.float32)
        self.vpio = CoreAudioVPIO(sample_rate=playback_rate)

    def start(self) -> None:
        self._state.fill(0)
        self.vpio.start()

    def prepare_playback(self, audio: np.ndarray, source_rate: int) -> np.ndarray:
        if source_rate == self.playback_rate or not len(audio):
            return audio
        factor = gcd(source_rate, self.playback_rate)
        converted = resample_poly(audio, self.playback_rate // factor, source_rate // factor)
        # Interpolation can overshoot full scale between valid source samples.
        return np.clip(converted, -1.0, 1.0, out=converted)

    def set_render_gain(self, gain: float, ramp_ms: float) -> bool:
        self.vpio.set_playback_gain(gain, ramp_ms)
        return True

    def stop(self) -> None:
        self.vpio.stop()

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if len(audio) == 0:
            return 0
        audio = self.prepare_playback(audio, source_rate)
        if len(audio) == 0:
            return 0

        try:
            written = self.vpio.write_speaker(audio)
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] CoreAudio VPIO write failed ({err}). Handling gracefully.\033[0m")
            return 0
        if written != len(audio):
            # A prefix may already be queued. Never retry the entire block.
            self.clear_playback()
            print(f"[AUDIO] Incomplete speaker write ({written}/{len(audio)} frames). Playback cleared.")
            return 0
        return written

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        try:
            if self._ratio == 1 or num_samples <= 0:
                return self.vpio.read_mic(num_samples, blocking=blocking)
            count = num_samples if blocking else min(num_samples, self.mic_available())
            out = np.zeros(num_samples, dtype=np.float32)
            if count:
                # Bound native reads so a large request cannot wait beyond ring capacity.
                for start in range(0, count, 4096):
                    end = min(count, start + 4096)
                    raw = self.vpio.read_mic((end - start) * self._ratio, blocking=blocking)
                    filtered, self._state = lfilter(self._taps, [1.0], raw, zi=self._state)
                    out[start:end] = filtered[::self._ratio]
            return out
        except TimeoutError:
            raise
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] CoreAudio VPIO read failed ({err}). Handling gracefully.\033[0m")
            return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return self.vpio.mic_available() // self._ratio

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.vpio.clear_playback(fade_ms=fade_ms)

    def clear_capture(self) -> None:
        self.vpio.clear_capture()
        self._state.fill(0)

    def playback_queued(self) -> int:
        return self.vpio.playback_queued()

    def is_running(self) -> bool:
        return self.vpio.is_running()

    def get_name(self) -> str:
        return f"Apple CoreAudio AUVoiceProcessing (Hardware AEC, {self.playback_rate} Hz)"

    def close(self) -> None:
        self.vpio.close()


class WebRTCAEC3Backend(AudioBackend):
    """Cross-platform software AEC using native WebRTC AEC3 + miniaudio duplex bridge.

    Used on Linux, Windows, and macOS (--force-webrtc) where Apple CoreAudio VPIO is bypassed.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        enable_hpf: bool = True,
        initial_delay_ms: int = 0,
        offline: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.aec3 = WebRTCAEC3(
            sample_rate=sample_rate,
            enable_hpf=enable_hpf,
            initial_delay_ms=initial_delay_ms,
            offline=offline,
        )
        self._has_apm = True

    def start(self) -> None:
        self.aec3.start()

    def stop(self) -> None:
        self.aec3.stop()

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if len(audio) == 0:
            return 0
        audio = _resample_float32_linear(audio, source_rate=source_rate, target_rate=self.sample_rate)
        if len(audio) == 0:
            return 0

        try:
            written = self.aec3.write_speaker(audio)
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] WebRTC AEC3 write failed ({err}). Handling gracefully.\033[0m")
            return 0
        if written != len(audio):
            # A prefix may already be queued. Never retry the entire block.
            self.clear_playback()
            print(f"[AUDIO] Incomplete speaker write ({written}/{len(audio)} frames). Playback cleared.")
            return 0
        return written

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        try:
            return self.aec3.read_mic(num_samples, blocking=blocking)
        except TimeoutError:
            raise
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] WebRTC AEC3 read failed ({err}). Handling gracefully.\033[0m")
            return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return self.aec3.mic_available()

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.aec3.clear_playback(fade_ms=fade_ms)

    def clear_capture(self) -> None:
        self.aec3.clear_capture()

    def playback_queued(self) -> int:
        return self.aec3.playback_queued()

    def is_running(self) -> bool:
        return self.aec3.is_running()

    def set_stream_delay_ms(self, delay_ms: int) -> None:
        self.aec3.set_stream_delay_ms(delay_ms)

    def get_metrics(self) -> tuple[float, float, int]:
        return self.aec3.get_metrics()

    def get_name(self) -> str:
        return "WebRTC APM (AEC3 + miniaudio Echo Cancellation)"

    def close(self) -> None:
        self.aec3.close()


class StandardSoundDeviceBackend(AudioBackend):
    """Cross-platform fallback driver using PortAudio / sounddevice (for Windows, Linux, or headphones)."""

    def __init__(self, sample_rate: int = 16000, device: str | int | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._is_running = False
        self._stream: Any = None
        self._lock = Lock()
        # Device operations may wait for callbacks. The callback only takes _lock.
        self._lifecycle = Lock()
        self._generation = 0
        self._blocks: deque[np.ndarray] = deque()
        self._pending = 0

    def _render(self, out: np.ndarray, frames: int, timing: Any, status: Any) -> None:
        # Only copy ready samples here. Never wait for synthesis or perform device I/O.
        out.fill(0)
        with self._lock:
            self._consume(out[:, 0])

    def _consume(self, dst: np.ndarray) -> None:
        """Copy queued samples into dst while holding the queue lock."""
        offset = 0
        while self._blocks and offset < len(dst):
            block = self._blocks[0]
            count = min(len(block), len(dst) - offset)
            dst[offset:offset + count] = block[:count]
            offset += count
            self._pending -= count
            if count == len(block):
                self._blocks.popleft()
            else:
                self._blocks[0] = block[count:]

    def _open(self, device: str | int | None) -> None:
        import sounddevice as sd

        index, _ = resolve_audio_device(device, kind="output")
        stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=index,
            latency="low",
            callback=self._render,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream

    def start(self) -> None:
        with self._lifecycle:
            if not self._is_running:
                self._open(self.device)
                self._is_running = True

    def _ensure_active(self) -> None:
        try:
            if self._stream is not None and self._stream.active:
                return
        except Exception:
            pass
        # Reconnect outside the queue lock so a device change cannot block the callback.
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        try:
            self._open(None)
        except Exception:
            # Never replay a failed turn when a device returns later.
            self.clear_playback(0)
            raise

    def stop(self) -> None:
        with self._lifecycle:
            self._is_running = False
            stream, self._stream = self._stream, None
            try:
                if stream is not None:
                    try:
                        stream.stop()
                    finally:
                        stream.close()
            finally:
                self.clear_playback(0)

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        generation = self._generation
        if not self._is_running or len(audio) == 0:
            return 0
        audio = _resample_float32_linear(audio, source_rate=source_rate, target_rate=self.sample_rate)
        if len(audio) == 0:
            return 0
        block = audio.reshape(-1).copy()
        with self._lifecycle:
            if not self._is_running or generation != self._generation:
                return 0
            self._ensure_active()
            with self._lock:
                if generation != self._generation:
                    return 0
                self._blocks.append(block)
                self._pending += len(block)
            return len(block)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        # Samples already handed to the OS cannot be recalled.
        with self._lock:
            self._generation += 1
            count = min(self._pending, max(0, round(self.sample_rate * fade_ms / 1000)))
            if count > 1:
                tail = np.empty(count, dtype=np.float32)
                self._consume(tail)
                tail *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, count))
                self._blocks.clear()
                self._blocks.append(tail)
                self._pending = count
            else:
                self._blocks.clear()
                self._pending = 0

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        with self._lifecycle:
            if self._is_running and self._pending:
                self._ensure_active()
            with self._lock:
                return self._pending

    def is_running(self) -> bool:
        return self._is_running

    def supports_capture(self) -> bool:
        return False

    def get_name(self) -> str:
        return "Standard SoundDevice (Cross-Platform Fallback)"

    def close(self) -> None:
        self.stop()


def get_audio_backend(
    device: str | int | None = None,
    force_sounddevice: bool = False,
    force_webrtc: bool = False,
) -> AudioBackend:
    """Factory selecting the optimal hardware audio driver for the platform."""
    if force_sounddevice:
        return StandardSoundDeviceBackend(sample_rate=16000, device=device)
    if sys.platform == "darwin" and not force_webrtc:
        for rate in (48000, 16000):
            try:
                return CoreAudioVPIOBackend(sample_rate=16000, playback_rate=rate)
            except Exception as err:
                print(f"[HAL Warning] VPIO initialization at {rate} Hz failed: {err}")

    if force_webrtc or sys.platform in ("linux", "win32"):
        try:
            backend = WebRTCAEC3Backend(sample_rate=16000)
            if getattr(backend, "_has_apm", False):
                return backend
        except Exception as err:
            print(f"[HAL Warning] Failed to initialize WebRTC AEC3: {err}. Falling back to standard backend.")

    return StandardSoundDeviceBackend(sample_rate=16000, device=device)


def resolve_audio_device(
    device: str | int | None = None,
    kind: str = "input",
) -> tuple[int, str]:
    """Resolve a valid audio device index and name, safely falling back to system default if disconnected.

    Args:
        device: Device index (int), device name substring (str), or None for default.
        kind: 'input' or 'output'.

    Returns:
        (device_index, device_name)
    """
    import sounddevice as sd

    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"

    # 1. Try querying requested device directly
    if device is not None:
        try:
            info = sd.query_devices(device, kind=kind)
            if isinstance(info, dict) and info.get(channel_key, 0) > 0:
                dev_idx = info.get("index")
                if dev_idx is None:
                    if isinstance(device, int):
                        dev_idx = device
                    else:
                        all_devs = sd.query_devices()
                        for idx, d in enumerate(all_devs):
                            if d["name"] == info["name"] and d[channel_key] > 0:
                                dev_idx = idx
                                break
                if dev_idx is not None:
                    return int(dev_idx), str(info["name"])
        except (sd.PortAudioError, ValueError, IndexError) as err:
            print(
                f"\033[1;93m⚠️ [AUDIO ROUTING] Device {repr(device)} unavailable ({err}). "
                f"Falling back to system default...\033[0m"
            )

    # Never terminate process-wide PortAudio while another stream may be active.
    try:
        info = sd.query_devices(kind=kind)
        index = info.get("index")
        if index is None:
            index = sd.default.device[0 if kind == "input" else 1]
        if index < 0 or info.get(channel_key, 0) <= 0:
            raise ValueError("No usable default device")
        return int(index), str(info["name"])
    except (sd.PortAudioError, ValueError, IndexError, TypeError, KeyError) as err:
        raise RuntimeError(f"No usable default {kind} device: {err}") from err
