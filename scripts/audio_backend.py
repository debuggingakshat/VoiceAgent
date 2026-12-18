# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hardware Abstraction Layer (HAL) for Audio I/O and Echo Cancellation.

Decouples high-level conversational orchestration from OS-specific audio drivers:
- macOS (Apple Silicon): Hardware-accelerated Apple CoreAudio AUVoiceProcessing (VPIO).
- Linux / Windows / --force-webrtc: Cross-platform native WebRTC AEC3 + miniaudio bridge.
- Fallback: Standard full-duplex sounddevice stream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
import sys
from typing import Any

import numpy as np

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
        """Write synthesized float32 audio samples to speakers."""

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
        self.stop()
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
    if not was_running:
        backend.start()
    try:
        yield backend
    finally:
        if not keep_open:
            backend.stop()
            backend.close()
        elif not was_running:
            backend.stop()


class CoreAudioVPIOBackend(AudioBackend):
    """macOS hardware-accelerated VoiceProcessingIO driver."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.vpio = CoreAudioVPIO(sample_rate=sample_rate)

    def start(self) -> None:
        self.vpio.start()

    def set_render_gain(self, gain: float, ramp_ms: float) -> bool:
        self.vpio.set_playback_gain(gain, ramp_ms)
        return True

    def stop(self) -> None:
        self.vpio.stop()

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if len(audio) == 0:
            return 0
        audio = _resample_float32_linear(audio, source_rate=source_rate, target_rate=self.sample_rate)
        if len(audio) == 0:
            return 0

        try:
            return self.vpio.write_speaker(audio)
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] CoreAudio VPIO write failed ({err}). Handling gracefully.\033[0m")
            return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        try:
            return self.vpio.read_mic(num_samples, blocking=blocking)
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] CoreAudio VPIO read failed ({err}). Handling gracefully.\033[0m")
            return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return self.vpio.mic_available()

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.vpio.clear_playback(fade_ms=fade_ms)

    def clear_capture(self) -> None:
        self.vpio.clear_capture()

    def playback_queued(self) -> int:
        return self.vpio.playback_queued()

    def is_running(self) -> bool:
        return self.vpio.is_running()

    def get_name(self) -> str:
        return "Apple CoreAudio AUVoiceProcessing (Hardware AEC)"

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
            return self.aec3.write_speaker(audio)
        except Exception as err:
            print(f"\033[1;93m⚠️ [AUDIO DISCONNECT] WebRTC AEC3 write failed ({err}). Handling gracefully.\033[0m")
            return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        try:
            return self.aec3.read_mic(num_samples, blocking=blocking)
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

    def start(self) -> None:
        self._is_running = True
        try:
            import sounddevice as sd
            dev_idx, _ = resolve_audio_device(self.device, kind="output")
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=dev_idx,
            )
            self._stream.start()
        except Exception:
            self._stream = None

    def stop(self) -> None:
        self._is_running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if not self._is_running or len(audio) == 0:
            return 0
        audio = _resample_float32_linear(audio, source_rate=source_rate, target_rate=self.sample_rate)
        if len(audio) == 0:
            return 0

        if self._stream is not None:
            try:
                self._stream.write(audio)
            except Exception as stream_err:
                print(
                    f"\n\033[1;93m⚠️ [AUDIO DISCONNECT] Speaker output disconnected mid-turn ({stream_err}). "
                    f"Re-binding to system default output...\033[0m"
                )
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                try:
                    import sounddevice as sd
                    dev_idx, dev_name = resolve_audio_device(None, kind="output")
                    print(f"\033[1;92m✓ [AUDIO ROUTING] Output re-bound to: '{dev_name}' (index {dev_idx})\033[0m")
                    self._stream = sd.OutputStream(
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=dev_idx,
                    )
                    self._stream.start()
                    self._stream.write(audio)
                except Exception as retry_err:
                    print(f"\033[1;91m❌ [AUDIO ROUTING] Failed to write after re-binding: {retry_err}\033[0m")
                    self._stream = None

        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        if self._stream is not None and self._is_running:
            fade_samples = max(4, round(self.sample_rate * (fade_ms / 1000.0)))
            fade_buf = np.zeros(fade_samples, dtype=np.float32)
            try:
                self._stream.write(fade_buf)
            except Exception:
                pass

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        return 0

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
    if sys.platform == "darwin" and not force_sounddevice and not force_webrtc:
        try:
            return CoreAudioVPIOBackend(sample_rate=16000)
        except Exception as err:
            print(f"[HAL Warning] Failed to initialize CoreAudio VPIO: {err}. Falling back to standard backend.")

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
                f"Refreshing hardware device cache and falling back to system default...\033[0m"
            )

    # 2. Force PortAudio to refresh hardware device tables (re-scans CoreAudio/ALSA)
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass

    # 3. Query refreshed system default for requested kind
    try:
        default_info = sd.query_devices(kind=kind)
        default_idx = default_info.get("index")
        if default_idx is None:
            default_pair = sd.default.device
            default_idx = default_pair[0 if kind == "input" else 1]
        default_name = str(default_info.get("name", "Default Audio Device"))
        return int(default_idx), default_name
    except Exception as fallback_err:
        print(f"\033[1;91m❌ [AUDIO ROUTING] Failed to query default device: {fallback_err}\033[0m")
        return 0, "System Default"
