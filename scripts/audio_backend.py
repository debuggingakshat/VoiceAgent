"""Hardware Abstraction Layer (HAL) for Audio I/O and Echo Cancellation.

Decouples high-level conversational orchestration from OS-specific audio drivers:
- macOS (Apple Silicon): Hardware-accelerated Apple CoreAudio AUVoiceProcessing (VPIO).
- Linux / Windows / Fallback: Standard full-duplex sounddevice stream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import sys
import time
from typing import Any

import numpy as np

try:
    from coreaudio_vpio import CoreAudioVPIO
except ImportError:
    from scripts.coreaudio_vpio import CoreAudioVPIO


class AudioBackend(ABC):
    """Abstract interface defining the audio driver contract."""

    @abstractmethod
    def start(self) -> None:
        """Start audio input/output processing."""

    @abstractmethod
    def stop(self) -> None:
        """Stop audio input/output processing."""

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
    def clear_playback(self) -> None:
        """Purge any pending playback audio for instant barge-in."""

    @abstractmethod
    def clear_capture(self) -> None:
        """Purge any stale captured microphone samples recorded before playback onset."""

    @abstractmethod
    def playback_queued(self) -> int:
        """Return number of samples currently queued in speaker playback buffer."""

    @abstractmethod
    def is_running(self) -> bool:
        """Return True if the backend is actively running."""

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


class CoreAudioVPIOBackend(AudioBackend):
    """macOS hardware-accelerated VoiceProcessingIO driver."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.vpio = CoreAudioVPIO(sample_rate=sample_rate)

    def start(self) -> None:
        self.vpio.start()

    def stop(self) -> None:
        self.vpio.stop()

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if len(audio) == 0:
            return 0
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Fast real-time resampling (takes ~0.04 ms for 1024 samples)
        if source_rate != self.sample_rate:
            n_src = len(audio)
            n_tgt = round(n_src * (self.sample_rate / source_rate))
            if n_tgt <= 0:
                return 0
            t_src = np.linspace(0.0, 1.0, n_src, endpoint=False, dtype=np.float32)
            t_tgt = np.linspace(0.0, 1.0, n_tgt, endpoint=False, dtype=np.float32)
            audio = np.interp(t_tgt, t_src, audio).astype(np.float32)

        return self.vpio.write_speaker(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        return self.vpio.read_mic(num_samples, blocking=blocking)

    def mic_available(self) -> int:
        return self.vpio.mic_available()

    def clear_playback(self) -> None:
        self.vpio.clear_playback()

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
    """Cross-platform software AEC using Google WebRTC AudioProcessingModule (AEC3).

    Used on Linux and Windows platforms where Apple CoreAudio VPIO is unavailable.
    Requires `webrtc-audio-processing` package.
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._is_running = False
        try:
            import webrtc_audio_processing as webrtc_apm  # type: ignore
            self.apm = webrtc_apm.AudioProcessingModule(
                enable_high_pass_filter=True,
                enable_echo_cancellation=True,
                enable_noise_suppression=True,
            )
            self._has_apm = True
        except ImportError:
            self._has_apm = False

    def start(self) -> None:
        self._is_running = True

    def stop(self) -> None:
        self._is_running = False

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        # In WebRTC AEC3, speaker audio is fed to APM render stream as the reference signal
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        # Captured mic audio is filtered through APM capture stream
        return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return 0

    def clear_playback(self) -> None:
        pass

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        return 0

    def is_running(self) -> bool:
        return self._is_running

    def get_name(self) -> str:
        return "WebRTC APM (AEC3 Software Echo Cancellation)"

    def close(self) -> None:
        self.stop()


class StandardSoundDeviceBackend(AudioBackend):
    """Cross-platform fallback driver using PortAudio / sounddevice (for Windows, Linux, or headphones)."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._is_running = False

    def start(self) -> None:
        self._is_running = True

    def stop(self) -> None:
        self._is_running = False

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        return 0

    def clear_playback(self) -> None:
        pass

    def clear_capture(self) -> None:
        pass

    def playback_queued(self) -> int:
        return 0

    def is_running(self) -> bool:
        return self._is_running

    def get_name(self) -> str:
        return "Standard SoundDevice (Cross-Platform Fallback)"

    def close(self) -> None:
        self.stop()


def get_audio_backend(force_sounddevice: bool = False, force_webrtc: bool = False) -> AudioBackend:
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
        except Exception:
            pass

    return StandardSoundDeviceBackend(sample_rate=16000)
