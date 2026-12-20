# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Voice Activity Detection and turn endpointing using Silero VAD (ONNX)."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any
import wave

# Ensure scripts directory is in sys.path so sibling imports resolve cleanly
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import onnxruntime as ort
import sounddevice as sd

from audio_backend import AudioBackend, active_audio_session, resolve_audio_device
from play_audio import load_pcm16_wav


DEFAULT_VAD_MODEL = Path("models/vad/silero_vad.onnx")
SAMPLE_RATE = 16_000
FRAME_SIZE = 512  # 32 ms at 16 kHz
CONTEXT_SIZE = 64  # Silero VAD context prepending
DEFAULT_CALIBRATION_MS = 300.0
DEFAULT_MIN_ENERGY_FLOOR = 0.002
DEFAULT_MAX_ENERGY_FLOOR = 0.030


@dataclass(frozen=True)
class AmbientNoiseProfile:
    """Measured startup room noise baseline and derived adaptive RMS gate."""

    median_rms: float
    peak_rms: float
    min_rms: float
    frames_measured: int
    duration_ms: float


def compute_frame_rms(frame: np.ndarray) -> float:
    """Compute root-mean-square amplitude of an audio frame."""
    flat = np.asarray(frame, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(flat))))


def derive_energy_floor(
    median_rms: float,
    peak_rms: float,
    min_floor_rms: float = DEFAULT_MIN_ENERGY_FLOOR,
    max_floor_rms: float = DEFAULT_MAX_ENERGY_FLOOR,
) -> float:
    """Derive adaptive minimum RMS speech gate from room baseline median and peak RMS."""
    med = max(0.0, float(median_rms))
    peak = max(med, float(peak_rms))
    # Cap isolated startup click/knock outliers (>5x median) from skewing quiet rooms
    outlier_limit = max(med * 5.0, 0.015)
    capped_peak = min(peak, outlier_limit) if peak > outlier_limit else peak
    baseline = max(med * 1.6, capped_peak * 1.15)
    margin = 0.001 if baseline > 0.0 else 0.0
    return float(min(max_floor_rms, max(min_floor_rms, baseline + margin)))


class SileroVAD:
    """Lightweight wrapper for Silero VAD ONNX model using NumPy and onnxruntime."""

    def __init__(
        self,
        model_path: Path = DEFAULT_VAD_MODEL,
        intra_op_num_threads: int = 1,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Silero VAD model not found at: {model_path}")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = max(1, intra_op_num_threads)
        self.session = ort.InferenceSession(str(model_path), sess_options=opts)
        self.sr_tensor = np.array(SAMPLE_RATE, dtype=np.int64)
        self.state: np.ndarray = np.zeros((2, 1, 128), dtype=np.float32)
        self._x_buf: np.ndarray = np.zeros((1, CONTEXT_SIZE + FRAME_SIZE), dtype=np.float32)
        self.context: np.ndarray = self._x_buf[:, -CONTEXT_SIZE:]
        self._feed: dict[str, Any] = {
            "input": self._x_buf,
            "state": self.state,
            "sr": self.sr_tensor,
        }

    def reset(self) -> None:
        """Reset internal recurrent states and context."""
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self._x_buf.fill(0.0)
        self.context = self._x_buf[:, -CONTEXT_SIZE:]
        self._feed["state"] = self.state

    def step(self, chunk: np.ndarray) -> float:
        """Process one 512-sample (32 ms) mono float32 frame and return speech probability."""
        if chunk.ndim == 1:
            flat = chunk
        elif chunk.ndim == 2 and chunk.shape[0] == 1:
            flat = chunk[0]
        else:
            raise ValueError(f"Expected frame of {FRAME_SIZE} samples, received shape {chunk.shape}")

        if len(flat) != FRAME_SIZE:
            raise ValueError(f"Expected frame of {FRAME_SIZE} samples, received {len(flat)}")

        # Shift previous 64-sample context in place to avoid per-frame allocations
        self._x_buf[0, :CONTEXT_SIZE] = self._x_buf[0, -CONTEXT_SIZE:]
        self._x_buf[0, CONTEXT_SIZE:] = flat
        self._feed["state"] = self.state
        outputs = self.session.run(None, self._feed)
        out_array = np.asarray(outputs[0], dtype=np.float32)
        self.state = np.asarray(outputs[1], dtype=np.float32)
        return float(out_array[0, 0])


def analyze_file(file_path: Path, vad: SileroVAD, threshold: float = 0.5) -> None:
    """Analyze speech activity across a recorded WAV file and display an ASCII timeline."""
    samples, sr = load_pcm16_wav(file_path)
    if sr != SAMPLE_RATE:
        print(f"Warning: File sample rate is {sr} Hz. Silero VAD requires 16000 Hz.")
        return

    flat_samples = samples.flatten()
    vad.reset()

    probs: list[float] = []
    chunk_count = len(flat_samples) // FRAME_SIZE

    for i in range(chunk_count):
        chunk = flat_samples[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        prob = vad.step(chunk)
        probs.append(prob)

    speech_frames = sum(p >= threshold for p in probs)
    total_sec = len(flat_samples) / SAMPLE_RATE
    speech_sec = speech_frames * (FRAME_SIZE / SAMPLE_RATE)

    print(f"\n--- VAD File Analysis: {file_path.name} ---")
    print(f"Total duration: {total_sec:.2f} s ({len(probs)} 32-ms frames)")
    print(f"Speech detected: {speech_sec:.2f} s ({speech_frames}/{len(probs)} frames, {speech_frames/len(probs)*100:.1f}%)")
    print(f"Max speech probability: {max(probs):.4f}")
    print(f"Min speech probability: {min(probs):.4f}")

    # Generate an ASCII timeline: '#' = speech, '.' = silence
    # Aggregate into blocks of ~200 ms (6 frames)
    block_size = 6
    timeline = ""
    for b in range(0, len(probs), block_size):
        block = probs[b : b + block_size]
        avg_p = sum(block) / len(block)
        timeline += "#" if avg_p >= threshold else "."

    print(f"\nTimeline (each character ~192 ms, '#' = speech, '.' = silence):")
    print(f"[{timeline}]")


def compute_dsp_metrics(audio: np.ndarray, sample_rate: int = 16000) -> dict[str, float]:
    """Extract acoustic features (Spectral Flatness, Zero-Crossing Rate, High-Frequency Energy).

    Acoustic features computed:
    1. Zero-Crossing Rate (ZCR):
       Fraction of time-domain sign changes. High for broadband friction and impact clicks.
    2. Spectral Flatness Measure (SFM / Wiener Entropy):
       Ratio of geometric mean to arithmetic mean of power spectral density.
       Near 0.0 for harmonic human voiced vowels; near 1.0 for flat broadband noise and clicks.
    3. High-Frequency Energy Ratio (HFER):
       Fraction of total power spectrum above 3000 Hz.
       Human speech has bulk energy below 2500 Hz; plastic mechanical clicks have high HF energy.
    """
    if len(audio) < 256:
        return {"sfm": 0.0, "zcr": 0.0, "hfer": 0.0}

    # Zero Crossing Rate
    zcr = float(np.mean(np.abs(np.diff(np.signbit(audio)))))

    # Power Spectrum via real FFT
    fft_vals = np.abs(np.fft.rfft(audio))
    psd = fft_vals**2 + 1e-12

    # Spectral Flatness Measure (Wiener Entropy)
    log_psd = np.log(psd)
    geo_mean = np.exp(np.mean(log_psd))
    ari_mean = np.mean(psd)
    sfm = float(geo_mean / ari_mean) if ari_mean > 0 else 0.0

    # High-Frequency Energy Ratio (energy >= 3000 Hz / total energy)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sample_rate)
    high_mask = freqs >= 3000.0
    total_energy = float(np.sum(psd))
    hfer = float(np.sum(psd[high_mask]) / total_energy) if total_energy > 0 else 0.0

    return {"sfm": sfm, "zcr": zcr, "hfer": hfer}


def is_impulsive_transient(
    audio: np.ndarray,
    sample_rate: int = 16000,
    sfm_threshold: float = 0.40,
    hfer_threshold: float = 0.40,
) -> tuple[bool, dict[str, float]]:
    """Determine whether an audio segment is an impulsive non-speech transient (e.g. keyclick, desk tap).

    Returns:
        (is_transient, metrics_dict)
    """
    metrics = compute_dsp_metrics(audio, sample_rate=sample_rate)
    # Impulsive transient: both spectral flatness and high-frequency energy ratio exceed thresholds
    is_transient = (metrics["sfm"] >= sfm_threshold) and (metrics["hfer"] >= hfer_threshold)
    return is_transient, metrics


class _BackendCaptureStream:
    """Adapter exposing a shared full-duplex AudioBackend as a blocking capture stream."""

    def __init__(self, backend: AudioBackend, *, keep_open: bool = False) -> None:
        self.backend = backend
        self.keep_open = keep_open
        self._session_cm: Any | None = None

    def __enter__(self) -> _BackendCaptureStream:
        self._session_cm = active_audio_session(self.backend, keep_open=self.keep_open)
        self._session_cm.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._session_cm is not None:
            self._session_cm.__exit__(exc_type, exc_val, exc_tb)
            self._session_cm = None

    def read(self, num_samples: int) -> tuple[np.ndarray, bool]:
        if not self.backend.is_running():
            raise EOFError("AudioBackend capture stopped")
        samples = self.backend.read_mic(num_samples, blocking=True)
        if not self.backend.is_running() and not np.any(samples):
            raise EOFError("AudioBackend capture stopped during read")
        if len(samples) < num_samples:
            samples = np.pad(samples, (0, num_samples - len(samples)))
        return samples.reshape(-1, 1), False


def _open_capture_stream(
    *,
    input_device: str | int | None = None,
    audio_stream: Any | None = None,
    audio_backend: AudioBackend | None = None,
    keep_backend_open: bool = False,
) -> tuple[Any, str, bool, bool]:
    """Open capture stream with priority: mock stream -> shared AudioBackend -> sd.InputStream."""
    use_backend_capture = (
        audio_stream is None
        and audio_backend is not None
        and audio_backend.supports_capture()
    )
    if audio_stream is not None:
        active_stream: Any = audio_stream
        active_stream.__enter__()
        return active_stream, "SimulatedAudioStream", True, False
    if use_backend_capture and audio_backend is not None:
        backend_stream = _BackendCaptureStream(audio_backend, keep_open=keep_backend_open)
        backend_stream.__enter__()
        return backend_stream, audio_backend.get_name(), True, True

    device_idx, device_name = resolve_audio_device(input_device, kind="input")
    sd_stream = sd.InputStream(
        device=device_idx,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SIZE,
    )
    try:
        sd_stream.start()
    except Exception:
        _close_capture_stream(sd_stream, is_context_stream=False)
        raise
    return sd_stream, device_name, False, False


def _close_capture_stream(active_stream: Any, *, is_context_stream: bool) -> None:
    """Cleanly stop/close a capture stream without propagating teardown errors."""
    try:
        if is_context_stream:
            active_stream.__exit__(None, None, None)
        else:
            try:
                if hasattr(active_stream, "stop"):
                    active_stream.stop()
            finally:
                if hasattr(active_stream, "close"):
                    active_stream.close()
    except Exception:
        pass


def calibrate_ambient_noise(
    duration_ms: float = DEFAULT_CALIBRATION_MS,
    input_device: str | int | None = None,
    audio_stream: Any | None = None,
    audio_backend: AudioBackend | None = None,
    keep_backend_open: bool = False,
    min_floor_rms: float = DEFAULT_MIN_ENERGY_FLOOR,
    max_floor_rms: float = DEFAULT_MAX_ENERGY_FLOOR,
) -> AmbientNoiseProfile:
    """Measure ~300 ms quiet room baseline (median + peak RMS) and compute adaptive RMS gate."""
    target_frames = max(1, math.ceil(duration_ms / 32.0))
    active_stream, _device_name, is_context_stream, _uses_backend = _open_capture_stream(
        input_device=input_device,
        audio_stream=audio_stream,
        audio_backend=audio_backend,
        keep_backend_open=keep_backend_open,
    )
    frame_rms_values: list[float] = []
    try:
        for _ in range(target_frames):
            try:
                audio_chunk, _ = active_stream.read(FRAME_SIZE)
            except (EOFError, StopIteration):
                break
            except Exception:
                break
            frame_rms_values.append(compute_frame_rms(audio_chunk))
    finally:
        _close_capture_stream(active_stream, is_context_stream=is_context_stream)

    if not frame_rms_values:
        return AmbientNoiseProfile(
            median_rms=0.0,
            peak_rms=0.0,
            min_rms=float(min_floor_rms),
            frames_measured=0,
            duration_ms=0.0,
        )

    median_rms = float(np.median(frame_rms_values))
    peak_rms = float(np.max(frame_rms_values))
    min_rms = derive_energy_floor(
        median_rms=median_rms,
        peak_rms=peak_rms,
        min_floor_rms=min_floor_rms,
        max_floor_rms=max_floor_rms,
    )
    return AmbientNoiseProfile(
        median_rms=median_rms,
        peak_rms=peak_rms,
        min_rms=min_rms,
        frames_measured=len(frame_rms_values),
        duration_ms=len(frame_rms_values) * (FRAME_SIZE / SAMPLE_RATE) * 1000.0,
    )


def finalize_stt_metrics(streaming_stt: Any | None) -> dict[str, Any]:
    """Measure only the remaining wait after streaming recognition."""
    if streaming_stt is None:
        return {"stream_text": None, "stream_stt_lat_ms": 0.0}
    start = time.perf_counter()
    # A missing final result requests full-buffer transcription in the coordinator.
    if hasattr(type(streaming_stt), "finalize_checked"):
        text, _ = streaming_stt.finalize_checked()
    else:
        text, _ = streaming_stt.finalize()
    end = time.perf_counter()
    return {"stream_text": text, "stream_stt_start": start, "stream_stt_end": end,
            "stream_stt_lat_ms": (end - start) * 1000}


def listen_and_endpoint(
    vad: SileroVAD,
    output_path: Path | None = None,
    threshold: float = 0.5,
    silence_threshold_ms: float = 500.0,
    pre_roll_ms: float = 300.0,
    min_speech_ms: float = 250.0,
    max_turn_sec: float = 15.0,
    listen_timeout_sec: float = 30.0,
    input_device: str | int | None = None,
    streaming_stt: Any | None = None,
    turn_predictor: Any | None = None,
    verbose: bool = False,
    initial_speech_frames: list[np.ndarray] | None = None,
    audio_stream: Any | None = None,
    audio_backend: AudioBackend | None = None,
    keep_backend_open: bool = False,
    min_rms: float | None = None,
    stop_event: Any | None = None,
    compact: bool = False,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Listen continuously to the microphone, capture speech with pre-roll, and detect turn end."""
    pre_roll_frames = max(1, int(pre_roll_ms / 32.0))
    base_silence_frames = max(1, int(silence_threshold_ms / 32.0))
    silence_frames_needed = base_silence_frames
    min_speech_frames = int(min_speech_ms / 32.0)
    max_speech_frames = int(max_turn_sec * (SAMPLE_RATE / FRAME_SIZE))
    max_listen_frames = int(listen_timeout_sec * (SAMPLE_RATE / FRAME_SIZE))

    pre_roll_buffer: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    speech_frames: list[np.ndarray] = []

    state = "LISTENING"  # LISTENING -> IN_SPEECH -> ENDPOINT
    silence_counter = 0
    speech_frame_count = 0
    energy_gated_frames = 0
    turn_predicted_fast = False
    turn_prediction_reason = "static_silence_cutoff"
    vad.reset()

    last_speech_time: float | None = None
    turn_start_time: float | None = None

    # Pre-Roll Carryover (Stage 18.3B): Seed speech from previous turn collision / barge-in
    if initial_speech_frames:
        state = "IN_SPEECH"
        now_init = time.perf_counter()
        speech_frame_count = len(initial_speech_frames)
        turn_start_time = now_init - (speech_frame_count * (FRAME_SIZE / SAMPLE_RATE))
        last_speech_time = now_init
        speech_frames.extend(initial_speech_frames)
        if streaming_stt is not None:
            streaming_stt.reset()
            for init_frame in initial_speech_frames:
                streaming_stt.feed_frame(init_frame)
        if verbose:
            print(
                f"\n\033[32m>>> Speech detected (resumed from collision with {speech_frame_count} pre-roll frames)! Speak now...\033[0m"
            )
        elif not compact:
            print("\n\033[32m>>> Speech detected! Speak now...\033[0m")

    active_stream, device_name, is_context_stream, use_backend_capture = _open_capture_stream(
        input_device=input_device,
        audio_stream=audio_stream,
        audio_backend=audio_backend,
        keep_backend_open=keep_backend_open,
    )

    if verbose:
        print(f"\nListening on: {device_name}")
        print(f"Waiting for you to speak... (timeout: {listen_timeout_sec:g}s)")
        rms_info = f", min_rms={min_rms:.4f}" if min_rms is not None else ""
        print(
            f"[Settings: threshold={threshold}, silence_cutoff={silence_threshold_ms:.0f}ms, "
            f"pre_roll={pre_roll_ms:.0f}ms{rms_info}]"
        )
    elif compact:
        print("\nListening…", flush=True)
    else:
        print(f"\n\033[1;36m🎤 Listening on: {device_name}...\033[0m")

    max_rebinds = 3
    rebind_count = 0

    try:
        listen_frame_count = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                audio_chunk, _ = active_stream.read(FRAME_SIZE)
            except (EOFError, StopIteration):
                break
            except Exception as stream_err:
                if use_backend_capture:
                    print(f"\n\033[1;91m❌ [AUDIO DISCONNECT] Shared backend capture error: {stream_err}\033[0m")
                    if speech_frames:
                        break
                    return None

                print(f"[AUDIO DISCONNECT] Microphone read failed: {stream_err}")
                _close_capture_stream(active_stream, is_context_stream=is_context_stream)
                active_stream = None
                while rebind_count < max_rebinds:
                    if stop_event is not None and stop_event.is_set():
                        break
                    rebind_count += 1
                    try:
                        active_stream, name, is_context_stream, _ = _open_capture_stream()
                    except (sd.PortAudioError, RuntimeError, ValueError, OSError) as err:
                        print(f"[AUDIO ROUTING] Microphone retry {rebind_count} failed: {err}")
                        if rebind_count < max_rebinds:
                            time.sleep(0.1)
                        continue
                    print(f"[AUDIO ROUTING] Reconnected to {name}")
                    break
                if active_stream is None:
                    break
                continue
            chunk_flat = audio_chunk.flatten()
            now = time.perf_counter()
            prob = vad.step(chunk_flat)
            frame_rms = compute_frame_rms(chunk_flat) if min_rms is not None else 0.0

            if state == "LISTENING":
                listen_frame_count += 1
                pre_roll_buffer.append(chunk_flat)

                onset_energy_ok = (min_rms is None) or (frame_rms >= min_rms)
                if prob >= threshold and onset_energy_ok:
                    state = "IN_SPEECH"
                    turn_start_time = now
                    last_speech_time = now
                    speech_frame_count = 1
                    silence_counter = 0
                    speech_frames.extend(pre_roll_buffer)
                    if streaming_stt is not None:
                        streaming_stt.reset()
                        for pr_frame in pre_roll_buffer:
                            streaming_stt.feed_frame(pr_frame)
                    if verbose:
                        rms_note = f", RMS: {frame_rms:.4f}" if min_rms is not None else ""
                        print(f"\n>>> Speech detected! (VAD prob: {prob:.2f}{rms_note}) - Speak now...")
                    elif not compact:
                        print("\n\033[32m>>> Speech detected! Speak now...\033[0m")
                elif prob >= threshold and not onset_energy_ok:
                    energy_gated_frames += 1
                    if listen_frame_count >= max_listen_frames:
                        print(f"\nNo speech detected within {listen_timeout_sec:g} seconds. Exiting.")
                        return None
                elif listen_frame_count >= max_listen_frames:
                    print(f"\nNo speech detected within {listen_timeout_sec:g} seconds. Exiting.")
                    return None

            elif state == "IN_SPEECH":
                speech_frames.append(chunk_flat)
                if streaming_stt is not None:
                    streaming_stt.feed_frame(chunk_flat)

                continue_energy_ok = (min_rms is None) or (frame_rms >= (min_rms * 0.75))
                if prob >= threshold and continue_energy_ok:
                    # A prediction describes only the pause that produced it.
                    silence_frames_needed = base_silence_frames
                    turn_predicted_fast = False
                    turn_prediction_reason = "static_silence_cutoff"
                    speech_frame_count += 1
                    silence_counter = 0
                    last_speech_time = now
                else:
                    silence_counter += 1
                    if silence_counter == 4 and streaming_stt is not None:
                        # Eager pause pre-dispatch (~128 ms into pause)
                        streaming_stt.trigger_pause()

                    # Dynamic turn prediction evaluation at ~256 ms of silence
                    if (
                        turn_predictor is not None
                        and streaming_stt is not None
                        and silence_counter >= 8
                        and not turn_predicted_fast
                    ):
                        partial_txt = streaming_stt.get_partial_transcript()
                        is_complete, _, reason = turn_predictor.evaluate_turn(
                            partial_txt, speech_frames
                        )
                        if is_complete:
                            silence_frames_needed = min(
                                base_silence_frames, max(silence_counter, turn_predictor.get_frames_needed(True))
                            )
                            turn_predicted_fast = True
                            turn_prediction_reason = reason

                # Check if silence threshold has elapsed
                if silence_counter >= silence_frames_needed:
                    decision_time = now
                    if speech_frame_count >= min_speech_frames:
                        captured_audio = np.concatenate(speech_frames)

                        # DSP Transient Discriminator (Stage 18.2A)
                        is_transient, dsp_metrics = is_impulsive_transient(captured_audio, sample_rate=SAMPLE_RATE)
                        if is_transient:
                            print(
                                f"\033[33m>>> Transient noise filtered "
                                f"(SFM={dsp_metrics['sfm']:.2f}, HFER={dsp_metrics['hfer']:.2f}); listening resumed...\033[0m"
                            )
                            if verbose:
                                print(f"    [DSP Debug] ZCR={dsp_metrics['zcr']:.3f}, frames={speech_frame_count}")
                            state = "LISTENING"
                            speech_frames.clear()
                            pre_roll_buffer.clear()
                            speech_frame_count = 0
                            silence_counter = 0
                            silence_frames_needed = base_silence_frames
                            turn_predicted_fast = False
                            turn_prediction_reason = "static_silence_cutoff"
                            if streaming_stt is not None:
                                streaming_stt.reset()
                            continue

                        state = "ENDPOINT"
                        endpoint_delay_ms = (decision_time - (last_speech_time or decision_time)) * 1000.0
                        total_speech_sec = len(captured_audio) / SAMPLE_RATE

                        # Finalize streaming STT if active
                        stream_metrics = finalize_stt_metrics(streaming_stt)

                        if not compact:
                            print("\033[33m>>> End of speech detected (silence threshold elapsed)!\033[0m")
                        if verbose:
                            print(f"\n--- Turn Endpoint Metrics ---")
                            print(f"Spoken audio duration: {total_speech_sec:.2f} s ({len(speech_frames)} frames)")
                            print(f"Endpointing decision delay: {endpoint_delay_ms:.2f} ms")
                            print(f"Speech frames detected: {speech_frame_count} ({speech_frame_count * 0.032:.2f} s active speech)")

                        if output_path is not None:
                            output_path.parent.mkdir(parents=True, exist_ok=True)
                            pcm16 = (captured_audio * 32767.0).clip(-32768, 32767).astype(np.int16)
                            with wave.open(str(output_path), "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(SAMPLE_RATE)
                                wf.writeframes(pcm16.tobytes())
                            if verbose:
                                print(f"Saved turn audio: {output_path}")

                        return captured_audio, {
                            "audio_duration_sec": total_speech_sec,
                            "endpoint_delay_ms": endpoint_delay_ms,
                            "speech_frames": speech_frame_count,
                            "t_speech_start": turn_start_time,
                            "t_last_speech": last_speech_time or decision_time,
                            "t_decision": decision_time,
                            **stream_metrics,
                            "turn_predicted_fast": turn_predicted_fast,
                            "turn_prediction_reason": turn_prediction_reason,
                            "min_rms": min_rms,
                            "energy_gated_frames": energy_gated_frames,
                        }
                    else:
                        # Brief transient noise (<250 ms) -> discard and continue listening
                        print("\n[Ignored brief noise < min duration; resuming listening...]")
                        state = "LISTENING"
                        speech_frames.clear()
                        pre_roll_buffer.clear()
                        silence_counter = 0
                        speech_frame_count = 0
                        silence_frames_needed = base_silence_frames
                        turn_predicted_fast = False
                        turn_prediction_reason = "static_silence_cutoff"
                        if streaming_stt is not None:
                            streaming_stt.reset()

                elif len(speech_frames) >= max_speech_frames:
                    print(f"\n>>> Reached maximum speech duration ({max_turn_sec:g}s). Finalizing turn.")
                    decision_time = now
                    endpoint_delay_ms = 0.0
                    total_speech_sec = len(speech_frames) * FRAME_SIZE / SAMPLE_RATE
                    captured_audio = np.concatenate(speech_frames)

                    stream_metrics = finalize_stt_metrics(streaming_stt)

                    if output_path is not None:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        pcm16 = (captured_audio * 32767.0).clip(-32768, 32767).astype(np.int16)
                        with wave.open(str(output_path), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(SAMPLE_RATE)
                            wf.writeframes(pcm16.tobytes())
                        print(f"Saved turn audio: {output_path}")

                    return captured_audio, {
                        "audio_duration_sec": total_speech_sec,
                        "endpoint_delay_ms": endpoint_delay_ms,
                        "speech_frames": speech_frame_count,
                        "t_speech_start": turn_start_time,
                        "t_last_speech": last_speech_time or decision_time,
                        "t_decision": decision_time,
                        **stream_metrics,
                        "min_rms": min_rms,
                        "energy_gated_frames": energy_gated_frames,
                    }

        if speech_frames:
            decision_time = time.perf_counter()
            captured_audio = np.concatenate(speech_frames)
            total_speech_sec = len(captured_audio) / SAMPLE_RATE

            stream_metrics = finalize_stt_metrics(streaming_stt)

            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                pcm16 = (captured_audio * 32767.0).clip(-32768, 32767).astype(np.int16)
                with wave.open(str(output_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(pcm16.tobytes())

            return captured_audio, {
                "audio_duration_sec": total_speech_sec,
                "endpoint_delay_ms": 0.0,
                "speech_frames": len(speech_frames),
                "t_speech_start": turn_start_time,
                "t_last_speech": last_speech_time or decision_time,
                "t_decision": decision_time,
                **stream_metrics,
                "turn_predicted_fast": turn_predicted_fast,
                "turn_prediction_reason": turn_prediction_reason,
                "min_rms": min_rms,
                "energy_gated_frames": energy_gated_frames,
            }

        return None
    finally:
        if active_stream is not None:
            _close_capture_stream(active_stream, is_context_stream=is_context_stream)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Voice Activity Detection and turn endpointing using Silero VAD."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="path to 16 kHz WAV file to analyze offline",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="listen live to the microphone and capture one speech turn using VAD endpointing",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("recordings/processed/vad_captured_turn.wav"),
        help="output WAV path for captured speech turn (default: recordings/processed/vad_captured_turn.wav)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="VAD speech probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--silence-ms",
        type=float,
        default=500.0,
        help="continuous silence in milliseconds to declare turn completion (default: 500 ms)",
    )
    parser.add_argument(
        "--pre-roll-ms",
        type=float,
        default=300.0,
        help="audio pre-roll in milliseconds to retain before speech onset (default: 300 ms)",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=None,
        help="explicit minimum RMS energy floor gate alongside VAD (skips startup calibration)",
    )
    parser.add_argument(
        "--calibrate-ambient",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="measure ~300 ms room baseline before listening to adapt minimum RMS gate (default: True)",
    )
    parser.add_argument(
        "--test-dsp",
        action="store_true",
        help="run automated self-tests for DSP transient discriminator & ambient noise calibration",
    )
    return parser.parse_args()


def run_dsp_self_tests() -> bool:
    """Automated verification suite for DSP Transient Discriminator (Stage 18.2A)."""
    print("\n--- Running DSP Transient Discriminator Self-Tests ---")

    # Test 1: Voiced Harmonic Speech (150 Hz harmonic tone)
    t = np.linspace(0, 0.5, 8000, endpoint=False)
    speech = (
        0.6 * np.sin(2 * np.pi * 150 * t)
        + 0.3 * np.sin(2 * np.pi * 300 * t)
        + 0.4 * np.sin(2 * np.pi * 800 * t)
        + 0.2 * np.sin(2 * np.pi * 1200 * t)
    ).astype(np.float32)
    is_tr, m = is_impulsive_transient(speech)
    assert not is_tr, f"Expected voiced speech NOT to be transient, got {is_tr} with {m}"
    print(f"  [Pass 1/6] Voiced speech correctly classified as speech (SFM={m['sfm']:.4f}, HFER={m['hfer']:.4f})")

    # Test 2: Keystroke Click Impulses
    clicks = np.zeros(8000, dtype=np.float32)
    for pos in [1000, 3000, 5000]:
        clicks[pos : pos + 100] = np.random.randn(100) * np.exp(-np.linspace(0, 5, 100))
    is_tr, m = is_impulsive_transient(clicks)
    assert is_tr, f"Expected keystroke clicks to be transient, got {is_tr} with {m}"
    print(f"  [Pass 2/6] Mechanical keystrokes correctly identified as transient (SFM={m['sfm']:.4f}, HFER={m['hfer']:.4f})")

    # Test 3: White Noise / Environmental Hiss
    noise = (np.random.randn(8000) * 0.05).astype(np.float32)
    is_tr, m = is_impulsive_transient(noise)
    assert is_tr, f"Expected white noise to be transient/noise, got {is_tr} with {m}"
    print(f"  [Pass 3/6] High-frequency white noise correctly identified as non-speech (SFM={m['sfm']:.4f}, HFER={m['hfer']:.4f})")

    # Test 4: Real User Spoken Audio File (if present)
    real_sample = Path("recordings/processed/turn_1_user.wav")
    if real_sample.exists():
        samples, sr = load_pcm16_wav(real_sample)
        is_tr, m = is_impulsive_transient(samples.flatten(), sample_rate=sr)
        assert not is_tr, f"Expected real user speech NOT to be transient, got {is_tr} with {m}"
        print(f"  [Pass 4/6] Real user spoken audio correctly classified as speech (SFM={m['sfm']:.4f}, HFER={m['hfer']:.4f})")
    else:
        print("  [Pass 4/6] Real sample skipped (not present); synthetic checks complete.")

    # Test 5: Startup ~300ms Ambient Noise Calibration (Median + Peak + Outlier Guard)
    class _FrameListStream:
        def __init__(self, frames: list[np.ndarray]) -> None:
            self._frames = list(frames)
            self._idx = 0

        def __enter__(self) -> _FrameListStream:
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        def read(self, num_samples: int) -> tuple[np.ndarray, bool]:
            if self._idx >= len(self._frames):
                raise EOFError
            f = self._frames[self._idx]
            self._idx += 1
            return f.reshape(-1, 1), False

    t_frame = np.linspace(0.0, FRAME_SIZE / SAMPLE_RATE, FRAME_SIZE, endpoint=False, dtype=np.float32)
    hvac_hum = (0.009 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 120.0 * t_frame)).astype(np.float32)
    ambient_frames = [hvac_hum.copy() for _ in range(10)]
    ambient_frames[4] = (0.20 * np.sin(2.0 * np.pi * 440.0 * t_frame)).astype(np.float32)  # startup bump outlier
    prof = calibrate_ambient_noise(duration_ms=300.0, audio_stream=_FrameListStream(ambient_frames))
    assert prof.frames_measured == 10 and 280.0 <= prof.duration_ms <= 350.0
    assert 0.008 <= prof.median_rms <= 0.011
    assert prof.min_rms > prof.median_rms and prof.min_rms <= DEFAULT_MAX_ENERGY_FLOOR
    print(
        f"  [Pass 5/6] Ambient calibration baseline verified "
        f"(median={prof.median_rms:.4f}, peak={prof.peak_rms:.4f}, gate={prof.min_rms:.4f})"
    )

    # Test 6: Energy Floor Gate Suppresses Distant Murmur Without Dropping Real Voice
    class _ProbVad(SileroVAD):
        def __init__(self) -> None:
            pass

        def reset(self) -> None:
            pass

        def step(self, chunk: np.ndarray) -> float:
            return 0.90 if compute_frame_rms(chunk) > 0.002 else 0.05

    murmur = (0.007 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 220.0 * t_frame)).astype(np.float32)
    voice_sig = (0.045 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 220.0 * t_frame)).astype(np.float32)
    silence = np.zeros(FRAME_SIZE, dtype=np.float32)

    gated_res = listen_and_endpoint(
        vad=_ProbVad(),
        threshold=0.50,
        silence_threshold_ms=200.0,
        min_speech_ms=160.0,
        listen_timeout_sec=1.0,
        audio_stream=_FrameListStream([murmur] * 12),
        min_rms=prof.min_rms,
    )
    assert gated_res is None, "Sub-floor murmur must not trigger speech capture!"

    speech_mix = [murmur] * 8 + [voice_sig] * 10 + [murmur] * 10 + [silence] * 10
    speech_res = listen_and_endpoint(
        vad=_ProbVad(),
        threshold=0.50,
        silence_threshold_ms=200.0,
        min_speech_ms=160.0,
        listen_timeout_sec=2.0,
        audio_stream=_FrameListStream(speech_mix),
        min_rms=prof.min_rms,
    )
    assert speech_res is not None
    assert speech_res[1].get("energy_gated_frames", 0) >= 8
    assert speech_res[1].get("speech_frames", 0) >= 8
    print("  [Pass 6/6] Adaptive RMS energy gate suppressed murmur & preserved close speech cleanly.")

    print("\n--- All DSP Transient & Ambient Noise Self-Tests Passed Cleanly! ---")
    return True


def main() -> None:
    args = parse_args()

    if args.test_dsp:
        run_dsp_self_tests()
        return

    vad = SileroVAD(DEFAULT_VAD_MODEL)

    if args.file is not None:
        if not args.file.is_file():
            raise SystemExit(f"Audio file not found: {args.file}")
        analyze_file(args.file, vad, threshold=args.threshold)
        return

    if args.listen:
        active_min_rms = args.min_rms
        if active_min_rms is None and args.calibrate_ambient:
            profile = calibrate_ambient_noise(duration_ms=DEFAULT_CALIBRATION_MS)
            active_min_rms = profile.min_rms
            print(
                f"Ambient noise baseline: median={profile.median_rms:.4f}, peak={profile.peak_rms:.4f} "
                f"-> min_rms gate={active_min_rms:.4f}"
            )
        listen_and_endpoint(
            vad,
            output_path=args.output,
            threshold=args.threshold,
            silence_threshold_ms=args.silence_ms,
            pre_roll_ms=args.pre_roll_ms,
            min_rms=active_min_rms,
        )
        return

    # If neither flag passed, default to showing help or running a demo on a recorded file
    print("Provide either --file <path_to_wav> to inspect an audio clip, or --listen to capture live speech.")
    print("Run with --help for all available options.")


if __name__ == "__main__":
    main()
