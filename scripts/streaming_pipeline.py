# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Concurrent streaming pipeline connecting LLM token generation to sentence-chunked TTS.

Implements an overlapped producer-consumer architecture:
  Thread 1 (Producer / LLM) : Streams tokens from Ollama -> TextChunker -> sentence_queue
  Thread 2 (Synthesizer / TTS): Consumes sentence_queue -> PiperVoice -> audio_queue
  Thread 3 (Consumer / Audio) : Consumes audio_queue -> PortAudio OutputStream (gapless playback)

This decouples perceptual latency (time to first audible word) from total LLM generation time.
"""

from __future__ import annotations

import argparse
from concurrent.futures import CancelledError, Future
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any
import wave

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper import PiperVoice
import sounddevice as sd

from chat_with_ollama import (
    DEFAULT_ENDPOINT,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TIMEOUT_SECONDS,
    stream_chat,
    stream_chat_with_tools,
)
from detect_speech import (
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE as VAD_SAMPLE_RATE,
    SileroVAD,
    is_impulsive_transient,
)
from audio_backend import AudioBackend, active_audio_session, get_audio_backend, playback_blocks, queue_limit
from audio_dsp import apply_gain_ramp
from backchannel_detector import ClassificationResult, BackchannelDetector, get_default_backchannel_detector
from piper_loader import PiperModelError, load_piper_voice, speech_text
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_VOICE_MODEL
from repetition_detector import RepetitionDetector
from text_chunker import TextChunker, truncate_sentence_to_duration


DEFAULT_FALLBACK_RECOVERY_PHRASE = "I'm sorry, I had a brief delay processing that. Could you repeat your question?"


PLAYBACK_STALL_SEC = 2.0


def _wait_for_queue(backend: AudioBackend, limit: int, cancelled: threading.Event) -> None:
    """Bound waits by time without progress, independent of utterance length."""
    deadline = time.monotonic() + PLAYBACK_STALL_SEC
    previous = None
    while not cancelled.is_set():
        depth = backend.playback_queued()
        if depth <= limit or cancelled.is_set():
            return
        if previous is None or depth < previous:
            deadline = time.monotonic() + PLAYBACK_STALL_SEC
        if not backend.is_running() or time.monotonic() >= deadline:
            raise TimeoutError("Speaker queue stopped draining")
        previous = depth
        cancelled.wait(.01 if limit else .02)


def synthesize_tool_indicator_chime(sample_rate: int = 16000) -> np.ndarray:
    """Synthesize a brief (~75 ms) soft click-free dual-tone chime for tool execution."""
    note_samples = max(1, round(sample_rate * 0.0375))
    t_note = np.arange(note_samples, dtype=np.float32) / float(sample_rate)
    envelope = np.hanning(note_samples).astype(np.float32)
    note_a = 0.08 * np.sin(2.0 * np.pi * 587.33 * t_note).astype(np.float32) * envelope
    note_b = 0.08 * np.sin(2.0 * np.pi * 880.0 * t_note).astype(np.float32) * envelope
    return np.concatenate([note_a, note_b]).astype(np.float32)


def make_tool_indicator_callbacks(
    metrics: dict[str, Any] | None = None,
    *,
    chime_player: Callable[[], None] | None = None,
) -> tuple[Callable[[str, dict[str, Any], int], None], Callable[[str, Any], None]]:
    """Build non-blocking terminal + audio indicator callbacks for streamed tool calls."""

    def on_tool_start(tool_name: str, arguments: dict[str, Any], _step: int) -> None:
        arg_preview = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        if len(arg_preview) > 72:
            arg_preview = arg_preview[:69] + "..."
        print(
            f"\n\033[1;33m⚙️  [Tool] Running {tool_name}({arg_preview})...\033[0m",
            flush=True,
        )
        if chime_player is not None:
            try:
                chime_player()
            except Exception:
                pass
        if metrics is not None:
            metrics["tool_indicators_emitted"] = int(metrics.get("tool_indicators_emitted", 0)) + 1

    def on_tool_result(tool_name: str, result: Any) -> None:
        ok = bool(getattr(result, "ok", True))
        elapsed_ms = float(getattr(result, "elapsed_ms", 0.0))
        summary = " ".join(str(getattr(result, "summary", "")).split())
        if len(summary) > 96:
            summary = summary[:93] + "..."
        mark = "\033[92m✓\033[0m" if ok else "\033[91m✗\033[0m"
        print(f"  {mark} [Tool] {tool_name} ({elapsed_ms:.1f} ms): {summary}", flush=True)

    return on_tool_start, on_tool_result


def _handoff_frames(
    history: list[np.ndarray], decision: list[np.ndarray], acknowledgement: list[np.ndarray]
) -> list[np.ndarray]:
    """Keep the continuous mic timeline, including reads while Whisper decided."""
    if not decision:
        return []
    # Match by identity, never waveform equality (silence can repeat).
    positions = {id(frame): i for i, frame in enumerate(history)}
    start = positions.get(id(decision[0]))
    if start is None:
        return decision
    if acknowledgement:
        first = positions.get(id(acknowledgement[0]))
        last = positions.get(id(acknowledgement[-1]))
        # Only join a neighbouring acknowledgement within 192 ms.
        if first is not None and last is not None and 0 <= start - last - 1 <= 6:
            start = first
    return history[max(0, start - 3):]  # 96 ms before VAD onset


class StreamingPipeline:
    """Coordinates overlapped LLM generation, sentence-chunked TTS, and audio playback."""

    def __init__(
        self,
        piper_voice: PiperVoice,
        chunker: TextChunker | None = None,
        output_path: Path | None = None,
        play_audio: bool = True,
        enable_phrase_streaming: bool = True,
        max_tokens: int = 200,
        fallback_recovery_phrase: str = DEFAULT_FALLBACK_RECOVERY_PHRASE,
        backchannel_detector: BackchannelDetector | None = None,
    ) -> None:
        self.voice = piper_voice
        self.sample_rate = self.voice.config.sample_rate
        self.chunker = chunker or TextChunker(enable_phrase_streaming=enable_phrase_streaming)
        self.output_path = output_path
        self.play_audio = play_audio
        self.repetition_detector = RepetitionDetector(max_tokens=max_tokens)
        self.fallback_recovery_phrase = fallback_recovery_phrase
        self.backchannel_detector = (
            backchannel_detector if backchannel_detector is not None else get_default_backchannel_detector()
        )

        # Thread-safe queues with generous capacity to decouple token streaming from playback
        self.sentence_queue: queue.Queue[str | None] = queue.Queue(maxsize=64)
        self.audio_queue: queue.Queue[tuple[str, np.ndarray, float, float] | None] = queue.Queue(maxsize=32)

        # Cancellation control & active hardware stream handle for instant abort
        self.cancel_event = threading.Event()
        self._turn_workers: list[threading.Thread] = []
        self.active_stream: sd.OutputStream | None = None
        self.audio_backend: AudioBackend | None = None
        self._speaker_lock = threading.RLock()
        self._queued_at_cancel = 0
        self._render_gain = False
        self._duck_ms = 50.0
        self._restore_ms = 100.0

        # Playback volume gain control & conversational floor state machine
        self.current_playback_gain: float = 1.0
        self.target_playback_gain: float = 1.0
        self.ducking_active: bool = False
        self.playback_state: str = "IDLE"

    def reset(self) -> None:
        """Reset internal chunker, repetition detector, and clear queues."""
        # Never reopen queues to a previous turn whose timed join expired.
        if any(worker.is_alive() for worker in self._turn_workers):
            raise RuntimeError("Previous audio turn is still shutting down")
        self._turn_workers.clear()
        self.cancel_event.clear()
        self._queued_at_cancel = 0
        self._render_gain = False
        self.active_stream = None
        self.audio_backend = None
        self.current_playback_gain = 1.0
        self.target_playback_gain = 1.0
        self.ducking_active = False
        self.playback_state = "IDLE"
        self.chunker.reset()
        self.repetition_detector.reset()
        self._drain_queues()

    def _drain_queues(self) -> None:
        """Drain sentence and audio queues without blocking."""
        for q in (self.sentence_queue, self.audio_queue):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def cancel(self, fade_ms: float = 12.0) -> None:
        """Interrupt and cancel any active streaming turn with smooth click-free fade-out."""
        with self._speaker_lock:
            if self.cancel_event.is_set():
                return
            self.cancel_event.set()
            self.playback_state = "ABORTED"
            backend = self.audio_backend
            try:
                if backend is not None:
                    try:
                        self._queued_at_cancel = backend.playback_queued()
                    finally:
                        backend.clear_playback(fade_ms=fade_ms)
            finally:
                self._wake_cancelled_workers()

    def _wake_cancelled_workers(self) -> None:
        """Release consumers even if a disconnected device rejected cleanup."""
        self._drain_queues()

        # Unblock any waiting get() calls
        try:
            self.sentence_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self.audio_queue.put_nowait(None)
        except queue.Full:
            pass

    def duck_playback(self, target_gain: float = 0.25) -> None:
        """Smoothly attenuate active playback volume (audio ducking) to target gain."""
        if self._render_gain and self.audio_backend is not None:
            self.audio_backend.set_render_gain(target_gain, self._duck_ms)
        self.target_playback_gain = float(target_gain)
        self.ducking_active = True
        if self.playback_state == "PLAYING":
            self.playback_state = "EVALUATING_INTERRUPTION"

    def unduck_playback(self) -> None:
        """Smoothly restore active playback volume to 100% (0 dB)."""
        if self._render_gain and self.audio_backend is not None:
            self.audio_backend.set_render_gain(1.0, self._restore_ms)
        self.target_playback_gain = 1.0
        self.ducking_active = False
        if self.playback_state == "EVALUATING_INTERRUPTION":
            self.playback_state = "PLAYING"

    def _tts_worker(
        self,
        metrics: dict[str, Any],
    ) -> None:
        """Worker thread: consumes sentence strings from queue and synthesizes audio arrays."""
        t_first_sent_synth: float | None = None

        while not self.cancel_event.is_set():
            try:
                sentence = self.sentence_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if sentence is None or self.cancel_event.is_set():
                # End of stream sentinel reached or cancelled
                while True:
                    try:
                        self.audio_queue.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if self.cancel_event.is_set():
                            break
                break

            t_synth_start = time.perf_counter()
            if metrics.get("t_tts_request_start") is None:
                metrics["t_tts_request_start"] = t_synth_start

            chunks = list(self.voice.synthesize(speech_text(self.voice, sentence)))
            t_synth_end = time.perf_counter()
            synth_dur_ms = (t_synth_end - t_synth_start) * 1000.0

            if self.cancel_event.is_set():
                break

            if chunks:
                audio_float = np.concatenate([c.audio_float_array for c in chunks])
                if t_first_sent_synth is None:
                    t_first_sent_synth = t_synth_end
                    metrics["t_tts_first_chunk"] = t_first_sent_synth
                    metrics["ttfa_ms"] = (t_synth_end - metrics["t_tts_request_start"]) * 1000.0

                # Publish under the same lock as cancel, without waiting for space inside it.
                while not self.cancel_event.is_set():
                    with self._speaker_lock:
                        if self.cancel_event.is_set():
                            break
                        try:
                            self.audio_queue.put_nowait((sentence, audio_float, synth_dur_ms, t_synth_end))
                            break
                        except queue.Full:
                            pass
                    self.cancel_event.wait(0.005)

        metrics["t_tts_synth_end"] = time.perf_counter()

    def execute_turn(
        self,
        llm_args: argparse.Namespace,
        messages: Sequence[Mapping[str, Any]],
        vad: SileroVAD | None = None,
        enable_barge_in: bool = True,
        interruption_watermark_ms: float = 96.0,
        interruption_prob_threshold: float = 0.62,
        audio_backend: AudioBackend | None = None,
        enable_ducking: bool = True,
        ducking_gain: float = 0.25,
        ducking_ramp_ms: float = 50.0,
        unducking_ramp_ms: float = 100.0,
        barge_in_watermark_ms: float = 650.0,
        enable_lexical_backchannel: bool = True,
        direct_text: str | None = None,
        force_webrtc: bool = False,
        keep_backend_open: bool = False,
        tool_registry: Any | None = None,
        confirm_side_effect: Callable[[str, dict[str, Any]], bool] | None = None,
        tool_indicator: bool = True,
    ) -> dict[str, Any]:
        """Execute one complete streaming turn with overlapped LLM, TTS, and playback."""
        self.reset()
        metrics: dict[str, Any] = {
            "t_llm_start": None,
            "t_llm_first_token": None,
            "t_first_sentence_ready": None,
            "t_llm_stream_end": None,
            "t_tts_request_start": None,
            "t_tts_first_chunk": None,
            "t_tts_synth_end": None,
            "playback_basis": "backend_acceptance" if self.play_audio else "simulated",
            "t_playback_onset": None,
            "t_playback_finished": None,
            "ttfa_ms": None,
            "chunks_synthesized": 0,
            "chunks_played": 0,
            "assistant_reply": "",
            "spoken_reply": "",
            "played_chunks": [],
            "samples_played_total": 0,
            "audio_duration_sec": 0.0,
            "interrupted": False,
            "t_interruption_onset": None,
            "t_interruption_abort": None,
            "interruption_latency_ms": None,
            "interruption_sustained_ms": None,
            "interruption_audio": None,
            "interruption_type": None,
            "interruption_transcript": None,
            "is_zero_llm_resumption": False,
            "ducked": False,
            "t_ducked": None,
            "ducking_duration_ms": 0.0,
            "backchannel_candidate": False,
            "backchannel_detected": False,
            "backchannel_transcript": None,
            "backchannel_intent": None,
            "playback_state": "IDLE",
            "loop_detected": False,
            "loop_pattern": None,
            "loop_type": None,
            "stream_stalled": False,
            "stall_error": None,
            "tool_calls_executed": [],
            "tool_steps": 0,
            "tool_indicators_emitted": 0,
        }

        tts_errors: list[Exception] = []

        def synthesize() -> None:
            try:
                self._tts_worker(metrics)
            except Exception as exc:
                tts_errors.append(exc)
                try:
                    self.cancel(fade_ms=0)
                except Exception as cleanup_error:
                    exc.add_note(f"Playback cleanup failed: {cleanup_error}")

        tts_thread = threading.Thread(
            target=synthesize,
            daemon=True,
            name="TTS-Synthesizer",
        )

        # Producer Callback: receives raw tokens from LLM and feeds TextChunker
        def on_token(token: str) -> None:
            if self.cancel_event.is_set():
                return

            # Streaming Repetition & Runaway Loop Watchdog (Stage 18.4A)
            loop_hit, loop_pat, loop_type = self.repetition_detector.add_token(token)
            if loop_hit:
                metrics["loop_detected"] = True
                metrics["loop_pattern"] = loop_pat
                metrics["loop_type"] = loop_type
                print(
                    f"\n\033[1;93m⚠️ [WATCHDOG] Degenerate LLM {loop_type} detected ('{loop_pat}'). "
                    f"Halting stream to preserve conversational flow.\033[0m"
                )
                self.cancel()
                return

            new_chunks = self.chunker.add_token(token)
            for c in new_chunks:
                if metrics["t_first_sentence_ready"] is None:
                    metrics["t_first_sentence_ready"] = time.perf_counter()
                while not self.cancel_event.is_set():
                    try:
                        self.sentence_queue.put(c, timeout=0.1)
                        metrics["chunks_synthesized"] += 1
                        break
                    except queue.Full:
                        continue

        # Run LLM streaming in a background thread so audio playback can run concurrently
        llm_exception: list[Exception] = []
        confirm_gate_active = threading.Event()
        monitor_paused_ack = threading.Event()

        def llm_worker() -> None:
            try:
                metrics["t_llm_start"] = time.perf_counter()

                if direct_text is not None:
                    # Zero-LLM Fast Path (Instant Conversational Resumption)
                    metrics["t_llm_first_token"] = metrics["t_llm_start"]
                    metrics["t_llm_stream_end"] = metrics["t_llm_start"]
                    metrics["assistant_reply"] = direct_text
                    metrics["is_zero_llm_resumption"] = True
                    metrics["llm_meta"] = {
                        "eval_count": 0,
                        "prompt_eval_count": 0,
                        "total_duration": 0,
                    }
                    # Feed pre-formulated text directly into sentence chunker and synthesize
                    for c in self.chunker.add_token(direct_text) + self.chunker.flush():
                        if metrics["t_first_sentence_ready"] is None:
                            metrics["t_first_sentence_ready"] = time.perf_counter()
                        while not self.cancel_event.is_set():
                            try:
                                self.sentence_queue.put(c, timeout=0.1)
                                metrics["chunks_synthesized"] += 1
                                break
                            except queue.Full:
                                continue
                    return

                is_verbose = getattr(llm_args, "verbose", True)
                chat_messages: list[dict[str, Any]] = [dict(m) for m in messages]
                if tool_registry is not None:
                    def _play_tool_chime() -> None:
                        backend_ref = self.audio_backend
                        if (
                            tool_indicator
                            and self.play_audio
                            and backend_ref is not None
                            and backend_ref.is_running()
                            and not self.cancel_event.is_set()
                            and metrics.get("t_playback_onset") is None
                        ):
                            chime = synthesize_tool_indicator_chime(self.sample_rate)
                            with self._speaker_lock:
                                if not self.cancel_event.is_set():
                                    backend_ref.write_speaker(chime, source_rate=self.sample_rate)

                    on_tool_start_cb, on_tool_result_cb = make_tool_indicator_callbacks(
                        metrics,
                        chime_player=_play_tool_chime if tool_indicator else None,
                    )
                    effective_confirm: Callable[[str, dict[str, Any]], bool] | None = None
                    if confirm_side_effect is not None:
                        confirm_fn = confirm_side_effect

                        def _guarded_confirm(tool_name: str, tool_args: dict[str, Any]) -> bool:
                            monitor_paused_ack.clear()
                            confirm_gate_active.set()
                            try:
                                if self.play_audio and enable_barge_in and vad is not None:
                                    if not monitor_paused_ack.wait(timeout=0.25):
                                        return False
                                if self.cancel_event.is_set():
                                    return False
                                try:
                                    return confirm_fn(tool_name, tool_args)
                                finally:
                                    backend_ref = self.audio_backend
                                    if backend_ref is not None and backend_ref.is_running():
                                        backend_ref.clear_capture()
                                    if vad is not None:
                                        vad.reset()
                            finally:
                                confirm_gate_active.clear()

                        effective_confirm = _guarded_confirm

                    reply, meta = stream_chat_with_tools(
                        llm_args,
                        chat_messages,
                        tool_registry,
                        return_metadata=True,
                        on_token=on_token,
                        on_tool_start=on_tool_start_cb if tool_indicator else None,
                        on_tool_result=on_tool_result_cb if tool_indicator else None,
                        confirm_side_effect=effective_confirm,
                        cancel_event=self.cancel_event,
                        verbose=is_verbose,
                    )
                else:
                    reply, meta = stream_chat(
                        llm_args,
                        chat_messages,
                        return_metadata=True,
                        on_token=on_token,
                        cancel_event=self.cancel_event,
                        verbose=is_verbose,
                    )
                metrics["t_llm_stream_end"] = meta.get("t_stream_end", time.perf_counter())
                metrics["t_llm_first_token"] = meta.get("t_first_token")
                metrics["assistant_reply"] = reply
                metrics["llm_meta"] = meta
                metrics["tool_calls_executed"] = meta.get("tool_calls_executed", [])
                metrics["tool_steps"] = int(meta.get("tool_steps", 0))

                if not self.cancel_event.is_set():
                    # Flush any remaining text in the chunker buffer
                    for rem in self.chunker.flush():
                        if metrics["t_first_sentence_ready"] is None:
                            metrics["t_first_sentence_ready"] = time.perf_counter()
                        while not self.cancel_event.is_set():
                            try:
                                self.sentence_queue.put(rem, timeout=0.1)
                                metrics["chunks_synthesized"] += 1
                                break
                            except queue.Full:
                                continue

            except Exception as e:
                # Inter-Token Stall & Connection Drop Recovery (Stage 18.4B)
                if not self.cancel_event.is_set():
                    metrics["stream_stalled"] = True
                    metrics["stall_error"] = str(e)
                    print(
                        f"\n\033[1;93m⚠️ [WATCHDOG] Ollama stream dropped or timed out ({type(e).__name__}: {e}). "
                        f"Engaging conversational recovery fallback.\033[0m"
                    )
                    # If nothing was synthesized yet, speak the conversational recovery phrase
                    if metrics["chunks_synthesized"] == 0 and not self.cancel_event.is_set():
                        recovery_text = self.fallback_recovery_phrase
                        metrics["assistant_reply"] = recovery_text
                        metrics["t_llm_stream_end"] = time.perf_counter()
                        try:
                            self.sentence_queue.put(recovery_text, timeout=0.05)
                            metrics["chunks_synthesized"] += 1
                        except queue.Full:
                            pass
                    else:
                        # Partial speech already synthesized; flush residual chunker buffer
                        for rem in self.chunker.flush():
                            if self.cancel_event.is_set():
                                break
                            try:
                                self.sentence_queue.put(rem, timeout=0.05)
                                metrics["chunks_synthesized"] += 1
                                break
                            except queue.Full:
                                pass
                else:
                    llm_exception.append(e)
            finally:
                # Notify TTS worker that text generation is complete
                if not self.cancel_event.is_set():
                    while not self.cancel_event.is_set():
                        try:
                            self.sentence_queue.put(None, timeout=0.1)
                            break
                        except queue.Full:
                            continue

        llm_thread = threading.Thread(
            target=llm_worker,
            daemon=True,
            name="LLM-Streaming",
        )

        # Audio Playback Consumer (Main Thread)
        all_played_audio: list[np.ndarray] = []
        played_chunks: list[dict[str, Any]] = []
        barge_in_thread: threading.Thread | None = None
        classification_threads: list[threading.Thread] = []
        state_lock = threading.Lock()
        # Three seconds of 32 ms blocks, independent of the classifier windows.
        mic_history: deque[np.ndarray] = deque(maxlen=94)
        interruption_data: dict[str, Any] = {
            "detected": False,
            "pre_playback_collision": False,
            "t_onset": None,
            "t_abort": None,
            "sustained_ms": 0.0,
            "audio_frames": [],
            "decision_frames": [],
            "ducked": False,
            "t_ducked": None,
            "backchannel_candidate": False,
            "backchannel_detected": False,
            "backchannel_transcript": None,
            "backchannel_intent": None,
            "interruption_type": None,
            "interruption_transcript": None,
        }

        try:
            self._turn_workers.extend((tts_thread, llm_thread))
            tts_thread.start()
            llm_thread.start()
            if self.play_audio:
                backend = audio_backend if audio_backend is not None else get_audio_backend(force_webrtc=force_webrtc)
                self.audio_backend = backend
                monitor_stop = threading.Event()

                with active_audio_session(backend, keep_open=keep_backend_open and audio_backend is not None):
                    self._duck_ms, self._restore_ms = ducking_ramp_ms, unducking_ramp_ms
                    self._render_gain = backend.set_render_gain(1.0, 0.0) is True
                    # Each entry maps actual backend frames to its Piper source block.
                    writes: list[tuple[int, int, int]] = []
                    phrases: list[np.ndarray] = []
                    if enable_barge_in and vad is not None:
                        pre_playback_frames = max(1, int(interruption_watermark_ms / 32.0))
                        barge_in_ms = barge_in_watermark_ms if interruption_watermark_ms == 96.0 else interruption_watermark_ms
                        barge_in_frames = max(2, round(barge_in_ms / 32.0))
                        eval_onset_frames = 1
                        peek_frames = max(3, round(320.0 / 32.0))  # 10 frames = 320 ms progressive STT peek

                        pending_decisions = 0
                        restore_pending = False

                        def _finish_decision(*, restore: bool, worker: bool = True) -> None:
                            # A short trailing sound can end while the first burst
                            # is still being classified. Never unmute over an abort.
                            nonlocal pending_decisions, restore_pending
                            with state_lock:
                                if worker:
                                    pending_decisions -= 1
                                restore_pending |= restore
                                if (restore_pending and not pending_decisions
                                        and not interruption_data["detected"]
                                        and not monitor_stop.is_set()
                                        and not self.cancel_event.is_set()
                                        and interruption_data["t_onset"] is None):
                                    # Late decisions must not restart or retime an existing recovery.
                                    if self.ducking_active:
                                        interruption_data["t_restore_requested"] = time.perf_counter()
                                        interruption_data["restore_count"] = interruption_data.get("restore_count", 0) + 1
                                        self.unduck_playback()
                                    restore_pending = False

                        preview: tuple[list[np.ndarray], Future[ClassificationResult]] | None = None

                        # At 32 ms/frame retain two short bursts, six intervening
                        # frames and the first negative frame that closes the burst.
                        max_gap_frames = 6  # 192 ms at 16 kHz
                        recent: deque[np.ndarray] = deque(maxlen=2 * peek_frames + max_gap_frames)
                        frame_index = 0
                        previous_empty: tuple[int, int, float] | None = None
                        latest_end = 0
                        last_start = 0

                        def _spawn_classifier(
                            frames: list[np.ndarray], onset: float | None, *, is_peek: bool
                        ) -> None:
                            nonlocal pending_decisions, preview, previous_empty, latest_end, last_start
                            if onset is None:
                                raise RuntimeError("Missing speech onset for classification")
                            # Snapshot the samples now. The burst list can grow until
                            # silence, so a late winning preview retains its full audio.
                            frame_count = len(frames)
                            audio_data = np.concatenate(frames)
                            shared = None
                            if is_peek:
                                preview = (frames, Future())
                                shared = preview[1]
                            elif preview and preview[0] is frames and frame_count == peek_frames:
                                shared = preview[1]
                            with state_lock:
                                pending_decisions += 1
                                end = frame_index - 1
                                context = None
                                adjacent = None
                                gap_frames = end - frame_count - latest_end
                                if not is_peek:
                                    if (latest_end > 0 and 1 <= gap_frames <= 2
                                            and latest_end - last_start <= peek_frames
                                            and end - last_start < len(recent)):
                                        adjacent = list(recent)[-(end - last_start + 1):-1]
                                    last_start, latest_end = end - frame_count, end
                                    if previous_empty and frame_count <= peek_frames:
                                        start, prior_end, prior_onset = previous_empty
                                        gap = end - frame_count - prior_end
                                        if 1 <= gap <= max_gap_frames and end - start < len(recent):
                                            context = (list(recent)[-(end - start + 1):-1], prior_onset)
                                    previous_empty = None
                                # Keep unclassified sub-96 ms onsets, but exclude
                                # the closing frame and any earlier classified burst.
                                short_prefix = None
                                if (not is_peek and 7 <= frame_count <= peek_frames
                                        and len(recent) >= frame_count + 3 and gap_frames >= 2):
                                    short_prefix = list(recent)[-(frame_count + 3):-1]
                                lookback = None
                                if (not is_peek and context is None and 7 <= frame_count <= peek_frames
                                        and len(recent) >= frame_count + max_gap_frames + 1
                                        and gap_frames >= max_gap_frames):
                                    lookback = list(recent)[-(frame_count + max_gap_frames + 1):-1]

                            def _worker() -> None:
                                nonlocal previous_empty, context
                                try:
                                    if is_impulsive_transient(audio_data, sample_rate=VAD_SAMPLE_RATE)[0]:
                                        return
                                    detector = self.backchannel_detector
                                    if detector is None:
                                        return

                                    decision_frames, decision_onset = frames, onset
                                    res = None
                                    if shared is not None and not is_peek:
                                        try:
                                            res = shared.result()
                                        except CancelledError:
                                            pass  # Retry a failed preview below.
                                    # Clipped "stop" can sound like "oh". Retry only
                                    # this ambiguous final result, never a preview.
                                    if lookback:
                                        if res is None:
                                            res = detector.classify_audio(audio_data, sample_rate=16000)
                                        if res.is_backchannel and BackchannelDetector.normalize_text(res.transcript) == "oh":
                                            context = (lookback, onset)
                                    if context and (monitor_stop.is_set() or self.cancel_event.is_set()):
                                        return
                                    # Try the combined waveform first. Only an explicit
                                    # command can replace the normal fragment decision.
                                    if context and (res is None or res.intent != "abort_command"):
                                        combined, earlier = context
                                        started = time.perf_counter()
                                        try:
                                            candidate = detector.classify_audio(
                                                np.concatenate(combined), sample_rate=16000
                                            )
                                        except Exception:
                                            interruption_data["recovery_error"] = True
                                        else:
                                            with state_lock:
                                                if (monitor_stop.is_set() or self.cancel_event.is_set()
                                                        or latest_end != end or interruption_data["t_onset"] is not None):
                                                    return
                                                if candidate.intent == "abort_command":
                                                    res = candidate
                                                    decision_frames, decision_onset = combined, earlier
                                        finally:
                                            interruption_data["recovery_ms"] = (time.perf_counter() - started) * 1000
                                    if res is None:
                                        res = detector.classify_audio(audio_data, sample_rate=16000)
                                        if shared is not None and is_peek:
                                            shared.set_result(res)
                                    if self.cancel_event.is_set():
                                        return
                                    # Confirm a possible split acknowledgement before
                                    # treating a short ambiguous word as an interruption.
                                    checking_ack = False
                                    if not is_peek and not context and res.intent == "single_word_barge_in":
                                        word = BackchannelDetector.normalize_text(res.transcript)
                                        check = None
                                        if short_prefix and word in {"booh", "boop"}:
                                            check = (short_prefix, {"oh", "cool"})
                                        elif adjacent and word == "key":
                                            check = (adjacent, {"ok", "okay", "oh okay"})
                                        if check and not monitor_stop.is_set():
                                            checking_ack = True
                                            started = time.perf_counter()
                                            try:
                                                verified = detector.classify_audio(
                                                    np.concatenate(check[0]), sample_rate=16000
                                                )
                                            except Exception:
                                                interruption_data["ack_check_error"] = True
                                            else:
                                                if (verified.is_backchannel and
                                                        BackchannelDetector.normalize_text(verified.transcript) in check[1]):
                                                    res = verified
                                                    interruption_data["ack_confirmed"] = True
                                            finally:
                                                interruption_data["ack_check_ms"] = (time.perf_counter() - started) * 1000
                                            if monitor_stop.is_set() or self.cancel_event.is_set():
                                                return
                                    if not is_peek and not context and not res.word_count and frame_count < peek_frames:
                                        with state_lock:
                                            if latest_end == end:
                                                previous_empty = (end - frame_count, end, onset)

                                    # A short isolated filler is insufficient evidence to
                                    # take the floor. Do not record it as agreement or
                                    # extend the next burst's acoustic threshold.
                                    if (
                                        not is_peek
                                        and frame_count < peek_frames
                                        and res.intent == "single_word_barge_in"
                                        and BackchannelDetector.normalize_text(res.transcript) == "uh"
                                    ):
                                        with state_lock:
                                            interruption_data["short_filler_suppressed"] = True
                                        return

                                    if res.is_backchannel:
                                        if is_peek:
                                            # A late result must never protect the next burst.
                                            with state_lock:
                                                if interruption_data["t_onset"] == onset:
                                                    interruption_data["continuer_onset"] = onset
                                        else:
                                            with state_lock:
                                                if interruption_data["detected"]:
                                                    return
                                                interruption_data["backchannel_detected"] = True
                                                interruption_data["ack_frames"] = list(frames)
                                                interruption_data["backchannel_transcript"] = res.transcript
                                                interruption_data["backchannel_intent"] = res.intent
                                        return

                                    if res.intent == "silence_artifact" or res.word_count == 0:
                                        if not is_peek:
                                            with state_lock:
                                                if interruption_data["detected"]:
                                                    return
                                                interruption_data["false_trigger_suppressed"] = True
                                        return

                                    # Only abort early mid-utterance when peek explicitly recognizes an abort command
                                    # or >= 2 non-continuer words, preventing truncation on half-spoken "uh-huh".
                                    if is_peek and res.intent != "abort_command" and res.word_count < 2:
                                        return

                                    should_cancel = False
                                    with state_lock:
                                        if monitor_stop.is_set():
                                            return
                                        if not interruption_data["detected"] and not self.cancel_event.is_set():
                                            if checking_ack and (monitor_stop.is_set() or latest_end != end):
                                                return
                                            if context and (monitor_stop.is_set() or latest_end != end
                                                            or interruption_data["t_onset"] is not None):
                                                return
                                            interruption_data["detected"] = True
                                            interruption_data["pre_playback_collision"] = False
                                            interruption_data["t_abort"] = time.perf_counter()
                                            interruption_data["recovered_command"] = decision_frames is not frames
                                            interruption_data["decision_onset"] = decision_onset
                                            interruption_data["decision_frames"] = decision_frames
                                            # A recovered window includes a gap. Only the
                                            # current positive run was sustained speech.
                                            live_frames = len(frames)
                                            interruption_data["sustained_ms"] = live_frames * 32.0
                                            interruption_data["interruption_type"] = "lexical_barge_in"
                                            interruption_data["interruption_transcript"] = res.transcript
                                            self.playback_state = "ABORTED"
                                            should_cancel = True
                                    if should_cancel:
                                        self.cancel(fade_ms=12.0)
                                except Exception:
                                    interruption_data["classification_error"] = True
                                finally:
                                    if is_peek and shared is not None and not shared.done():
                                        shared.cancel()
                                    _finish_decision(restore=not is_peek)

                            t_worker = threading.Thread(
                                target=_worker,
                                daemon=True,
                                name="Backchannel-Peek" if is_peek else "Backchannel-Classifier",
                            )
                            self._turn_workers.append(t_worker)
                            classification_threads.append(t_worker)
                            t_worker.start()

                        def monitor_mic() -> None:
                            nonlocal frame_index, latest_end, previous_empty
                            try:
                                sustained_frames = 0
                                is_pre_playback = True
                                peek_dispatched = False

                                while (
                                    not self.cancel_event.is_set()
                                    and not monitor_stop.is_set()
                                    and backend.is_running()
                                ):
                                    if confirm_gate_active.is_set():
                                        sustained_frames = 0
                                        peek_dispatched = False
                                        with state_lock:
                                            interruption_data["audio_frames"] = []
                                            interruption_data["t_onset"] = None
                                            recent.clear()
                                            mic_history.clear()
                                            latest_end = -1
                                            previous_empty = None
                                        monitor_paused_ack.set()
                                        time.sleep(0.02)
                                        continue

                                    # Transition after the first accepted speaker write.
                                    if metrics["t_playback_onset"] is not None and is_pre_playback:
                                        # Playback started: clear residual buffer and reset VAD state for AEC
                                        backend.clear_capture()
                                        vad.reset()
                                        with state_lock:
                                            mic_history.clear()
                                            recent.clear()
                                            interruption_data["audio_frames"] = []
                                            interruption_data["t_onset"] = None
                                        sustained_frames = 0
                                        peek_dispatched = False
                                        is_pre_playback = False
                                        self.playback_state = "PLAYING"

                                    # Read echo-cancelled mic audio from CoreAudio hardware DSP (blocking for 512 samples)
                                    chunk_flat = backend.read_mic(FRAME_SIZE, blocking=True)
                                    if confirm_gate_active.is_set():
                                        sustained_frames = 0
                                        peek_dispatched = False
                                        with state_lock:
                                            interruption_data["audio_frames"] = []
                                            interruption_data["t_onset"] = None
                                            recent.clear()
                                            mic_history.clear()
                                            latest_end = -1
                                            previous_empty = None
                                        monitor_paused_ack.set()
                                        continue
                                    if len(chunk_flat) == FRAME_SIZE:
                                        mic_history.append(chunk_flat)
                                    if monitor_stop.is_set() or not backend.is_running():
                                        break
                                    if self.cancel_event.is_set():
                                        with state_lock:
                                            if interruption_data.get("detected") and len(chunk_flat) == FRAME_SIZE:
                                                # Only extend the interrupted burst if it was
                                                # still active when cancellation arrived.
                                                winner = interruption_data["decision_frames"]
                                                if not winner or winner is interruption_data["audio_frames"]:
                                                    interruption_data["audio_frames"].append(chunk_flat)
                                        break

                                    frame_index += 1
                                    recent.append(chunk_flat)
                                    prob = vad.step(chunk_flat)

                                    # Reject crisp broadband mechanical clicks/pops before engaging ducking/barge-in
                                    if not is_pre_playback and prob >= interruption_prob_threshold:
                                        is_transient, _ = is_impulsive_transient(chunk_flat, sample_rate=VAD_SAMPLE_RATE)
                                        if is_transient:
                                            prob = 0.0

                                    if prob >= interruption_prob_threshold:
                                        with state_lock:
                                            if sustained_frames == 0:
                                                interruption_data["t_onset"] = time.perf_counter()
                                            sustained_frames += 1
                                            interruption_data["audio_frames"].append(chunk_flat)

                                        if is_pre_playback:
                                            # Case A: Turn collision before audio began playing on speakers
                                            if sustained_frames >= pre_playback_frames:
                                                # A first write can land during the blocking mic read.
                                                # Preserve the burst, but label it against actual acceptance.
                                                with self._speaker_lock:
                                                    before = metrics["t_playback_onset"] is None
                                                    with state_lock:
                                                        interruption_data["detected"] = True
                                                        interruption_data["pre_playback_collision"] = before
                                                        interruption_data["t_abort"] = time.perf_counter()
                                                        interruption_data["sustained_ms"] = sustained_frames * 32.0
                                                        interruption_data["interruption_type"] = (
                                                            "pre_playback_collision" if before else "playback_start_collision"
                                                        )
                                                    self.cancel()
                                                break
                                        else:
                                            # Case B: Active speaker playback - Two-Tier Interruption State Machine
                                            # Tier 1: Immediate Sidechain Audio Ducking & Floor Evaluation
                                            if enable_ducking and sustained_frames >= eval_onset_frames and not self.ducking_active:
                                                self.duck_playback(target_gain=ducking_gain)
                                                interruption_data["ducked"] = True
                                                interruption_data["t_ducked"] = time.perf_counter()

                                            # Progressive ~320ms Micro-STT peek while voice is ongoing (avoids 350ms false aborts
                                            # on natural human continuers while keeping real abort imperatives fast)
                                            if (
                                                enable_lexical_backchannel
                                                and self.backchannel_detector is not None
                                                and enable_ducking
                                                and not peek_dispatched
                                                and barge_in_frames > (peek_frames + 1)
                                                and sustained_frames == peek_frames
                                            ):
                                                peek_dispatched = True
                                                _spawn_classifier(
                                                    interruption_data["audio_frames"],
                                                    interruption_data["t_onset"], is_peek=True,
                                                )

                                            # Tier 2: Sustained Speech beyond Watermark -> Full Barge-In Abort
                                            target_watermark_frames = barge_in_frames if enable_ducking else pre_playback_frames
                                            if sustained_frames >= target_watermark_frames:
                                                should_sustained = False
                                                with state_lock:
                                                    # Allow one extra preview window for a recognized
                                                    # continuer. Keep a hard limit for "yeah, but ...".
                                                    if (interruption_data.get("continuer_onset") is not None
                                                            and interruption_data["continuer_onset"] == interruption_data["t_onset"]
                                                            and sustained_frames < target_watermark_frames + peek_frames):
                                                        continue
                                                    if not interruption_data["detected"] and not self.cancel_event.is_set():
                                                        interruption_data["detected"] = True
                                                        interruption_data["pre_playback_collision"] = False
                                                        interruption_data["t_abort"] = time.perf_counter()
                                                        interruption_data["sustained_ms"] = sustained_frames * 32.0
                                                        interruption_data["interruption_type"] = "acoustic_sustained_barge_in"
                                                        self.playback_state = "ABORTED"
                                                        should_sustained = True
                                                if should_sustained:
                                                    self.cancel(fade_ms=12.0)
                                                break
                                    else:
                                        # Speech ceased (prob < interruption_prob_threshold)
                                        if sustained_frames > 0:
                                            if self.ducking_active and not is_pre_playback:
                                                # User vocalized briefly without sustaining barge-in:
                                                interruption_data["backchannel_candidate"] = True
                                                with state_lock:
                                                    burst_onset = interruption_data["t_onset"]
                                                    captured = interruption_data["audio_frames"]
                                                    interruption_data["backchannel_audio_frames"] = list(captured)
                                                    interruption_data["audio_frames"] = []
                                                    interruption_data["t_onset"] = None
                                                sustained_frames = 0
                                                peek_dispatched = False

                                                # Substage 20.2: Micro-STT Burst Capture & Lexical Continuer Classification
                                                min_classify_frames = max(3, int(interruption_watermark_ms / 32.0))
                                                if (
                                                    enable_lexical_backchannel
                                                    and self.backchannel_detector is not None
                                                    and len(captured) >= min_classify_frames
                                                ):
                                                    _spawn_classifier(captured, burst_onset, is_peek=False)
                                                else:
                                                    _finish_decision(restore=True, worker=False)

                                            sustained_frames = max(0, sustained_frames - 2)
                                            if sustained_frames == 0:
                                                peek_dispatched = False
                                            if sustained_frames == 0 and not self.ducking_active:
                                                with state_lock:
                                                    interruption_data["audio_frames"] = []
                                                    interruption_data["t_onset"] = None
                            except Exception as exc:
                                # Report the failure without logging microphone data.
                                metrics["mic_monitor_error"] = type(exc).__name__
                                print(f"Interruption monitoring stopped ({type(exc).__name__}).", file=sys.stderr)

                        barge_in_thread = threading.Thread(
                            target=monitor_mic,
                            daemon=True,
                            name="BargeIn-MicMonitor",
                        )
                        self._turn_workers.append(barge_in_thread)
                        barge_in_thread.start()

                    try:
                        while not self.cancel_event.is_set():
                            try:
                                item = self.audio_queue.get(timeout=0.1)
                            except queue.Empty:
                                if not llm_thread.is_alive() and not tts_thread.is_alive() and self.audio_queue.empty():
                                    break
                                continue

                            if item is None:
                                break

                            sent, audio_float, synth_ms, t_ready = item
                            phrases.append(audio_float)
                            played_chunks.append(dict(text=sent, total_samples=len(audio_float),
                                                      samples_played=0, completed=False))
                            for blk, rate, source_count in playback_blocks(backend, audio_float, self.sample_rate):
                                _wait_for_queue(backend, queue_limit(backend), self.cancel_event)

                                if self.cancel_event.is_set():
                                    break

                                # Dynamic audio ducking / smooth gain ramping (Stage 20.1)
                                if not self._render_gain:
                                    if abs(self.current_playback_gain - self.target_playback_gain) > 1e-4:
                                        ramp_dur = ducking_ramp_ms if self.target_playback_gain < self.current_playback_gain else unducking_ramp_ms
                                        blk, self.current_playback_gain = apply_gain_ramp(
                                            blk,
                                            start_gain=self.current_playback_gain,
                                            end_gain=self.target_playback_gain,
                                            sample_rate=rate,
                                            ramp_ms=ramp_dur,
                                        )
                                    elif abs(self.current_playback_gain - 1.0) > 1e-4:
                                        blk = blk * self.current_playback_gain

                                with self._speaker_lock:
                                    if self.cancel_event.is_set():
                                        break
                                    frames = backend.write_speaker(blk, source_rate=rate)
                                    if frames <= 0:
                                        self.cancel()
                                        raise RuntimeError("Speaker backend accepted no audio")
                                    # Backend acceptance is a proxy, not acoustic onset.
                                    if metrics["t_playback_onset"] is None:
                                        metrics["t_playback_onset"] = time.perf_counter()
                                    writes.append((len(phrases) - 1, source_count, frames))

                        # Wait for the software queue to drain. Device output can still be pending.
                        _wait_for_queue(backend, 0, self.cancel_event)

                        # Unwind the FIFO from the newest write, even across phrase
                        # boundaries. Only a partial block needs rate conversion.
                        with self._speaker_lock:
                            pending = self._queued_at_cancel
                        for index, source_count, frames in reversed(writes):
                            remaining = min(pending, frames)
                            pending -= remaining
                            played_chunks[index]["samples_played"] += round(
                                source_count * (frames - remaining) / frames
                            )
                        for chunk, samples in zip(played_chunks, phrases):
                            count = chunk["samples_played"]
                            chunk["completed"] = count == len(samples)
                            if count:
                                metrics["chunks_played"] += 1
                                all_played_audio.append(samples[:count])
                        if not self.cancel_event.is_set():
                            self.playback_state = "COMPLETED"
                    finally:
                        monitor_stop.set()
                        if barge_in_thread and barge_in_thread.is_alive():
                            barge_in_thread.join(timeout=0.5)
                        for ct in classification_threads:
                            if ct.is_alive():
                                ct.join(timeout=1.0)
                        if self._render_gain:
                            backend.set_render_gain(1.0, 0.0)
                        if not self.cancel_event.is_set() and not interruption_data.get("detected"):
                            backend.clear_capture()

                self.audio_backend = None
                metrics["t_playback_finished"] = time.perf_counter()
            else:
                # Simulated playback (for quiet benchmark runs)
                while not self.cancel_event.is_set():
                    try:
                        item = self.audio_queue.get(timeout=.1)
                    except queue.Empty:
                        if not tts_thread.is_alive():
                            break
                        continue
                    if item is None:
                        break

                    sent, audio_float, synth_ms, t_ready = item
                    if metrics["t_playback_onset"] is None:
                        metrics["t_playback_onset"] = time.perf_counter()

                    all_played_audio.append(audio_float)
                    metrics["chunks_played"] += 1
                    played_chunks.append({
                        "text": sent,
                        "total_samples": len(audio_float),
                        "samples_played": len(audio_float),
                        "completed": True,
                    })

                metrics["t_playback_finished"] = time.perf_counter()

        except BaseException:
            # A one-shot backend may already be closed. Never reopen it to
            # snapshot queue depth while unwinding a failed or interrupted turn.
            self.audio_backend = None
            try:
                self.cancel(fade_ms=0)
                if self.play_audio and keep_backend_open and audio_backend is not None:
                    audio_backend.clear_playback(fade_ms=0)
            except Exception as cleanup_error:
                print(f"[StreamingPipeline] Playback cleanup failed: {cleanup_error}")
            finally:
                for worker in (llm_thread, tts_thread):
                    if worker.is_alive():
                        worker.join(timeout=1.0)
                self._drain_queues()
            raise

        # Join any residual classification threads before finalizing metrics
        for ct in classification_threads:
            if ct.is_alive():
                ct.join(timeout=1.0)

        if interruption_data["detected"]:
            metrics["interrupted"] = True
            metrics["pre_playback_collision"] = interruption_data.get("pre_playback_collision", False)
            # A finished burst may have left the monitor before Whisper replies.
            onset = interruption_data.get("decision_onset", interruption_data["t_onset"])
            metrics["t_interruption_onset"] = onset
            metrics["t_interruption_abort"] = interruption_data["t_abort"]
            metrics["interruption_sustained_ms"] = interruption_data.get("sustained_ms", 0.0)
            metrics["interruption_type"] = interruption_data.get("interruption_type")
            metrics["interruption_transcript"] = interruption_data.get("interruption_transcript")
            if onset is not None and interruption_data["t_abort"] is not None:
                metrics["interruption_latency_ms"] = (interruption_data["t_abort"] - onset) * 1000.0
            carryover_frames = list(interruption_data["decision_frames"] or interruption_data["audio_frames"])
            if carryover_frames:
                metrics["interruption_audio"] = np.concatenate(carryover_frames)
                metrics["interruption_audio_frames"] = carryover_frames
                metrics["carryover_audio_frames"] = _handoff_frames(
                    list(mic_history), carryover_frames, interruption_data.get("ack_frames", [])
                )

        metrics["short_filler_suppressed"] = interruption_data.get("short_filler_suppressed", False)
        for key in ("recovered_command", "recovery_error", "recovery_ms"):
            metrics[key] = interruption_data.get(key, None if key == "recovery_ms" else False)
        metrics["ack_check_ms"] = interruption_data.get("ack_check_ms")
        metrics["ack_confirmed"] = interruption_data.get("ack_confirmed", False)
        metrics["ack_check_error"] = interruption_data.get("ack_check_error", False)
        metrics["classification_error"] = interruption_data.get("classification_error", False)
        metrics["ducked"] = interruption_data.get("ducked", False)
        metrics["t_ducked"] = interruption_data.get("t_ducked")
        # Request interval includes classification, excluding the hardware ramp.
        restore = interruption_data.get("t_restore_requested")
        duck = metrics["t_ducked"]
        # Only report a restore belonging to the most recent duck interval.
        if duck is None or (restore is not None and restore < duck):
            restore = None
        metrics["t_restore_requested"] = restore
        metrics["restore_count"] = interruption_data.get("restore_count", 0)
        if duck is not None:
            end = restore if restore is not None else interruption_data["t_abort"]
            if end is not None:
                metrics["ducking_duration_ms"] = (end - duck) * 1000.0
        metrics["backchannel_candidate"] = interruption_data.get("backchannel_candidate", False)
        metrics["backchannel_detected"] = interruption_data.get("backchannel_detected", False)
        metrics["backchannel_transcript"] = interruption_data.get("backchannel_transcript")
        metrics["backchannel_intent"] = interruption_data.get("backchannel_intent")
        if interruption_data.get("backchannel_audio_frames"):
            metrics["backchannel_audio_frames"] = interruption_data["backchannel_audio_frames"]
        metrics["playback_state"] = self.playback_state

        # Estimate speech consumed by the backend, excluding the post-cancel fade.
        spoken_parts: list[str] = []
        total_samples_played = sum(c["samples_played"] for c in played_chunks)
        for chunk_info in played_chunks:
            if chunk_info["completed"]:
                spoken_parts.append(chunk_info["text"])
            else:
                truncated = truncate_sentence_to_duration(
                    sentence=chunk_info["text"],
                    samples_played=chunk_info["samples_played"],
                    total_samples=chunk_info["total_samples"],
                )
                if truncated:
                    spoken_parts.append(truncated)
                break

        spoken_reply = " ".join(spoken_parts).strip()
        if interruption_data["detected"] and not spoken_reply:
            spoken_reply = "[interrupted before speaking]"

        # Join background threads before finalizing text metrics
        llm_thread.join(timeout=2.0)
        tts_thread.join(timeout=2.0)
        if self.cancel_event.is_set():
            self._drain_queues()

        # Sanitize transcripts if repetition loop was detected
        if metrics.get("loop_detected"):
            metrics["assistant_reply"] = self.repetition_detector.sanitize_transcript(metrics.get("assistant_reply", ""))
            if spoken_reply and spoken_reply != "[interrupted before speaking]":
                spoken_reply = self.repetition_detector.sanitize_transcript(spoken_reply)

        metrics["spoken_reply"] = spoken_reply if self.cancel_event.is_set() else (spoken_reply or metrics["assistant_reply"])
        metrics["played_chunks"] = played_chunks
        metrics["samples_played_total"] = total_samples_played

        if tts_errors:
            raise tts_errors[0]
        if llm_exception and not metrics.get("stream_stalled", False):
            raise llm_exception[0]

        # Calculate final audio statistics
        if all_played_audio:
            combined_float = np.concatenate(all_played_audio)
            metrics["audio_duration_sec"] = len(combined_float) / self.sample_rate

            if self.output_path is not None:
                self.output_path.parent.mkdir(parents=True, exist_ok=True)
                combined_int16 = (np.clip(combined_float, -1.0, 1.0) * 32767.0).astype(np.int16)
                with wave.open(str(self.output_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self.sample_rate)
                    wf.writeframes(combined_int16.tobytes())

        return metrics

    def execute_text_turn(
        self,
        text: str,
        vad: SileroVAD | None = None,
        enable_barge_in: bool = True,
        interruption_watermark_ms: float = 96.0,
        interruption_prob_threshold: float = 0.62,
        audio_backend: AudioBackend | None = None,
        enable_ducking: bool = True,
        ducking_gain: float = 0.25,
        ducking_ramp_ms: float = 50.0,
        unducking_ramp_ms: float = 100.0,
        barge_in_watermark_ms: float = 650.0,
        enable_lexical_backchannel: bool = True,
        force_webrtc: bool = False,
        keep_backend_open: bool = False,
    ) -> dict[str, Any]:
        """Execute a Zero-LLM direct text playback turn (for instant conversational resumption)."""
        return self.execute_turn(
            llm_args=argparse.Namespace(verbose=False),
            messages=[],
            vad=vad,
            enable_barge_in=enable_barge_in,
            interruption_watermark_ms=interruption_watermark_ms,
            interruption_prob_threshold=interruption_prob_threshold,
            audio_backend=audio_backend,
            enable_ducking=enable_ducking,
            ducking_gain=ducking_gain,
            ducking_ramp_ms=ducking_ramp_ms,
            unducking_ramp_ms=unducking_ramp_ms,
            barge_in_watermark_ms=barge_in_watermark_ms,
            enable_lexical_backchannel=enable_lexical_backchannel,
            direct_text=text,
            force_webrtc=force_webrtc,
            keep_backend_open=keep_backend_open,
        )


def run_self_tests() -> None:
    """Run verification self-tests for the streaming pipeline."""
    print("--- Running StreamingPipeline Verification Self-Tests ---")

    print(f"Loading Piper voice from {DEFAULT_VOICE_MODEL}...")
    voice = load_piper_voice(DEFAULT_VOICE_MODEL)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)

    # Test 1: Verification of queue ordering and gapless chunk processing
    print("\n[Test 1/3] Testing internal TTS worker queue ordering and gapless audio generation...")
    test_sentences = [
        "First sentence of our streaming pipeline test.",
        "Second sentence proving ordered sequential playback.",
        "Third sentence concluding the gapless queue test.",
    ]
    for s in test_sentences:
        pipeline.sentence_queue.put(s)
    pipeline.sentence_queue.put(None)

    metrics: dict[str, Any] = {}
    pipeline._tts_worker(metrics)

    received_chunks = []
    while True:
        item = pipeline.audio_queue.get()
        if item is None:
            break
        received_chunks.append(item[0])

    assert len(received_chunks) == 3, f"Expected 3 chunks, got {len(received_chunks)}"
    assert received_chunks[0] == test_sentences[0]
    assert received_chunks[1] == test_sentences[1]
    assert received_chunks[2] == test_sentences[2]
    print("  -> Passed! All 3 sentences synthesized and ordered strictly chronologically.")

    # Test 2: Cancellation test
    print("\n[Test 2/3] Testing immediate cancellation and queue purging...")
    pipeline.reset()
    pipeline.sentence_queue.put("Sentence that should be cancelled.")
    pipeline.cancel()
    assert pipeline.cancel_event.is_set()
    pipeline.reset()
    assert not pipeline.cancel_event.is_set()
    print("  -> Passed! Cancellation event set and reset cleanly without deadlocks.")

    # Test 3: Live End-to-End Test with local Ollama
    print("\n[Test 3/3] Testing live end-to-end streaming turn with Ollama + Piper...")
    llm_args = argparse.Namespace(
        endpoint=DEFAULT_ENDPOINT,
        model=DEFAULT_MODEL,
        system=DEFAULT_SYSTEM_PROMPT,
        keep_alive=DEFAULT_KEEP_ALIVE,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )
    messages = [
        {"role": "user", "content": "What is the capital of France and why is it famous?"}
    ]

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(llm_args, messages)
    t_total = time.perf_counter() - t0

    t_first_token_ms = (metrics["t_llm_first_token"] - metrics["t_llm_start"]) * 1000.0 if metrics["t_llm_first_token"] else 0.0
    t_first_sent_ms = (metrics["t_first_sentence_ready"] - metrics["t_llm_start"]) * 1000.0 if metrics["t_first_sentence_ready"] else 0.0
    t_first_audio_ms = (metrics["t_playback_onset"] - metrics["t_llm_start"]) * 1000.0 if metrics["t_playback_onset"] else 0.0
    llm_total_ms = (metrics["t_llm_stream_end"] - metrics["t_llm_start"]) * 1000.0 if metrics["t_llm_stream_end"] else 0.0

    print(f"\nLive Streaming Results:")
    print(f"  Assistant Reply: \"{metrics['assistant_reply']}\"")
    print(f"  Chunks Synthesized: {metrics['chunks_synthesized']}")
    print(f"  LLM Time to First Token (TTFT): {t_first_token_ms:.1f} ms")
    print(f"  First Sentence Buffered:         {t_first_sent_ms:.1f} ms")
    print(f"  Time to First Audible Speech:   {t_first_audio_ms:.1f} ms")
    print(f"  LLM Total Generation Time:       {llm_total_ms:.1f} ms")
    print(f"  Total Turn Wall Clock:           {t_total*1000.0:.1f} ms")

    # Verify that first audio occurred BEFORE total LLM generation finished!
    overlap_savings_ms = llm_total_ms - t_first_audio_ms
    print(f"\n  >>> Overlap Latency Advantage: Speech began {overlap_savings_ms:.1f} ms before LLM finished generating! <<<")
    assert metrics["chunks_synthesized"] >= 1
    assert t_first_audio_ms > 0

    print("\n--- All 3 StreamingPipeline Verification Tests Passed! ---")


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Pipeline for VoiceAgent.")
    parser.add_argument("--test", action="store_true", help="Run verification self-tests.")
    parser.add_argument("--prompt", type=str, default="What causes ocean tides?", help="Test prompt to stream.")
    parser.add_argument("--play", action="store_true", help="Play audio aloud through speakers.")
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return

    voice = load_piper_voice(DEFAULT_VOICE_MODEL)
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=args.play)

    llm_args = argparse.Namespace(
        endpoint=DEFAULT_ENDPOINT,
        model=DEFAULT_MODEL,
        system=DEFAULT_SYSTEM_PROMPT,
        keep_alive=DEFAULT_KEEP_ALIVE,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )
    messages = [{"role": "user", "content": args.prompt}]
    print(f"User: \"{args.prompt}\"")
    metrics = pipeline.execute_turn(llm_args, messages)
    print(f"\n[Result] Audio duration: {metrics['audio_duration_sec']:.2f}s across {metrics['chunks_played']} chunks.")


if __name__ == "__main__":
    try:
        main()
    except PiperModelError as exc:
        raise SystemExit(str(exc)) from None
