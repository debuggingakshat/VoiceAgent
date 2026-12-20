# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 24.5 Automated Verification Battery for Persistent Full-Duplex Audio & Activation Modes.

Validates:
1. Session-persistent AudioBackend reuse across 5 consecutive turns (0 stream re-initializations,
   clean CoreAudio VPIO & WebRTC AEC3 persistence + Ctrl+C teardown).
2. Continuous capture ring-buffer handoff across barge-in carryover without dropping opening syllables.
3. Startup ~300 ms ambient noise calibration (median + peak RMS + outlier protection) & murmur rejection.
4. Wake-word trigger/ignore precision (word-boundary rejection, standalone unlock, inline command).
5. Push-to-Talk Space/Enter triggers, POSIX PTY termios restoration, and stop_event early send.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.voice import PiperVoice

from audio_backend import (
    AudioBackend,
    CoreAudioVPIOBackend,
    StandardSoundDeviceBackend,
    WebRTCAEC3Backend,
    _resample_float32_linear,
    active_audio_session,
)
from detect_speech import (
    DEFAULT_MAX_ENERGY_FLOOR,
    DEFAULT_MIN_ENERGY_FLOOR,
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE,
    SileroVAD,
    calibrate_ambient_noise,
    compute_frame_rms,
    listen_and_endpoint,
)
from run_agent import (
    VoiceAgentCoordinator,
    parse_wake_word_utterance,
    wait_for_ptt_trigger,
)
from streaming_pipeline import StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL
from transcribe_audio import WhisperServerManager, transcribe


class ContinuousSpyBackend(AudioBackend):
    """Thread-safe simulated duplex AudioBackend tracking stream lifecycle & ring buffers."""

    def __init__(self) -> None:
        self.running = False
        self.closed = False
        self.start_calls = 0
        self.stop_calls = 0
        self.close_calls = 0
        self.clear_capture_calls = 0
        self.clear_playback_fades: list[float] = []
        self.capture_ring: deque[np.ndarray] = deque()
        self._delayed_frames: list[np.ndarray] = []
        self._playback_started = False
        self._playback_until = 0.0
        self._lock = threading.Lock()

    def queue_capture(self, frames: list[np.ndarray]) -> None:
        with self._lock:
            self.capture_ring.extend(frames)

    def schedule_playback_capture(self, frames: list[np.ndarray]) -> None:
        with self._lock:
            self._delayed_frames = list(frames)
            self._playback_started = False

    def start(self) -> None:
        if not self.running:
            self.running = True
        self.start_calls += 1

    def stop(self) -> None:
        if self.running:
            self.running = False
        self._playback_until = 0.0
        self.stop_calls += 1

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "ContinuousSpyBackend"

    def supports_capture(self) -> bool:
        return True

    def close(self) -> None:
        if self.running:
            self.stop()
        self.closed = True
        self.close_calls += 1

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        if not self.running:
            return 0
        now = time.perf_counter()
        self._playback_until = max(now, self._playback_until) + (len(audio) / max(1, source_rate))
        with self._lock:
            should_inject = not self._playback_started and bool(self._delayed_frames)
            if should_inject:
                self._playback_started = True
                to_inject = list(self._delayed_frames)
                self._delayed_frames.clear()
            else:
                to_inject = []
        if to_inject:
            def _inject() -> None:
                time.sleep(0.06)
                with self._lock:
                    self.capture_ring.extend(to_inject)
            threading.Thread(target=_inject, daemon=True).start()
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if blocking:
            time.sleep(0.008)
        with self._lock:
            if self.capture_ring:
                return self.capture_ring.popleft()
        return np.zeros(num_samples, dtype=np.float32)

    def mic_available(self) -> int:
        with self._lock:
            return len(self.capture_ring) * FRAME_SIZE

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        self.clear_playback_fades.append(fade_ms)
        self._playback_until = 0.0

    def clear_capture(self) -> None:
        self.clear_capture_calls += 1
        with self._lock:
            self.capture_ring.clear()

    def playback_queued(self) -> int:
        if not self.running:
            return 0
        rem = self._playback_until - time.perf_counter()
        return max(0, int(rem * SAMPLE_RATE))


class _FrameListStream:
    """Simple context-managed mock capture stream yielding a sequence of 512-sample frames."""

    def __init__(self, frames: list[np.ndarray], *, loop_silence_on_eof: bool = False) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._loop_silence = loop_silence_on_eof

    def __enter__(self) -> _FrameListStream:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def read(self, num_samples: int) -> tuple[np.ndarray, bool]:
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f.reshape(-1, 1), False
        if self._loop_silence:
            return np.zeros((num_samples, 1), dtype=np.float32), False
        raise EOFError


def synth_speech_frames(voice: PiperVoice, text: str, trailing_silence_frames: int = 22) -> list[np.ndarray]:
    """Synthesize Piper speech into 16 kHz 512-sample frames with trailing silence."""
    chunks = list(voice.synthesize(text))
    raw22 = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    pcm16 = _resample_float32_linear(raw22, source_rate=voice.config.sample_rate, target_rate=SAMPLE_RATE)
    pcm16 = np.pad(pcm16, (0, -len(pcm16) % FRAME_SIZE))
    frames = [pcm16[i : i + FRAME_SIZE] for i in range(0, len(pcm16), FRAME_SIZE)]
    frames.extend([np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(trailing_silence_frames)])
    return frames


def test_1_zero_reinit_across_five_turns(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Verify 0 stream re-initializations across 5 consecutive turns and native lifecycle."""
    print("\n--- Test 1: Zero Stream Re-Initializations Across 5 Consecutive Turns ---")

    assert StandardSoundDeviceBackend().supports_capture() is False

    # 1A. Real CoreAudioVPIOBackend & WebRTCAEC3Backend(offline=True) 5-turn active session persistence
    vpio = CoreAudioVPIOBackend()
    try:
        vpio.start()
        vpio.clear_capture()
        for t in range(1, 6):
            with active_audio_session(vpio, keep_open=True):
                assert vpio.is_running() is True
            assert vpio.is_running() is True, f"CoreAudioVPIO stopped unexpectedly on turn {t}"
    finally:
        vpio.close()
    assert vpio.is_running() is False

    aec3 = WebRTCAEC3Backend(offline=True)
    try:
        aec3.start()
        for t in range(1, 6):
            with active_audio_session(aec3, keep_open=True):
                assert aec3.is_running() is True
            assert aec3.is_running() is True, f"WebRTCAEC3 stopped unexpectedly on turn {t}"
    finally:
        aec3.close()
    assert aec3.is_running() is False

    # 1B. 5 consecutive simulated listen -> speak -> listen turns on one persistent ContinuousSpyBackend
    spy = ContinuousSpyBackend()
    spy.start()
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True)
    prompt_frames = synth_speech_frames(voice, "Turn check.")

    try:
        for turn in range(1, 6):
            spy.queue_capture(prompt_frames)
            res = listen_and_endpoint(
                vad=vad,
                silence_threshold_ms=400.0,
                listen_timeout_sec=3.0,
                audio_backend=spy,
                keep_backend_open=True,
            )
            assert res is not None and len(res[0]) > 0, f"Turn {turn} failed to capture speech"

            turn_metrics = pipeline.execute_text_turn(
                text=f"Response {turn}.",
                vad=vad,
                enable_barge_in=False,
                enable_ducking=False,
                audio_backend=spy,
                keep_backend_open=True,
            )
            assert not turn_metrics.get("interrupted")
            assert spy.is_running() is True
            assert spy.start_calls == 1, f"Expected 1 start call total, saw {spy.start_calls} on turn {turn}"
            assert spy.stop_calls == 0, f"Unexpected stop() between turns on turn {turn}"
            assert spy.close_calls == 0, f"Unexpected close() between turns on turn {turn}"
    finally:
        spy.close()

    assert spy.start_calls == 1 and spy.stop_calls == 1 and spy.close_calls == 1 and spy.closed

    # 1C. Coordinator Ctrl+C teardown releases owned session backend cleanly
    class _CtrlCCoordinator(VoiceAgentCoordinator):
        def run_turn(self) -> bool:
            raise KeyboardInterrupt

    ctrlc_spy = ContinuousSpyBackend()
    coord = _CtrlCCoordinator(persistent_audio=True, audio_backend=ctrlc_spy, stream_stt=False)
    coord.loop()
    assert ctrlc_spy.close_calls == 1 and ctrlc_spy.closed is True and ctrlc_spy.is_running() is False

    print("  • 5-turn simulated session: start_calls=1, stop_calls=0 mid-session, close_calls=1 on exit")
    print("  • CoreAudioVPIO & WebRTCAEC3 5-turn persistence + Ctrl+C teardown verified")
    print("  [PASS] 0 stream re-initializations across 5 consecutive turns!")
    return True


def test_2_carryover_continuity_across_barge_in(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Verify preserved barge-in carryover + continuous capture ring-buffer without dropped syllables."""
    print("\n--- Test 2: Barge-In Carryover Continuity Across Shared Capture Ring ---")

    full_utterance = synth_speech_frames(voice, "Wait explain the ocean carefully.")
    head_frames = full_utterance[:14]
    tail_frames = full_utterance[14:]

    spy = ContinuousSpyBackend()
    spy.start()
    spy.schedule_playback_capture(head_frames + tail_frames)

    pipeline = StreamingPipeline(piper_voice=voice, play_audio=True, enable_phrase_streaming=True)
    with tempfile.TemporaryDirectory(prefix="stage24_5_carry_") as td:
        wav_out = Path(td) / "carryover_merged.wav"
        try:
            metrics = pipeline.execute_text_turn(
                text=(
                    "Let me tell you a detailed story about galaxies, nebulas, supernovas, "
                    "black holes, and planetary formation across billions of years."
                ),
                vad=vad,
                enable_barge_in=True,
                enable_ducking=True,
                enable_lexical_backchannel=False,
                barge_in_watermark_ms=350.0,
                audio_backend=spy,
                keep_backend_open=True,
            )
            assert metrics.get("interrupted") is True, f"Expected interruption, got {metrics}"
            assert 12.0 in spy.clear_playback_fades, "Expected clear_playback(fade_ms=12.0)"
            assert spy.mic_available() > 0, "Continuation frames in capture ring were lost after abort!"

            carryover = list(metrics["carryover_audio_frames"])
            assert len(carryover) >= 8, f"Expected >= 8 carryover frames, got {len(carryover)}"

            res = listen_and_endpoint(
                vad=vad,
                output_path=wav_out,
                silence_threshold_ms=400.0,
                listen_timeout_sec=3.0,
                initial_speech_frames=carryover,
                audio_backend=spy,
                keep_backend_open=True,
            )
            assert res is not None
            # The spy hands out the original arrays. Check both sides of the splice.
            last = next(i for i, frame in enumerate(full_utterance) if frame is carryover[-1])
            # Exclude only the 22 synthetic silence frames. Compare against the
            # independent source, including the opening word and all later speech.
            start = len(carryover) - last - 1
            assert start >= 0, f"Lost {-start} initial frames"
            expected = np.concatenate(full_utterance[:-22])
            np.testing.assert_array_equal(res[0][start * FRAME_SIZE:start * FRAME_SIZE + len(expected)], expected)
            transcript, _, _ = transcribe(wav_out)
            print(f"  • Merged carryover + ring-buffer transcript: '{transcript}'")
            if "wait" not in transcript.lower():
                original, _, _ = transcribe(np.concatenate(full_utterance))
                print(f"  [STT variation] Missing Wait. Uncut reference: {original!r}")
            assert "ocean" in transcript.lower(), (
                f"Expected 'ocean' in Whisper output, got {transcript!r}"
            )
            assert spy.start_calls == 1 and spy.stop_calls == 0 and spy.close_calls == 0
        finally:
            spy.close()

    print("  [PASS] Barge-in carryover stitched seamlessly with continuous ring-buffer frames!")
    return True


def test_3_ambient_rms_calibration_and_rejection() -> bool:
    """Verify 300ms startup room calibration and adaptive RMS rejection of HVAC/TV murmur."""
    print("\n--- Test 3: Startup ~300 ms Ambient Noise Calibration & RMS Rejection ---")

    t = np.linspace(0.0, FRAME_SIZE / SAMPLE_RATE, FRAME_SIZE, endpoint=False, dtype=np.float32)
    hvac_frame = (0.009 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)
    calib_frames = [hvac_frame.copy() for _ in range(10)]
    calib_frames[3] = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)  # startup knock outlier

    profile = calibrate_ambient_noise(duration_ms=300.0, audio_stream=_FrameListStream(calib_frames))
    assert profile.frames_measured == 10 and 280.0 <= profile.duration_ms <= 350.0
    assert DEFAULT_MIN_ENERGY_FLOOR <= profile.min_rms <= DEFAULT_MAX_ENERGY_FLOOR
    assert profile.min_rms > profile.median_rms

    class _AggressiveVad(SileroVAD):
        def __init__(self) -> None:
            pass

        def reset(self) -> None:
            pass

        def step(self, chunk: np.ndarray) -> float:
            return 0.92 if compute_frame_rms(chunk) > 0.001 else 0.02

    tv_murmur = (0.007 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    close_voice = (0.045 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    silence = np.zeros(FRAME_SIZE, dtype=np.float32)

    rejected = listen_and_endpoint(
        vad=_AggressiveVad(),
        threshold=0.50,
        silence_threshold_ms=200.0,
        min_speech_ms=160.0,
        listen_timeout_sec=1.0,
        audio_stream=_FrameListStream([tv_murmur] * 14),
        min_rms=profile.min_rms,
    )
    assert rejected is None, "Distant murmur below adaptive RMS floor must not trigger turn!"

    accepted = listen_and_endpoint(
        vad=_AggressiveVad(),
        threshold=0.50,
        silence_threshold_ms=200.0,
        min_speech_ms=160.0,
        listen_timeout_sec=2.0,
        audio_stream=_FrameListStream([tv_murmur] * 8 + [close_voice] * 10 + [silence] * 10),
        min_rms=profile.min_rms,
    )
    assert accepted is not None
    assert accepted[1].get("energy_gated_frames", 0) >= 8
    assert accepted[1].get("speech_frames", 0) >= 8
    print(
        f"  • Calibration: median={profile.median_rms:.4f}, peak={profile.peak_rms:.4f} "
        f"-> min_rms={profile.min_rms:.4f}; gated={accepted[1]['energy_gated_frames']} murmur frames"
    )
    print("  [PASS] Startup ambient calibration suppresses HVAC/TV murmur without clipping close voice!")
    return True


def test_4_wake_word_precision_and_inline_extraction(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Verify wake-word word-boundary rejection, standalone trigger, and inline Whisper extraction."""
    print("\n--- Test 4: Wake-Word Trigger / Ignore Precision ---")

    assert parse_wake_word_utterance("Hey, assistant!", "hey assistant") == (True, "")
    assert parse_wake_word_utterance("Hey assistant, tell me a story.", "hey assistant") == (
        True,
        "tell me a story.",
    )
    assert parse_wake_word_utterance("They assisted the agent yesterday.", "hey assistant") == (False, "")

    class _MultiTurnStream:
        def __init__(self, turns: list[list[np.ndarray]]) -> None:
            self._turns = turns
            self._turn_idx = -1
            self._frame_idx = 0

        def __enter__(self) -> _MultiTurnStream:
            self._turn_idx += 1
            self._frame_idx = 0
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            pass

        def read(self, num_samples: int) -> tuple[np.ndarray, bool]:
            frames = self._turns[self._turn_idx]
            if self._frame_idx < len(frames):
                f = frames[self._frame_idx]
                self._frame_idx += 1
                return f.reshape(-1, 1), False
            raise EOFError

    stream = _MultiTurnStream([
        synth_speech_frames(voice, "Random television dialogue in the hallway."),
        synth_speech_frames(voice, "Hey assistant what is the capital of Japan?"),
        synth_speech_frames(voice, "Hey assistant."),
    ])
    coord = VoiceAgentCoordinator(wake_word="hey assistant", stream_stt=False, listen_timeout_sec=10.0)

    def _listen_with_stream(**kw: Any) -> tuple[np.ndarray, dict[str, Any]] | None:
        return listen_and_endpoint(**kw, audio_stream=stream)

    res_inline = coord.await_wake_word_or_command(listen_fn=_listen_with_stream)
    assert res_inline is not None and res_inline[0] == "INLINE"
    assert res_inline[1] is not None and "capital of japan" in res_inline[1].lower()

    res_trig = coord.await_wake_word_or_command(listen_fn=_listen_with_stream)
    assert res_trig is not None and res_trig[0] == "TRIGGERED" and res_trig[1] is None

    print(f"  • Rejected chatter -> matched INLINE command: {res_inline[1]!r} -> matched standalone TRIGGERED")
    print("  [PASS] Wake-word trigger/ignore precision verified with real Whisper STT!")
    return True


def test_5_push_to_talk_triggers_and_pty_restoration(voice: PiperVoice, vad: SileroVAD) -> bool:
    """Verify Space/Enter Push-to-Talk triggers, PTY termios restoration, and early stop_event."""
    print("\n--- Test 5: Push-to-Talk Activation & POSIX PTY Restoration ---")

    fb = iter(["x", " ", "", "q"])
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb), output_fn=lambda _s: None) is True
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb), output_fn=lambda _s: None) is True
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb), output_fn=lambda _s: None) is False

    if sys.platform != "win32":
        import pty
        import termios

        lflag_mask = termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN

        def _pty_send(seq: bytes) -> bool:
            m_fd, s_fd = pty.openpty()
            orig = termios.tcgetattr(s_fd)
            s_in = os.fdopen(s_fd, "r", buffering=1, closefd=False)
            s_out = os.fdopen(s_fd, "w", buffering=1, closefd=False)
            def _write_seq() -> None:
                try:
                    os.write(m_fd, seq)
                except OSError:
                    pass

            t = threading.Timer(0.03, _write_seq)
            t.start()
            try:
                out = wait_for_ptt_trigger(input_stream=s_in, output_stream=s_out, output_fn=lambda _s: None)
                restored = termios.tcgetattr(s_fd)
                assert (orig[3] & lflag_mask) == (restored[3] & lflag_mask), "TTY flags were not restored!"
                return out
            finally:
                t.cancel()
                s_in.close()
                s_out.close()
                os.close(m_fd)
                os.close(s_fd)

        assert _pty_send(b" ") is True
        assert _pty_send(b"\r") is True
        assert _pty_send(b"q") is False

    else:
        print("  [Skip] POSIX terminal checks unavailable on Windows.")

    # Verify PTT stop_event concludes speech capture before 2000ms silence cutoff elapses
    ptt_stop = threading.Event()
    ptt_frames = synth_speech_frames(voice, "Short push to talk test.", trailing_silence_frames=0)
    spy = ContinuousSpyBackend()
    spy.start()
    spy.queue_capture(ptt_frames)
    timer = threading.Timer(0.16, ptt_stop.set)
    timer.start()
    try:
        cap = listen_and_endpoint(
            vad=vad,
            silence_threshold_ms=2000.0,
            listen_timeout_sec=4.0,
            audio_backend=spy,
            keep_backend_open=True,
            stop_event=ptt_stop,
        )
        assert cap is not None and 0 < len(cap[0]) < (len(ptt_frames) + 25) * FRAME_SIZE
    finally:
        timer.cancel()
        spy.close()

    print("  • Fallback triggers and stop_event verified")
    print("  [PASS] Push-to-Talk gating and cleanup verified cleanly!")
    return True


def main() -> None:
    print("=" * 72)
    print(" Stage 24.5: Persistent Audio, Ambient Calibration & Activation Battery")
    print("=" * 72)

    t0 = time.perf_counter()
    whisper_mgr = WhisperServerManager()
    whisper_mgr.ensure_running()

    try:
        voice = load_piper_voice(DEFAULT_PIPER_MODEL)
        vad = SileroVAD(DEFAULT_VAD_MODEL)

        assert test_1_zero_reinit_across_five_turns(voice, vad)
        assert test_2_carryover_continuity_across_barge_in(voice, vad)
        assert test_3_ambient_rms_calibration_and_rejection()
        assert test_4_wake_word_precision_and_inline_extraction(voice, vad)
        assert test_5_push_to_talk_triggers_and_pty_restoration(voice, vad)
    finally:
        whisper_mgr.shutdown()

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"  >>> ALL 5 STAGE 24 PERSISTENCE & ACTIVATION TESTS PASSED in {elapsed:.2f}s! <<<")
    print("=" * 72)


if __name__ == "__main__":
    main()
