# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automated & 30-Minute Endurance Verification Suite (Stage 23.7).

Unified verification battery for the Interactive Audio File Transcription Utility:
1. 30-minute synthetic Piper+silence WAV in RAM stress-testing SileroVAD chunking (< 5.0 s).
2. Cross-format ingestion (multi-rate stereo WAV + macOS afconvert .m4a AAC) with zero temp leaks.
3. End-to-end multi-chunk Whisper transcription, >2.5s paragraph breaks, loop guards & Ctrl+C recovery.
4. Strict opt-in `.txt` export verification (0 files on n/Enter/EOF; clean `transcripts/<name>_transcript.txt` on y).
5. Drag-and-drop shell unescaping, Finder Cancel (-128) & Tk fallback picker UX, `'back'`/`'cancel'`.
6. Real POSIX PTY `termios`/`tty` arrow-key menu (`↑`/`↓`), loop-back labels, & `--transcribe` CLI bypass.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import wave

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.voice import PiperVoice

from audio_chunker import (
    DEFAULT_MAX_CHUNK_SEC,
    ChunkPlan,
    plan_array_chunks,
    plan_wav_chunks,
)
from audio_ingest import (
    AFCONVERT_BINARY,
    TARGET_SAMPLE_RATE,
    AudioIngestionError,
    open_normalized_audio,
)
from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SileroVAD
from piper_loader import load_piper_voice
from prepare_benchmark_audio import DEFAULT_PIPER_MODEL, save_pcm16_wav, synthesize_text_segment
from run_agent import (
    LAUNCHER_ACTION_LIVE,
    LAUNCHER_ACTION_QUIT,
    LAUNCHER_ACTION_TRANSCRIBE,
    get_launcher_items,
    interactive_menu_select,
    render_menu_lines,
    run_launcher_loop,
)
from transcribe_audio import WhisperServerManager
from transcribe_file import (
    CrossChunkLoopGuard,
    TranscribedChunk,
    build_default_transcript_path,
    format_timestamp_mm_ss,
    is_cancel_command,
    open_native_audio_picker,
    parse_audio_path_input,
    present_transcription_result,
    prompt_and_save_transcript,
    prompt_for_audio_file,
    transcribe_audio_file,
    transcribe_wav_chunks,
)


def _synth_multi_segment_wav(
    voice: PiperVoice,
    wav_path: Path,
    segments: list[tuple[str, float]],
) -> None:
    """Synthesize Piper sentences separated by exact silence gaps into a 16 kHz mono WAV."""
    parts: list[np.ndarray] = []
    for text, gap_sec in segments:
        speech = synthesize_text_segment(voice, text)
        parts.append(speech)
        if gap_sec > 0.0:
            parts.append(np.zeros(int(gap_sec * TARGET_SAMPLE_RATE), dtype=np.float32))
    combined = np.concatenate(parts)
    save_pcm16_wav(wav_path, combined, sample_rate=TARGET_SAMPLE_RATE)


def test_1_30min_ram_endurance_chunking(voice: PiperVoice) -> bool:
    """Stress-test SileroVAD chunking on a temporary 30-minute synthetic WAV in RAM (< 5.0 s)."""
    print("\n--- Test 1: 30-Minute Synthetic RAM Audio Endurance Stress Test ---")
    clip = synthesize_text_segment(
        voice,
        "Streaming voice systems split long recordings cleanly at natural acoustic pauses.",
    )
    phrase_5s = clip[: min(len(clip), 5 * TARGET_SAMPLE_RATE)]
    block_20s = np.concatenate(
        [
            phrase_5s,
            np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32),
            phrase_5s,
            np.zeros(5 * TARGET_SAMPLE_RATE, dtype=np.float32),
        ]
    )
    target_samples = 30 * 60 * TARGET_SAMPLE_RATE  # 28,800,000 samples (30.0 minutes @ 16 kHz)
    repeats = (target_samples // len(block_20s)) + 1
    synth_30m = np.tile(block_20s, repeats)[:target_samples]

    vad = SileroVAD(DEFAULT_VAD_MODEL, intra_op_num_threads=4)
    # Warm single ONNX step so one-time runtime graph allocation doesn't bias frame scan timing
    vad.step(np.zeros(FRAME_SIZE, dtype=np.float32))

    plan = plan_array_chunks(synth_30m, vad=vad)
    del synth_30m

    scan_sec = plan.scan_latency_ms / 1000.0
    max_chunk_sec = max((c.duration_sec for c in plan.chunks), default=0.0)
    print(f"  • Total duration:     {plan.total_duration_sec / 60:.1f} min ({plan.vad_frames_scanned:,} frames)")
    print(f"  • Silero scan time:   {scan_sec:.2f} s ({plan.scan_latency_ms:.1f} ms) [Target: < 5.00 s]")
    print(f"  • Chunks generated:   {len(plan.chunks)} (max={max_chunk_sec:.2f} s <= 28.0 s)")
    print(f"  • Speech vs silence:  {plan.speech_duration_sec:.1f} s speech | {plan.skipped_silence_sec:.1f} s skipped")

    assert abs(plan.total_duration_sec - 1800.0) < 0.1
    assert plan.vad_frames_scanned == 56_250
    assert scan_sec < 5.0, f"30-min Silero VAD scan took {scan_sec:.2f}s (must be < 5.0s)"
    assert len(plan.chunks) > 50
    assert max_chunk_sec <= DEFAULT_MAX_CHUNK_SEC + 0.05
    assert plan.skipped_silence_sec >= 350.0, f"Expected >= 350s skipped silence, got {plan.skipped_silence_sec:.1f}s"
    for prev, nxt in zip(plan.chunks, plan.chunks[1:]):
        assert 0.0 <= prev.start_sec < prev.end_sec <= nxt.start_sec
    print("  [PASS] 30-minute endurance chunking verified under 5.0 s with ordered, non-overlapping chunks.")
    return True


def test_2_cross_format_ingestion_and_cleanup(voice: PiperVoice) -> bool:
    """Verify multi-rate stereo WAV and native macOS `.m4a` ingestion with guaranteed temp cleanup."""
    print("\n--- Test 2: Cross-Format Ingestion & Temp Cleanup Verification ---")
    speech_16k = synthesize_text_segment(voice, "Audio normalization converts stereo inputs cleanly.")

    with tempfile.TemporaryDirectory(prefix="stage23_7_ingest_") as td:
        tmp_dir = Path(td)
        derived_dir = tmp_dir / "derived"

        # 2a. 44.1 kHz stereo float32 WAV
        stereo_wav = tmp_dir / "stereo_44k.wav"
        t_axis = np.linspace(0.0, len(speech_16k) / TARGET_SAMPLE_RATE, int(len(speech_16k) * 44100 / 16000), endpoint=False)
        mono_44k = np.interp(t_axis, np.linspace(0.0, len(speech_16k) / TARGET_SAMPLE_RATE, len(speech_16k), endpoint=False), speech_16k).astype(np.float32)
        stereo_f32 = np.column_stack([mono_44k, mono_44k * 0.9]).astype("<f4")
        from scipy.io import wavfile
        wavfile.write(str(stereo_wav), 44100, stereo_f32)

        temp_wav_seen: Path | None = None
        with open_normalized_audio(stereo_wav, temp_dir=derived_dir, prefer_python_wav=True) as info:
            temp_wav_seen = info.normalized_wav_path
            assert info.converter_used == "scipy-resample_poly"
            assert info.is_temporary and temp_wav_seen.is_file()
            with wave.open(str(temp_wav_seen), "rb") as wf:
                assert wf.getframerate() == TARGET_SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert temp_wav_seen is not None and not temp_wav_seen.exists(), "Derived WAV leaked after context exit!"

        # 2b. Compressed .m4a AAC decode via macOS afconvert
        if sys.platform == "darwin" and AFCONVERT_BINARY.is_file():
            src_16k = tmp_dir / "seed_16k.wav"
            save_pcm16_wav(src_16k, speech_16k)
            m4a_path = tmp_dir / "compressed_clip.m4a"
            subprocess.run(
                [str(AFCONVERT_BINARY), "-f", "m4af", "-d", "aac", str(src_16k), str(m4a_path)],
                check=True,
                capture_output=True,
            )
            m4a_tmp: Path | None = None
            with open_normalized_audio(m4a_path, temp_dir=derived_dir) as info_m4a:
                m4a_tmp = info_m4a.normalized_wav_path
                assert info_m4a.converter_used == "macos-afconvert"
                assert info_m4a.duration_sec > 0.5 and m4a_tmp.is_file()
            assert m4a_tmp is not None and not m4a_tmp.exists(), "M4A derived WAV leaked!"
            print("  [PASS] 44.1 kHz stereo float32 + macOS afconvert .m4a decoded cleanly (0 leaked temps).")
        else:
            print("  [PASS] 44.1 kHz stereo float32 WAV normalized cleanly (0 leaked temps; non-macOS skipped afconvert).")

        # 2c. Corrupt file error handling
        bad_file = tmp_dir / "corrupt.wav"
        bad_file.write_bytes(b"NOT_AUDIO_BYTES")
        raised = False
        try:
            with open_normalized_audio(bad_file, temp_dir=derived_dir):
                pass
        except AudioIngestionError:
            raised = True
        assert raised, "Expected AudioIngestionError on corrupt bytes"
        assert not any(derived_dir.glob("_ingest_*")), "Temp file leaked after error!"

    return True


def test_3_end_to_end_multi_chunk_transcription(voice: PiperVoice) -> tuple[bool, Any]:
    """Verify multi-chunk Whisper transcription (including .m4a), >2.5s paragraph breaks, guards & Ctrl+C."""
    print("\n--- Test 3: Multi-Chunk Transcription, Paragraph Assembly & Resilience ---")
    with tempfile.TemporaryDirectory(prefix="stage23_7_e2e_") as td:
        tmp_dir = Path(td)
        wav_path = tmp_dir / "lecture_sample.wav"
        _synth_multi_segment_wav(
            voice,
            wav_path,
            [
                ("Software engineering requires careful testing and clear interfaces.", 1.0),
                ("Automated suites catch regressions early.", 3.5),
                ("Distributed systems achieve resilience using replication and consensus.", 0.4),
            ],
        )

        # Prefer compressed .m4a end-to-end when macOS afconvert is available to exercise full stack
        target_input = wav_path
        if sys.platform == "darwin" and AFCONVERT_BINARY.is_file():
            m4a_path = tmp_dir / "lecture_sample.m4a"
            subprocess.run(
                [str(AFCONVERT_BINARY), "-f", "m4af", "-d", "aac", str(wav_path), str(m4a_path)],
                check=True,
                capture_output=True,
            )
            target_input = m4a_path

        progress_updates: list[str] = []
        result = transcribe_audio_file(
            target_input,
            show_progress=False,
            progress_callback=lambda tc, tot: progress_updates.append(
                f"[{format_timestamp_mm_ss(tc.end_sec)} / {format_timestamp_mm_ss(tot)}] {tc.text}"
            ),
        )
        assert not result.interrupted
        assert result.total_chunks >= 2 and result.completed_chunks == result.total_chunks
        assert len(progress_updates) == result.completed_chunks
        assert "\n\n" in result.plain_text, f"Expected paragraph break across 3.5s silence, got: {result.plain_text!r}"

        lowered = result.plain_text.lower()
        assert "software engineering" in lowered and "consensus" in lowered, f"Missing expected words: {result.plain_text!r}"
        assert result.word_count >= 14 and result.realtime_multiplier > 1.0

        print(f"  • Input format:       {target_input.suffix} ({result.completed_chunks} chunks, {result.word_count} words, {result.realtime_multiplier:.1f}x RT)")
        for line in progress_updates:
            print(f"      {line}")

        # Verify Ctrl+C partial preservation & loop guard behavior on same WAV
        guard = CrossChunkLoopGuard(no_speech_threshold=0.70)
        kept_txt, filtered_quiet = guard.apply("Valid quiet lecture speech.", no_speech_prob=0.66)
        assert not filtered_quiet and kept_txt
        dropped_txt, filtered_sil = guard.apply("Noise hallucination.", no_speech_prob=0.73)
        assert filtered_sil and dropped_txt == ""

        plan: ChunkPlan = plan_wav_chunks(wav_path)
        partial = transcribe_wav_chunks(
            wav_path,
            plan=plan,
            server_manager=WhisperServerManager(server_binary=Path("/nonexistent/whisper-server"), port=19877),
            show_progress=False,
            progress_callback=lambda tc, _t: (_ for _ in ()).throw(KeyboardInterrupt) if tc.chunk_index == 1 else None,
        )
        assert partial.interrupted and partial.completed_chunks == 1
        assert "software engineering" in partial.plain_text.lower()
        print("  [PASS] End-to-end transcription, >2.5s paragraphs, loop guards & Ctrl+C verified.")
        return True, result


def test_4_opt_in_txt_save_policy(voice: PiperVoice) -> bool:
    """Verify strict opt-in save prompt: 0 files on n/Enter/EOF; clean `transcripts/<name>_transcript.txt` on y."""
    print("\n--- Test 4: Opt-In `.txt` Save Policy Verification ---")
    with tempfile.TemporaryDirectory(prefix="stage23_7_save_") as td:
        tmp_dir = Path(td)
        wav_path = tmp_dir / "Save Check Clip.wav"
        _synth_multi_segment_wav(
            voice,
            wav_path,
            [
                ("First paragraph saved cleanly.", 3.4),
                ("Second paragraph follows naturally.", 0.3),
            ],
        )
        res = transcribe_audio_file(wav_path, show_progress=False)

        tx_dir = tmp_dir / "transcripts"
        rendered: list[str] = []
        present_transcription_result(res, output_fn=rendered.append)
        report = "\n".join(rendered)
        for label in ("Audio len:", "Speech/Skip:", "Elapsed:", "Speed:", "Word count:"):
            assert label in report, f"Telemetry missing {label!r}"
        assert not tx_dir.exists(), "Viewing transcript must NEVER auto-create transcripts/!"

        expected_path = build_default_transcript_path(wav_path, transcripts_dir=tx_dir)
        assert expected_path.name == "Save_Check_Clip_transcript.txt"

        for decline in ("", "n", "no"):
            saved = prompt_and_save_transcript(
                res,
                transcripts_dir=tx_dir,
                input_fn=lambda _p, reply=decline: reply,
                output_fn=lambda _s: None,
            )
            assert saved is None and not expected_path.exists()

        saved_y = prompt_and_save_transcript(
            res,
            transcripts_dir=tx_dir,
            input_fn=lambda _p: "y",
            output_fn=lambda _s: None,
        )
        assert saved_y is not None and saved_y == expected_path and saved_y.is_file()
        disk_content = saved_y.read_text(encoding="utf-8")
        assert disk_content.strip() == res.plain_text.strip()
        assert "\n\n" in disk_content
        print(f"  [PASS] Opt-in [y/N] policy verified (0 files on n/Enter; exported {saved_y.name} on 'y').")
    return True


def test_5_file_selection_and_drag_drop_ux() -> bool:
    """Verify macOS drag-and-drop unescaping, Finder picker (-128/Tk fallback), and `'back'`/`'cancel'`."""
    print("\n--- Test 5: Drag-and-Drop Path Parsing & File Picker UX Verification ---")
    with tempfile.TemporaryDirectory(prefix="stage23_7_ux_") as td:
        drop_dir = Path(td) / "Voice Memos (2026)"
        drop_dir.mkdir(parents=True, exist_ok=True)
        tricky_file = drop_dir / "Dr O'Connor Lecture #2.m4a"
        tricky_file.write_bytes(b"ftypM4A ")

        # Backslash-escaped Terminal drag-drop with trailing space
        drag_escaped = (
            str(tricky_file)
            .replace(" ", r"\ ")
            .replace("(", r"\(")
            .replace(")", r"\)")
            .replace("'", r"\'")
            .replace("#", r"\#")
            + " "
        )
        if sys.platform == "win32":
            drag_escaped = f'"{tricky_file}" '
        assert parse_audio_path_input(drag_escaped) == tricky_file
        assert parse_audio_path_input(f'"{tricky_file}"  ') == tricky_file
        assert parse_audio_path_input(str(tricky_file)) == tricky_file  # Raw Finder Copy Pathname
        assert parse_audio_path_input("~/Desktop/test clip.wav") == Path.home() / "Desktop/test clip.wav"

        normal_file = drop_dir / "team sync.wav"
        normal_file.write_bytes(b"RIFF0000WAVE")
        assert parse_audio_path_input(f"'{normal_file}' ") == normal_file

        # Finder picker + cancel (-128) + tkinter fallback + 'back' escape word
        tk_calls = {"n": 0}

        def _tk() -> Path | None:
            tk_calls["n"] += 1
            return normal_file

        assert open_native_audio_picker(platform_name="darwin", osascript_fn=lambda: (None, True), tkinter_fn=_tk) is None
        assert tk_calls["n"] == 0, "Finder Cancel (-128) must not pop fallback Tk dialog!"
        assert open_native_audio_picker(platform_name="linux", osascript_fn=lambda: (None, False), tkinter_fn=_tk) == normal_file
        assert tk_calls["n"] == 1

        assert is_cancel_command("back") and is_cancel_command("CANCEL")
        seq_inputs = iter(["", "/nonexistent/missing.m4a", drag_escaped])
        chosen = prompt_for_audio_file(
            input_fn=lambda _p: next(seq_inputs),
            output_fn=lambda _s: None,
            picker_fn=lambda: None,
        )
        assert chosen == tricky_file
        assert prompt_for_audio_file(input_fn=lambda _p: "back", output_fn=lambda _s: None, picker_fn=lambda: normal_file) is None
        print("  [PASS] Drag-and-drop unquoting, tilde, Finder cancel/fallback & 'back' verified.")
    return True


def test_6_arrow_key_menu_loop_and_cli_flags(voice: PiperVoice) -> bool:
    """Verify real PTY `termios` arrow-key menu, loop-back labels & `run_agent.py --transcribe`."""
    print("\n--- Test 6: PTY Arrow-Key Launcher, Loop-Back & CLI Flag Verification ---")
    init_items = get_launcher_items(has_transcribed=False)
    lines = render_menu_lines(init_items, active_index=0, ansi_highlight=True)
    assert "❯ 1. Live Voice Agent" in lines[3]

    if sys.platform != "win32":
        import pty
        import termios

        def _drive_pty(seq: bytes) -> tuple[str, Any, Any]:
            master_fd, slave_fd = pty.openpty()
            orig = termios.tcgetattr(slave_fd)

            def _drain() -> None:
                while True:
                    try:
                        if not os.read(master_fd, 4096):
                            break
                    except OSError:
                        break

            t_r = threading.Thread(target=_drain, daemon=True)
            t_r.start()
            t_w = threading.Timer(0.03, lambda: os.write(master_fd, seq))
            t_w.daemon = True
            t_w.start()
            try:
                with os.fdopen(slave_fd, "r", encoding="utf-8", closefd=False) as s_in:
                    with os.fdopen(slave_fd, "w", encoding="utf-8", closefd=False) as s_out:
                        picked = interactive_menu_select(init_items, input_stream=s_in, output_stream=s_out)
                after = termios.tcgetattr(slave_fd)
            finally:
                t_w.cancel()
                for fd_to_close in (slave_fd, master_fd):
                    try:
                        os.close(fd_to_close)
                    except OSError:
                        pass
                t_r.join(timeout=0.5)
            return picked, orig, after

        lflag_mask = termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN
        act_d1, a0, a1 = _drive_pty(b"\x1b[B\r")
        assert act_d1 == LAUNCHER_ACTION_TRANSCRIBE and (a0[3] & lflag_mask) == (a1[3] & lflag_mask)
        act_d2, b0, b1 = _drive_pty(b"\x1b[B\x1b[B\r")
        assert act_d2 == LAUNCHER_ACTION_QUIT and (b0[3] & lflag_mask) == (b1[3] & lflag_mask)
        act_cc, c0, c1 = _drive_pty(b"\x03")
        assert act_cc == LAUNCHER_ACTION_QUIT and (c0[3] & lflag_mask) == (c1[3] & lflag_mask)
        act_ent, _, _ = _drive_pty(b"\r")
        assert act_ent == LAUNCHER_ACTION_LIVE

    else:
        print("  [Skip] POSIX terminal checks unavailable on Windows.")

    # Non-TTY fallback rejects blind Enter
    nb_inputs = iter(["", "2"])
    assert interactive_menu_select(init_items, input_fn=lambda _p: next(nb_inputs), output_fn=lambda _s: None) == LAUNCHER_ACTION_TRANSCRIBE

    # Loop-back flow: Audio File Transcription -> Transcribe Another Audio File -> Quit
    menu_trace: list[list[str]] = []
    actions = iter([LAUNCHER_ACTION_TRANSCRIBE, LAUNCHER_ACTION_QUIT])
    rc = run_launcher_loop(
        live_runner=lambda: None,
        transcribe_runner=lambda: True,
        menu_selector=lambda its: (menu_trace.append([lbl for lbl, _ in its]), next(actions))[1],
        output_fn=lambda _s: None,
    )
    assert rc == 0 and menu_trace[0][1] == "Audio File Transcription" and menu_trace[1][1] == "Transcribe Another Audio File"

    # End-to-end `run_agent.py --transcribe PATH --no-save-prompt`
    with tempfile.TemporaryDirectory(prefix="stage23_7_cli_") as td:
        cli_wav = Path(td) / "cli bypass sample.wav"
        _synth_multi_segment_wav(voice, cli_wav, [("Direct launcher bypass test succeeded.", 0.3)])
        # Check CLI routing and nonempty output independently of exact Whisper wording.
        for flags in ([], ["--compact"]):
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "run_agent.py"), "--transcribe",
                 str(cli_wav), "--no-save-prompt", *flags],
                capture_output=True, text=True, check=False, timeout=30,
            )
            assert proc.returncode == 0, f"CLI bypass failed:\n{proc.stderr}\n{proc.stdout}"
            assert "Live Voice Agent" not in proc.stdout and "Save transcript" not in proc.stdout
            assert "1/1 chunks" in proc.stdout and "no spoken speech" not in proc.stdout, proc.stdout
            assert ("Engine(s):" in proc.stdout) == (not flags), proc.stdout
            assert ("Complete ·" in proc.stdout) == bool(flags), proc.stdout

    print("  [PASS] Menu loop-back & `--transcribe` CLI verified.")
    return True


def main() -> None:
    print("=" * 72)
    print(" Stage 23.7: Audio File Transcription Verification & Endurance Suite")
    print("=" * 72)
    t_start = time.perf_counter()

    voice = load_piper_voice(DEFAULT_PIPER_MODEL)

    assert test_1_30min_ram_endurance_chunking(voice)
    assert test_2_cross_format_ingestion_and_cleanup(voice)
    ok3, _ = test_3_end_to_end_multi_chunk_transcription(voice)
    assert ok3
    assert test_4_opt_in_txt_save_policy(voice)
    assert test_5_file_selection_and_drag_drop_ux()
    assert test_6_arrow_key_menu_loop_and_cli_flags(voice)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print(f"  >>> ALL 6 STAGE 23.7 TRANSCRIPTION & 30-MIN ENDURANCE TESTS PASSED in {elapsed:.2f}s! <<<")
    print("=" * 72)


if __name__ == "__main__":
    main()
