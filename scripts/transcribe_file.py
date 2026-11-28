"""Long-Audio Chunked Whisper Runner & Streaming Progress (Stage 23.3).

Coordinates Stage 23.1 (`audio_ingest`) and Stage 23.2 (`audio_chunker`) with a single
resident `WhisperServerManager` instance (`30.0s` per-chunk HTTP timeout and clean
`whisper-cli` fallback), room/lecture-calibrated hallucination + loop guards,
progressive `[MM:SS / MM:SS]` terminal output, and clean `Ctrl+C` partial capture.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
from urllib.error import URLError

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

from audio_chunker import (
    DEFAULT_MAX_CHUNK_SEC,
    DEFAULT_TARGET_CHUNK_SEC,
    ChunkPlan,
    SpeechChunk,
    extract_wav_segment,
    plan_wav_chunks,
)
from audio_ingest import TARGET_SAMPLE_RATE, open_normalized_audio
from detect_speech import DEFAULT_VAD_MODEL, SileroVAD
from transcribe_audio import (
    WhisperServerManager,
    audio_array_to_pcm16_wav_bytes,
    clean_transcript,
    get_default_server_manager,
    transcribe_via_cli,
    transcribe_via_server_detailed,
)


DEFAULT_CHUNK_TIMEOUT_SEC = 30.0
DEFAULT_LONG_NO_SPEECH_THRESHOLD = 0.70
DEFAULT_PARAGRAPH_PAUSE_SEC = 2.5
DEFAULT_TRANSCRIPTS_DIR = Path("transcripts")

_KNOWN_UNCERTAIN_LOOP_PHRASES = frozenset(
    {
        "thank you",
        "thank you very much",
        "thanks",
        "thanks for watching",
        "please subscribe",
        "you",
        "bye",
        "bye bye",
        "okay",
        "ok",
        "so",
        "right",
        "yeah",
        "hmm",
        "uh",
        "um",
    }
)


@dataclass(frozen=True)
class TranscribedChunk:
    """Result for one VAD speech chunk processed through Whisper and guards."""

    chunk_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    preceding_silence_sec: float
    text: str
    no_speech_prob: float
    latency_ms: float
    engine_used: str
    was_filtered: bool = False


def _clean_chunk_spacing(text: str) -> str:
    """Normalize internal whitespace and orphan spaces before punctuation."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return ""
    return re.sub(r"\s+([,;!?]|\.(?!\.))", r"\1", normalized)


def _capitalize_paragraph_start(paragraph: str) -> str:
    """Capitalize sentence-initial lowercase word unless camelCase/brand (e.g., iOS, macOS)."""
    if paragraph and paragraph[0].islower() and (len(paragraph) == 1 or not paragraph[1].isupper()):
        return paragraph[0].upper() + paragraph[1:]
    return paragraph


def assemble_paragraphs(
    chunks: list[TranscribedChunk],
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
) -> list[str]:
    """Group non-empty chunks into paragraphs, inserting breaks after > paragraph_pause_sec pauses."""
    grouped: list[list[str]] = []
    last_kept_end_sec: float | None = None

    for chunk in chunks:
        cleaned = _clean_chunk_spacing(chunk.text)
        if not cleaned:
            continue

        if last_kept_end_sec is None:
            grouped.append([cleaned])
        else:
            effective_pause = max(chunk.preceding_silence_sec, chunk.start_sec - last_kept_end_sec)
            if effective_pause > paragraph_pause_sec:
                grouped.append([cleaned])
            else:
                grouped[-1].append(cleaned)
        last_kept_end_sec = chunk.end_sec

    paragraphs: list[str] = []
    for parts in grouped:
        joined = _clean_chunk_spacing(" ".join(parts))
        if joined:
            paragraphs.append(_capitalize_paragraph_start(joined))
    return paragraphs


def assemble_plain_text(
    chunks: list[TranscribedChunk],
    paragraph_pause_sec: float = DEFAULT_PARAGRAPH_PAUSE_SEC,
) -> str:
    """Reassemble clean plain text with automatic double-newline paragraph breaks."""
    return "\n\n".join(assemble_paragraphs(chunks, paragraph_pause_sec=paragraph_pause_sec))


@dataclass(frozen=True)
class FileTranscriptionResult:
    """Complete or partial transcription run result across a long audio file."""

    source_path: Path
    total_duration_sec: float
    speech_duration_sec: float
    skipped_silence_sec: float
    scan_latency_ms: float
    transcribe_latency_ms: float
    total_chunks: int
    completed_chunks: int
    interrupted: bool
    chunks: list[TranscribedChunk]
    engines_used: list[str]

    @property
    def plain_text(self) -> str:
        """Assemble non-empty transcribed chunk text into clean paragraph-formatted plain text."""
        return assemble_plain_text(self.chunks)

    @property
    def word_count(self) -> int:
        """Count whitespace-delimited words in the assembled transcript."""
        text = self.plain_text
        return len(text.split()) if text else 0

    @property
    def elapsed_sec(self) -> float:
        """Total end-to-end processing time (Silero VAD scan + Whisper inference) in seconds."""
        return max(0.0, (self.scan_latency_ms + self.transcribe_latency_ms) / 1000.0)

    @property
    def realtime_multiplier(self) -> float:
        """Real-time processing speedup (audio_duration / wall_clock_elapsed)."""
        elapsed = self.elapsed_sec
        if elapsed <= 0.0 or self.total_duration_sec <= 0.0:
            return 0.0
        return self.total_duration_sec / elapsed


def format_timestamp_mm_ss(seconds: float) -> str:
    """Format seconds cleanly as MM:SS (or HH:MM:SS for >= 60 minutes)."""
    total_sec = max(0, round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _normalize_for_loop(text: str) -> str:
    """Normalize text for duplicate/repetition loop matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _collapse_intra_chunk_loops(text: str) -> tuple[str, bool]:
    """Detect or suppress degenerate Whisper repetition loops inside a single chunk.

    Returns:
        (resulting_text, was_dropped_or_suppressed)
    """
    stripped = re.sub(r"\s+", " ", text).strip()
    if not stripped:
        return "", True

    # 1. Check sentence/clause-level runaway repetition (e.g. "Thank you. Thank you. Thank you. Thank you.")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    if len(sentences) >= 4:
        norm_sents = [_normalize_for_loop(s) for s in sentences]
        non_empty_norms = [n for n in norm_sents if n]
        if non_empty_norms and len(set(non_empty_norms)) == 1 and len(non_empty_norms) >= 4:
            return "", True

    # 2. Check trailing consecutive multi-word n-gram loop (>= 4 repeats at end of chunk)
    words = stripped.split()
    norm_words = [_normalize_for_loop(w) for w in words]
    n_words = len(words)
    if n_words >= 8:
        for gram_len in range(1, 9):
            if gram_len * 4 > n_words:
                break
            tail_pattern = norm_words[n_words - gram_len : n_words]
            if not any(tail_pattern):
                continue
            repeat_count = 1
            pos = n_words - (2 * gram_len)
            while pos >= 0 and norm_words[pos : pos + gram_len] == tail_pattern:
                repeat_count += 1
                pos -= gram_len
            if repeat_count >= 4:
                # If the entire chunk is basically that loop, drop it cleanly;
                # otherwise trim the trailing stuttering loop down to 1 natural occurrence.
                prefix_len = n_words - (repeat_count * gram_len)
                if prefix_len <= 1:
                    return "", True
                kept = " ".join(words[: prefix_len + gram_len]).strip()
                return kept, False

    return stripped, False


class CrossChunkLoopGuard:
    """Stateful guard that filters room/lecture hallucinations and repeated cross-chunk loops."""

    def __init__(self, no_speech_threshold: float = DEFAULT_LONG_NO_SPEECH_THRESHOLD) -> None:
        self.no_speech_threshold = no_speech_threshold
        self._recent_norms: list[str] = []

    def reset(self) -> None:
        """Reset recorded chunk history."""
        self._recent_norms.clear()

    def apply(self, text: str, no_speech_prob: float) -> tuple[str, bool]:
        """Validate candidate text for one chunk and record non-empty patterns.

        Returns:
            (accepted_text, was_filtered)
        """
        cleaned = clean_transcript(
            text,
            no_speech_prob=no_speech_prob,
            no_speech_threshold=self.no_speech_threshold,
        )
        if not cleaned:
            return "", True

        collapsed, dropped = _collapse_intra_chunk_loops(cleaned)
        if dropped or not collapsed:
            return "", True

        norm = _normalize_for_loop(collapsed)
        if not norm:
            return "", True

        # Re-run clean_transcript after intra-chunk collapsing in case a prefix trimmed to an artifact
        rechecked = clean_transcript(
            collapsed,
            no_speech_prob=no_speech_prob,
            no_speech_threshold=self.no_speech_threshold,
        )
        if not rechecked:
            return "", True

        consecutive_same = 0
        for prev in reversed(self._recent_norms):
            if prev == norm:
                consecutive_same += 1
            else:
                break

        self._recent_norms.append(norm)
        words = norm.split()

        # Suppress if identical text repeats 3+ consecutive chunks (runaway Whisper state),
        # or repeats 2+ consecutive chunks as a short low-confidence / silence-prior artifact.
        if consecutive_same >= 2:
            return "", True
        if (
            consecutive_same >= 1
            and len(words) <= 6
            and (no_speech_prob >= 0.45 or norm in _KNOWN_UNCERTAIN_LOOP_PHRASES)
        ):
            return "", True

        return rechecked, False


def _clean_server_segments(
    raw_text: str,
    avg_no_speech_prob: float,
    segments: list[dict[str, Any]],
    no_speech_threshold: float,
) -> tuple[str, float]:
    """Filter verbose_json segments by calibrated no_speech_threshold before chunk cleaning."""
    if not segments:
        cleaned = clean_transcript(
            raw_text,
            no_speech_prob=avg_no_speech_prob,
            no_speech_threshold=no_speech_threshold,
        )
        return cleaned, avg_no_speech_prob

    kept_parts: list[str] = []
    kept_probs: list[float] = []
    for seg in segments:
        seg_prob = float(seg.get("no_speech_prob", 0.0))
        seg_raw = str(seg.get("text", ""))
        seg_stripped = re.sub(r"\[.*?\]|\(.*?\)", "", seg_raw).strip()
        if not seg_stripped or seg_prob >= no_speech_threshold:
            continue
        kept_parts.append(seg_stripped)
        kept_probs.append(seg_prob)

    if not kept_parts:
        return "", avg_no_speech_prob

    joined = re.sub(r"\s+", " ", " ".join(kept_parts)).strip()
    effective_prob = float(np.mean(kept_probs)) if kept_probs else avg_no_speech_prob
    cleaned = clean_transcript(
        joined,
        no_speech_prob=effective_prob,
        no_speech_threshold=no_speech_threshold,
    )
    return cleaned, effective_prob


def transcribe_chunk(
    samples_16k: np.ndarray,
    server_manager: WhisperServerManager,
    chunk_timeout_sec: float = DEFAULT_CHUNK_TIMEOUT_SEC,
    no_speech_threshold: float = DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    allow_cli_fallback: bool = True,
    prefer_server: bool = True,
) -> tuple[str, float, float, str, bool]:
    """Transcribe one 16 kHz mono float32 segment using resident whisper-server or CLI fallback.

    Returns:
        (cleaned_text, no_speech_prob, latency_ms, engine_used, server_healthy)
    """
    t0 = time.perf_counter()
    wav_bytes = audio_array_to_pcm16_wav_bytes(samples_16k, sample_rate=TARGET_SAMPLE_RATE)

    if prefer_server:
        try:
            raw_text, avg_prob, segments = transcribe_via_server_detailed(
                wav_bytes,
                server_url=server_manager.url,
                timeout=chunk_timeout_sec,
                response_format="verbose_json",
                extra_fields={
                    "no_language_probabilities": "true",
                    "no_speech_thold": f"{no_speech_threshold:.2f}",
                },
            )
            cleaned, eff_prob = _clean_server_segments(
                raw_text=raw_text,
                avg_no_speech_prob=avg_prob,
                segments=segments,
                no_speech_threshold=no_speech_threshold,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return cleaned, eff_prob, latency_ms, "whisper-server (loopback)", True
        except (URLError, TimeoutError, ConnectionRefusedError, OSError):
            if not allow_cli_fallback:
                raise
            server_healthy = server_manager.is_running()
    else:
        if not allow_cli_fallback:
            raise RuntimeError("whisper-server disabled and allow_cli_fallback is False")
        server_healthy = False

    with tempfile.TemporaryDirectory(prefix="whisper_chunk_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "chunk.wav"
        with open(tmp_wav, "wb") as f:
            f.write(wav_bytes)
        raw_cli = transcribe_via_cli(
            tmp_wav,
            model_path=server_manager.model_path,
            timeout=max(60.0, chunk_timeout_sec * 2.0),
        )

    cleaned_cli = clean_transcript(
        raw_cli,
        no_speech_prob=0.0,
        no_speech_threshold=no_speech_threshold,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return cleaned_cli, 0.0, latency_ms, "whisper-cli (subprocess fallback)", server_healthy


def transcribe_wav_chunks(
    wav_path: Path,
    plan: ChunkPlan,
    source_path: Path | None = None,
    server_manager: WhisperServerManager | None = None,
    chunk_timeout_sec: float = DEFAULT_CHUNK_TIMEOUT_SEC,
    no_speech_threshold: float = DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    allow_cli_fallback: bool = True,
    show_progress: bool = True,
    progress_callback: Callable[[TranscribedChunk, float], None] | None = None,
) -> FileTranscriptionResult:
    """Transcribe all planned SpeechChunks sequentially with streaming output and Ctrl+C resilience."""
    display_src = source_path if source_path is not None else wav_path
    manager = server_manager if server_manager is not None else get_default_server_manager()
    server_ready = manager.ensure_running(timeout_sec=6.0)

    guard = CrossChunkLoopGuard(no_speech_threshold=no_speech_threshold)
    completed: list[TranscribedChunk] = []
    engines: list[str] = []
    interrupted = False

    t_start = time.perf_counter()
    total_str = format_timestamp_mm_ss(plan.total_duration_sec)

    try:
        for chunk in plan.chunks:
            seg = extract_wav_segment(wav_path, chunk.start_sample, chunk.end_sample)
            candidate_text, nsp, lat_ms, engine, server_ready = transcribe_chunk(
                seg,
                server_manager=manager,
                chunk_timeout_sec=chunk_timeout_sec,
                no_speech_threshold=no_speech_threshold,
                allow_cli_fallback=allow_cli_fallback,
                prefer_server=server_ready,
            )
            if engine not in engines:
                engines.append(engine)

            final_text, was_filtered = guard.apply(candidate_text, no_speech_prob=nsp)
            tc = TranscribedChunk(
                chunk_index=chunk.chunk_index,
                start_sec=chunk.start_sec,
                end_sec=chunk.end_sec,
                duration_sec=chunk.duration_sec,
                preceding_silence_sec=chunk.preceding_silence_sec,
                text=final_text,
                no_speech_prob=nsp,
                latency_ms=lat_ms,
                engine_used=engine,
                was_filtered=was_filtered,
            )
            completed.append(tc)

            if progress_callback is not None:
                progress_callback(tc, plan.total_duration_sec)
            elif show_progress and tc.text:
                cur_str = format_timestamp_mm_ss(tc.end_sec)
                print(f"[{cur_str} / {total_str}] {tc.text}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        if show_progress:
            print(
                f"\n⚠️  Interrupted (Ctrl+C). Preserved {len(completed)}/{len(plan.chunks)} completed chunks.",
                flush=True,
            )

    transcribe_ms = (time.perf_counter() - t_start) * 1000.0
    return FileTranscriptionResult(
        source_path=display_src,
        total_duration_sec=plan.total_duration_sec,
        speech_duration_sec=plan.speech_duration_sec,
        skipped_silence_sec=plan.skipped_silence_sec,
        scan_latency_ms=plan.scan_latency_ms,
        transcribe_latency_ms=transcribe_ms,
        total_chunks=len(plan.chunks),
        completed_chunks=len(completed),
        interrupted=interrupted,
        chunks=completed,
        engines_used=engines,
    )


def transcribe_audio_file(
    input_path: Path,
    server_manager: WhisperServerManager | None = None,
    vad: SileroVAD | None = None,
    chunk_timeout_sec: float = DEFAULT_CHUNK_TIMEOUT_SEC,
    no_speech_threshold: float = DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    allow_cli_fallback: bool = True,
    show_progress: bool = True,
    progress_callback: Callable[[TranscribedChunk, float], None] | None = None,
) -> FileTranscriptionResult:
    """Ingest, VAD-chunk, and progressively transcribe any supported audio file cleanly."""
    with open_normalized_audio(input_path) as ingested:
        plan = plan_wav_chunks(
            ingested.normalized_wav_path,
            vad=vad,
            target_chunk_sec=target_chunk_sec,
            max_chunk_sec=max_chunk_sec,
        )
        if not plan.chunks:
            return FileTranscriptionResult(
                source_path=input_path,
                total_duration_sec=plan.total_duration_sec,
                speech_duration_sec=0.0,
                skipped_silence_sec=plan.total_duration_sec,
                scan_latency_ms=plan.scan_latency_ms,
                transcribe_latency_ms=0.0,
                total_chunks=0,
                completed_chunks=0,
                interrupted=False,
                chunks=[],
                engines_used=[],
            )
        return transcribe_wav_chunks(
            ingested.normalized_wav_path,
            plan=plan,
            source_path=input_path,
            server_manager=server_manager,
            chunk_timeout_sec=chunk_timeout_sec,
            no_speech_threshold=no_speech_threshold,
            allow_cli_fallback=allow_cli_fallback,
            show_progress=show_progress,
            progress_callback=progress_callback,
        )


def format_telemetry_summary(result: FileTranscriptionResult) -> str:
    """Format Stage 23.4 runtime telemetry lines for terminal display."""
    total_dur = max(0.0, result.total_duration_sec)
    speech_pct = (result.speech_duration_sec / total_dur * 100.0) if total_dur > 0.0 else 0.0
    skip_pct = (result.skipped_silence_sec / total_dur * 100.0) if total_dur > 0.0 else 0.0
    scan_s = result.scan_latency_ms / 1000.0
    stt_s = result.transcribe_latency_ms / 1000.0
    status = (
        f"PARTIAL (Ctrl+C: {result.completed_chunks}/{result.total_chunks} chunks)"
        if result.interrupted
        else f"COMPLETE ({result.completed_chunks}/{result.total_chunks} chunks)"
    )
    engines = ", ".join(result.engines_used) if result.engines_used else "none"
    lines = [
        f"Status:      {status}",
        f"Audio len:   {format_timestamp_mm_ss(total_dur)} ({total_dur:.2f} s)",
        (
            f"Speech/Skip: {result.speech_duration_sec:.2f} s ({speech_pct:.1f}% speech) | "
            f"{result.skipped_silence_sec:.2f} s ({skip_pct:.1f}% silence skipped)"
        ),
        f"Elapsed:     {result.elapsed_sec:.2f} s (VAD scan: {scan_s:.2f} s | Whisper: {stt_s:.2f} s)",
        f"Speed:       {result.realtime_multiplier:.2f}x real-time",
        f"Word count:  {result.word_count:,} words",
        f"Engine(s):   {engines}",
    ]
    return "\n".join(lines)


def present_transcription_result(
    result: FileTranscriptionResult,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Print assembled plain-text paragraphs and runtime telemetry without writing to disk."""
    assembled = result.plain_text
    output_fn("\n" + "=" * 72)
    output_fn(f" Transcript: {result.source_path.name}")
    output_fn("=" * 72)
    output_fn(assembled if assembled else "(no spoken speech detected)")
    output_fn("-" * 72)
    output_fn(format_telemetry_summary(result))
    output_fn("=" * 72)
    return assembled


def build_default_transcript_path(
    source_path: Path,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
) -> Path:
    """Build default Git-ignored output path `transcripts/<name>_transcript.txt`."""
    raw_stem = source_path.stem or "audio"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_") or "audio"
    return transcripts_dir / f"{safe_stem}_transcript.txt"


def save_transcript_txt(text: str, destination: Path) -> Path:
    """Write assembled plain-text transcript as UTF-8 `.txt` to `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = text.rstrip() + "\n" if text.strip() else ""
    destination.write_text(payload, encoding="utf-8")
    return destination


def prompt_and_save_transcript(
    result: FileTranscriptionResult,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> Path | None:
    """Never auto-save; prompt explicitly `[y/N]` and save only when user opts in."""
    assembled = result.plain_text
    if not assembled:
        output_fn("No spoken text to save.")
        return None

    default_path = build_default_transcript_path(result.source_path, transcripts_dir=transcripts_dir)
    output_fn(f"Destination if saved: {default_path}")
    try:
        raw_reply = input_fn("Save transcript to .txt file? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        output_fn("")
        output_fn("Save cancelled; transcript kept in terminal only.")
        return None

    reply = raw_reply.strip().lower()
    if reply in {"y", "yes"}:
        saved = save_transcript_txt(assembled, default_path)
        output_fn(f"Saved transcript to: {saved}")
        return saved

    output_fn("Not saved to disk (terminal view only).")
    return None


def _synth_piper_wav(wav_path: Path, sentences_with_gaps: list[tuple[str, float]]) -> None:
    """Create a 16 kHz mono PCM16 WAV from Piper sentences separated by silence gaps."""
    from piper.voice import PiperVoice
    from prepare_benchmark_audio import DEFAULT_PIPER_MODEL, save_pcm16_wav, synthesize_text_segment

    voice = PiperVoice.load(str(DEFAULT_PIPER_MODEL))
    pieces: list[np.ndarray] = []
    for text, gap_sec in sentences_with_gaps:
        audio_16k = synthesize_text_segment(voice, text)
        pieces.append(audio_16k)
        if gap_sec > 0.0:
            pieces.append(np.zeros(int(gap_sec * TARGET_SAMPLE_RATE), dtype=np.float32))

    combined = np.concatenate(pieces)
    save_pcm16_wav(wav_path, combined, sample_rate=TARGET_SAMPLE_RATE)


def run_self_tests() -> bool:
    """Verify Stage 23.3 + 23.4 chunked Whisper runner, paragraph assembler, and opt-in save UX."""
    print("=" * 72)
    print(" Stage 23.3 + 23.4: Whisper Runner, Paragraph Assembler & Save UX")
    print("=" * 72)

    # Test 1: Calibrated room/lecture no_speech_threshold=0.70 + loop guards
    guard = CrossChunkLoopGuard(no_speech_threshold=0.70)
    txt_quiet, f_quiet = guard.apply("Today we discuss distributed consensus.", no_speech_prob=0.65)
    assert not f_quiet and "consensus" in txt_quiet, f"Expected 0.65 valid speech kept at 0.70 threshold, got {(txt_quiet, f_quiet)}"

    txt_sil, f_sil = guard.apply("Ghost hallucination on room noise.", no_speech_prob=0.72)
    assert f_sil and txt_sil == "", f"Expected >= 0.70 dropped, got {(txt_sil, f_sil)}"

    txt_intra, f_intra = guard.apply("Please stay tuned. Please stay tuned. Please stay tuned. Please stay tuned.", 0.10)
    assert f_intra and txt_intra == "", f"Expected intra-chunk repetition dropped, got {(txt_intra, f_intra)}"

    # Two distinct or non-uncertain multi-word sentences may repeat legitimately across chunks,
    # whereas 3+ consecutive identical chunks or 2+ short low-confidence phrases must be dropped.
    t_a1, f_a1 = guard.apply("Yes, I agree with you.", no_speech_prob=0.52)
    t_a2, f_a2 = guard.apply("Yes, I agree with you.", no_speech_prob=0.52)
    assert not f_a1 and t_a1 != ""
    assert f_a2 and t_a2 == "", "Expected 2nd short uncertain duplicate filtered by loop guard"

    t_b1, f_b1 = guard.apply("Algorithms determine asymptotic runtime complexity carefully.", 0.12)
    t_b2, f_b2 = guard.apply("Algorithms determine asymptotic runtime complexity carefully.", 0.12)
    t_b3, f_b3 = guard.apply("Algorithms determine asymptotic runtime complexity carefully.", 0.12)
    assert not f_b1 and not f_b2
    assert f_b3 and t_b3 == "", "Expected 3rd consecutive identical chunk filtered by loop guard"
    print("  [Pass 1/7] Calibrated no_speech >= 0.70 & cross/intra-chunk loop guards verified.")

    # Test 2: _clean_server_segments drops noisy segments while keeping adjacent speech segments
    cleaned_seg, eff_p = _clean_server_segments(
        raw_text="Lecture starts now. Thank you for watching.",
        avg_no_speech_prob=0.50,
        segments=[
            {"text": " Lecture starts now.", "no_speech_prob": 0.15},
            {"text": " Thank you.", "no_speech_prob": 0.85},
        ],
        no_speech_threshold=0.70,
    )
    assert cleaned_seg == "Lecture starts now.", f"Expected only clean segment kept, got {repr(cleaned_seg)}"
    assert eff_p < 0.30
    print("  [Pass 2/7] verbose_json segment-level no_speech filtering verified.")

    with tempfile.TemporaryDirectory(prefix="stage23_3_test_") as td:
        wav_p = Path(td) / "multi_chunk_piper.wav"
        _synth_piper_wav(
            wav_p,
            [
                ("Welcome to chapter one of the neural architecture overview.", 3.5),
                ("Distributed systems achieve fault tolerance using consensus.", 0.5),
            ],
        )

        # Test 3: End-to-end resident whisper-server multi-chunk transcription + streaming progress
        progress_lines: list[str] = []

        def _capture_prog(tc: TranscribedChunk, total_s: float) -> None:
            progress_lines.append(
                f"[{format_timestamp_mm_ss(tc.end_sec)} / {format_timestamp_mm_ss(total_s)}] {tc.text}"
            )

        res = transcribe_audio_file(
            wav_p,
            show_progress=False,
            progress_callback=_capture_prog,
        )
        assert not res.interrupted
        assert res.total_chunks == 2, f"Expected 2 speech chunks around 3.5s silence, got {res.total_chunks}"
        assert res.completed_chunks == 2
        assert len(progress_lines) == 2
        lowered = res.plain_text.lower()
        assert "welcome" in lowered and "overview" in lowered and "fault tolerance" in lowered, (
            f"Unexpected transcript: {repr(res.plain_text)}"
        )
        print(f"  [Pass 3/7] Multi-chunk resident whisper-server run verified ({res.completed_chunks}/2 chunks):")
        for line in progress_lines:
            print(f"      {line}")

        # Test 4: Simulated unreachable HTTP server -> clean whisper-cli subprocess fallback
        # Point binary to non-existent path so ensure_running() does not spawn a stray server,
        # while verifying BOTH direct HTTP ConnectionRefused fallback and plan-level fallback.
        dead_manager = WhisperServerManager(
            server_binary=Path("/nonexistent/whisper-server"),
            port=19876,
        )
        plan = plan_wav_chunks(wav_p)
        seg0 = extract_wav_segment(wav_p, plan.chunks[0].start_sample, plan.chunks[0].end_sample)
        fb_txt, _fb_nsp, _fb_lat, fb_eng, fb_srv_ok = transcribe_chunk(
            seg0,
            server_manager=dead_manager,
            allow_cli_fallback=True,
            prefer_server=True,
        )
        assert not fb_srv_ok
        assert fb_eng == "whisper-cli (subprocess fallback)"
        assert "welcome" in fb_txt.lower(), f"Expected CLI fallback text, got {repr(fb_txt)}"

        cli_res = transcribe_wav_chunks(
            wav_p,
            plan=plan,
            server_manager=dead_manager,
            allow_cli_fallback=True,
            show_progress=False,
        )
        assert cli_res.completed_chunks == 2
        assert "whisper-cli (subprocess fallback)" in cli_res.engines_used
        assert "welcome" in cli_res.plain_text.lower()
        print("  [Pass 4/7] Unreachable HTTP port -> whisper-cli fallback verified.")

        # Test 5: Ctrl+C (KeyboardInterrupt) partial chunk preservation
        def _interrupt_after_first(tc: TranscribedChunk, _total_s: float) -> None:
            if tc.chunk_index == 1:
                raise KeyboardInterrupt

        partial_res = transcribe_wav_chunks(
            wav_p,
            plan=plan,
            show_progress=False,
            progress_callback=_interrupt_after_first,
        )
        assert partial_res.interrupted is True, "Expected interrupted=True on KeyboardInterrupt"
        assert partial_res.completed_chunks == 1, f"Expected 1 preserved chunk, got {partial_res.completed_chunks}"
        assert "welcome" in partial_res.plain_text.lower(), (
            f"Partial text lost: {repr(partial_res.plain_text)}"
        )
        print(
            f"  [Pass 5/7] Ctrl+C partial preservation verified "
            f"({partial_res.completed_chunks}/{partial_res.total_chunks} chunks saved cleanly)."
        )

    # Test 6: Stage 23.4 Paragraph assembler (> 2.5s pause breaks, filtered gap preservation, spacing)
    synthetic_chunks = [
        TranscribedChunk(
            chunk_index=1,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            preceding_silence_sec=0.0,
            text="First   sentence ,  with   odd spacing . ",
            no_speech_prob=0.10,
            latency_ms=100.0,
            engine_used="test",
        ),
        TranscribedChunk(
            chunk_index=2,
            start_sec=5.2,
            end_sec=8.5,
            duration_sec=3.3,
            preceding_silence_sec=1.2,
            text="Continues same paragraph cleanly.",
            no_speech_prob=0.12,
            latency_ms=90.0,
            engine_used="test",
        ),
        # Filtered noise chunk in between; true speech gap from chunk 2 (8.5s) to chunk 4 (12.0s) is 3.5s (>2.5s)
        TranscribedChunk(
            chunk_index=3,
            start_sec=9.2,
            end_sec=10.5,
            duration_sec=1.3,
            preceding_silence_sec=0.7,
            text="",
            no_speech_prob=0.88,
            latency_ms=50.0,
            engine_used="test",
            was_filtered=True,
        ),
        TranscribedChunk(
            chunk_index=4,
            start_sec=12.0,
            end_sec=16.5,
            duration_sec=4.5,
            preceding_silence_sec=1.5,
            text="second paragraph starts after filtered noise gap.",
            no_speech_prob=0.14,
            latency_ms=110.0,
            engine_used="test",
        ),
    ]
    assembled = assemble_plain_text(synthetic_chunks)
    expected_assembled = (
        "First sentence, with odd spacing. Continues same paragraph cleanly.\n\n"
        "Second paragraph starts after filtered noise gap."
    )
    assert assembled == expected_assembled, f"Paragraph assembly mismatch:\nGOT:\n{assembled!r}\nEXP:\n{expected_assembled!r}"
    # Verify real Piper 2-chunk result from Test 3 also has 2 paragraphs across 3.5s silence
    assert "\n\n" in res.plain_text, f"Expected paragraph break across 3.5s Piper pause, got {res.plain_text!r}"
    assert res.word_count >= 12
    assert res.realtime_multiplier > 1.0
    captured_lines: list[str] = []
    present_transcription_result(res, output_fn=captured_lines.append)
    report_blob = "\n".join(captured_lines)
    for required_label in ("Audio len:", "Speech/Skip:", "Elapsed:", "Speed:", "Word count:"):
        assert required_label in report_blob, f"Missing telemetry field {required_label!r} in report"
    print(f"  [Pass 6/7] Paragraph break (>2.5s), spacing & telemetry verified ({res.word_count} words, {res.realtime_multiplier:.1f}x RT).")

    # Test 7: Opt-in .txt save policy (never auto-save; n/Enter/Ctrl+C write nothing; y writes under transcripts dir)
    with tempfile.TemporaryDirectory(prefix="stage23_4_save_") as save_td:
        tx_dir = Path(save_td) / "transcripts"
        expected_out = build_default_transcript_path(res.source_path, transcripts_dir=tx_dir)

        # Ensure present_transcription_result alone never writes anything
        assert not tx_dir.exists(), "Transcripts dir must NOT be created automatically before opt-in save!"

        for no_reply in ("", "n", "NO"):
            ans_out = prompt_and_save_transcript(
                res,
                transcripts_dir=tx_dir,
                input_fn=lambda _p, r=no_reply: r,
                output_fn=lambda _s: None,
            )
            assert ans_out is None, f"Expected None on reply {no_reply!r}"
            assert not expected_out.exists(), f"File must NOT be written for {no_reply!r}"

        def _raise_eof(_p: str) -> str:
            raise EOFError

        eof_out = prompt_and_save_transcript(
            res,
            transcripts_dir=tx_dir,
            input_fn=_raise_eof,
            output_fn=lambda _s: None,
        )
        assert eof_out is None and not expected_out.exists()

        saved_path = prompt_and_save_transcript(
            res,
            transcripts_dir=tx_dir,
            input_fn=lambda _p: "y",
            output_fn=lambda _s: None,
        )
        assert saved_path == expected_out and saved_path.is_file()
        disk_text = saved_path.read_text(encoding="utf-8")
        assert disk_text.strip() == res.plain_text.strip()
        assert saved_path.name == f"{res.source_path.stem}_transcript.txt"
        print(f"  [Pass 7/7] Opt-in [y/N] save verified (0 files on n/Enter/EOF; saved {saved_path.name} on 'y').")

    print("=" * 72)
    print("  >>> ALL 7 STAGE 23.3 + 23.4 TRANSCRIPTION & SAVE TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-audio chunked Whisper transcription runner.")
    parser.add_argument("file", nargs="?", type=Path, default=None, help="path to audio file")
    parser.add_argument("--timeout", type=float, default=DEFAULT_CHUNK_TIMEOUT_SEC, help="per-chunk HTTP timeout (sec)")
    parser.add_argument("--no-speech-threshold", type=float, default=DEFAULT_LONG_NO_SPEECH_THRESHOLD, help="calibrated no_speech_prob cutoff")
    parser.add_argument("--no-save-prompt", action="store_true", help="skip interactive [y/N] file save prompt after printing")
    parser.add_argument("--test", action="store_true", help="run Stage 23.3 + 23.4 self-tests")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)
    if args.file is None:
        parser.error("file is required unless running --test")

    result = transcribe_audio_file(
        args.file,
        chunk_timeout_sec=args.timeout,
        no_speech_threshold=args.no_speech_threshold,
    )
    present_transcription_result(result)
    if not args.no_save_prompt:
        prompt_and_save_transcript(result)


if __name__ == "__main__":
    main()
