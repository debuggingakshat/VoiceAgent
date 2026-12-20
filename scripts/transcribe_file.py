# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Long-Audio Chunked Whisper Runner & Streaming Progress (Stage 23.3).

Coordinates Stage 23.1 (`audio_ingest`) and Stage 23.2 (`audio_chunker`) with a single
resident `WhisperServerManager` instance (`30.0s` per-chunk HTTP timeout and clean
`whisper-cli` fallback), room/lecture-calibrated hallucination + loop guards,
progressive `[MM:SS / MM:SS]` terminal output, and clean `Ctrl+C` partial capture.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re
import shlex
import subprocess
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
from audio_ingest import AudioIngestionError, FFMPEG_EXTENSIONS, TARGET_SAMPLE_RATE, open_normalized_audio
from chat_with_ollama import (
    DEFAULT_ENDPOINT as DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL,
    ensure_ollama_running,
    stream_chat,
)
from detect_speech import DEFAULT_VAD_MODEL, SileroVAD
from disfluency_repair import DisfluencyParser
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
SUPPORTED_EXPORT_FORMATS = ("txt", "srt", "vtt")
DEFAULT_SUMMARY_SYSTEM_PROMPT = (
    "You summarize local audio transcripts accurately. Output a concise overview sentence "
    "followed by 3 to 5 factual bullet points using plain UTF-8 text based strictly on the transcript."
)

_CANCEL_COMMANDS = frozenset({"back", "cancel", "quit", "exit", "q"})
_SHELL_ESCAPE_RE = re.compile(r"\\([ \t'\"()\[\]{}&;<>|*?$`!#~])")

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


def format_subtitle_timestamp(seconds: float, *, use_comma: bool) -> str:
    """Format non-negative seconds as `HH:MM:SS,mmm` (SRT) or `HH:MM:SS.mmm` (VTT)."""
    total_ms = max(0, round(seconds * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    sep = "," if use_comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds cleanly as SubRip timestamp `HH:MM:SS,mmm`."""
    return format_subtitle_timestamp(seconds, use_comma=True)


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds cleanly as WebVTT timestamp `HH:MM:SS.mmm`."""
    return format_subtitle_timestamp(seconds, use_comma=False)


def _build_subtitle_cues(chunks: Sequence[TranscribedChunk], *, use_comma: bool) -> list[tuple[str, str, str]]:
    """Build non-overlapping monotonic `(start_ts, end_ts, clean_text)` subtitle cues."""
    cues: list[tuple[str, str, str]] = []
    prev_end_ms = 0
    for chunk in chunks:
        cleaned = _clean_chunk_spacing(chunk.text)
        if not cleaned:
            continue
        raw_start_ms = max(0, round(chunk.start_sec * 1000.0))
        raw_end_ms = max(raw_start_ms + 200, round(chunk.end_sec * 1000.0))
        start_ms = max(raw_start_ms, prev_end_ms)
        end_ms = max(start_ms + 200, raw_end_ms)
        prev_end_ms = end_ms
        cues.append(
            (
                format_subtitle_timestamp(start_ms / 1000.0, use_comma=use_comma),
                format_subtitle_timestamp(end_ms / 1000.0, use_comma=use_comma),
                cleaned,
            )
        )
    return cues


def assemble_srt(chunks: Sequence[TranscribedChunk]) -> str:
    """Format timestamped chunks into standard UTF-8 SubRip (`.srt`) subtitle blocks."""
    blocks = [
        f"{idx}\n{start_ts} --> {end_ts}\n{text}"
        for idx, (start_ts, end_ts, text) in enumerate(
            _build_subtitle_cues(chunks, use_comma=True), start=1
        )
    ]
    return "\n\n".join(blocks)


def assemble_vtt(chunks: Sequence[TranscribedChunk]) -> str:
    """Format timestamped chunks into standard UTF-8 WebVTT (`.vtt`) subtitle text."""
    cues = _build_subtitle_cues(chunks, use_comma=False)
    if not cues:
        return "WEBVTT"
    blocks = [f"{start_ts} --> {end_ts}\n{text}" for start_ts, end_ts, text in cues]
    return "WEBVTT\n\n" + "\n\n".join(blocks)


def clean_chunk_disfluencies(
    chunks: Sequence[TranscribedChunk],
    *,
    parser: DisfluencyParser | None = None,
) -> tuple[list[TranscribedChunk], int]:
    """Repair conversational self-corrections per chunk while preserving chunk timestamps."""
    dp = parser if parser is not None else DisfluencyParser()
    cleaned: list[TranscribedChunk] = []
    repaired_count = 0
    for ch in chunks:
        raw_text = _clean_chunk_spacing(ch.text)
        if not raw_text:
            cleaned.append(ch)
            continue
        parsed = dp.parse(raw_text)
        if parsed.is_disfluent:
            repaired_count += 1
            norm = _clean_chunk_spacing(parsed.normalized_text)
            cleaned.append(replace(ch, text=norm, was_filtered=(not norm)))
        else:
            cleaned.append(ch)
    return cleaned, repaired_count


def summarize_transcript_ollama(
    text: str,
    *,
    model: str = DEFAULT_OLLAMA_MODEL,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    timeout_sec: float = 45.0,
    autostart: bool = True,
    summarize_fn: Callable[[argparse.Namespace, list[dict[str, Any]]], str] | None = None,
) -> str:
    """Summarize assembled transcript text via local Ollama Qwen, failing soft when unreachable."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    if len(cleaned) > 12000:
        clipped = cleaned[:8000].rstrip() + "\n...\n" + cleaned[-3500:].lstrip()
    else:
        clipped = cleaned

    llm_args = argparse.Namespace(
        model=model,
        system=DEFAULT_SUMMARY_SYSTEM_PROMPT,
        keep_alive="10m",
        endpoint=endpoint,
        timeout=timeout_sec,
        verbose=False,
    )
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"Summarize this transcript:\n\n{clipped}"}
    ]

    if summarize_fn is not None:
        return summarize_fn(llm_args, messages).strip()

    reachable, _ = ensure_ollama_running(endpoint=endpoint, timeout_sec=5.0, autostart=autostart)
    if not reachable:
        return "[Summary unavailable: local Ollama server is unreachable.]"
    try:
        reply = stream_chat(
            llm_args,
            messages,
            return_metadata=False,
            verbose=False,
            print_prefix=False,
        )
        return reply.strip()
    except Exception as err:
        return f"[Summary failed: {err}]"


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

            # Separate passages may intentionally repeat the same words.
            if chunk.preceding_silence_sec > DEFAULT_PARAGRAPH_PAUSE_SEC:
                guard.reset()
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
        f"Filtered:    {sum(c.was_filtered for c in result.chunks)} chunks",
        f"Word count:  {result.word_count:,} words",
        f"Engine(s):   {engines}",
    ]
    return "\n".join(lines)


def format_transcription_output(
    result: FileTranscriptionResult,
    *,
    output_format: str = "txt",
) -> str:
    """Render transcription chunks into `.txt`, `.srt`, or `.vtt` payload string."""
    fmt = output_format.strip().lower()
    if fmt == "txt":
        return result.plain_text
    if fmt == "srt":
        return assemble_srt(result.chunks)
    if fmt == "vtt":
        return assemble_vtt(result.chunks)
    raise ValueError(f"Unsupported transcript format {output_format!r}; expected txt, srt, or vtt.")


def present_transcription_result(
    result: FileTranscriptionResult,
    output_fn: Callable[[str], None] = print,
    *,
    output_format: str = "txt",
    summary_text: str | None = None,
    disfluencies_repaired: int = 0,
    compact: bool = False,
) -> str:
    """Print assembled text or `.srt`/`.vtt` subtitles and telemetry without writing to disk."""
    fmt = output_format.strip().lower()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported transcript format {output_format!r}; expected txt, srt, or vtt.")
    assembled = format_transcription_output(result, output_format=fmt)
    title_suffix = f" [{fmt.upper()}]" if fmt != "txt" else ""
    if compact:
        output_fn(f"\nTranscript{title_suffix} · {result.source_path.name}")
    else:
        output_fn("\n" + "=" * 72)
        output_fn(f" Transcript{title_suffix}: {result.source_path.name}")
        output_fn("=" * 72)
    output_fn(assembled if assembled else "(no spoken speech detected)")
    if disfluencies_repaired > 0:
        output_fn("-" * 72)
        output_fn(f"Disfluency cleaning: repaired {disfluencies_repaired} self-correction(s)")
    if summary_text:
        output_fn("-" * 72)
        output_fn("Summary (local Qwen):")
        output_fn(summary_text)
    if compact:
        status = "Partial" if result.interrupted else "Complete"
        filtered = sum(c.was_filtered for c in result.chunks)
        output_fn(f"{status} · {result.completed_chunks}/{result.total_chunks} chunks · "
                  f"{filtered} filtered · {result.word_count} words")
    else:
        output_fn("-" * 72)
        output_fn(format_telemetry_summary(result))
        output_fn("=" * 72)
    return assembled


def build_default_transcript_path(
    source_path: Path,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    output_format: str = "txt",
) -> Path:
    """Build default Git-ignored output path `transcripts/<name>_transcript.<ext>`."""
    fmt = output_format.strip().lower()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported transcript format {output_format!r}; expected txt, srt, or vtt.")
    raw_stem = source_path.stem or "audio"
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("_") or "audio"
    return transcripts_dir / f"{safe_stem}_transcript.{fmt}"


def save_transcript_txt(text: str, destination: Path) -> Path:
    """Write assembled plain-text or subtitle transcript as UTF-8 to `destination`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = text.rstrip() + "\n" if text.strip() else ""
    for number in range(1, 10001):
        path = destination if number == 1 else destination.with_name(
            f"{destination.stem}_{number}{destination.suffix}"
        )
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"No available export name for {destination}")


def prompt_and_save_transcript(
    result: FileTranscriptionResult,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    *,
    output_format: str = "txt",
    summary_text: str | None = None,
) -> Path | None:
    """Never auto-save; prompt explicitly `[y/N]` and save only when user opts in."""
    fmt = output_format.strip().lower()
    assembled = format_transcription_output(result, output_format=fmt)
    if not assembled:
        output_fn("No spoken text to save.")
        return None

    default_path = build_default_transcript_path(
        result.source_path,
        transcripts_dir=transcripts_dir,
        output_format=fmt,
    )
    output_fn(f"Suggested filename (numbered if taken): {default_path}")
    try:
        raw_reply = input_fn(f"Save transcript to .{fmt} file? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        output_fn("")
        output_fn("Save cancelled; transcript kept in terminal only.")
        return None

    reply = raw_reply.strip().lower()
    if reply in {"y", "yes"}:
        if fmt == "txt" and summary_text:
            body = f"{assembled}\n\n--- Summary ---\n{summary_text}"
            saved = save_transcript_txt(body, default_path)
        else:
            saved = save_transcript_txt(assembled, default_path)
            if summary_text:
                sum_path = saved.with_name(f"{saved.stem}_summary.txt")
                sum_path = save_transcript_txt(summary_text, sum_path)
                output_fn(f"Saved summary to: {sum_path}")
        output_fn(f"Saved transcript to: {saved}")
        return saved

    output_fn("Not saved to disk (terminal view only).")
    return None


def is_cancel_command(raw_input: str) -> bool:
    """Return True when the user enters a navigation/abort escape word."""
    return raw_input.strip().lower() in _CANCEL_COMMANDS


def parse_audio_path_input(raw_input: str) -> Path:
    """Normalize pasted, quoted, shell-escaped, or drag-and-dropped file paths into a Path.

    Handles:
    - macOS Terminal / Zsh unquoted drag-and-drop paths with ``\\ `` spaces and trailing whitespace
    - Single-quoted (``'/path/my audio.wav'``) or double-quoted paths
    - Finder "Copy as Pathname" unescaped literal paths containing spaces or apostrophes
    - Tilde home directory expansion (``~/...``), including inside quotes
    """
    raw_trimmed = re.sub(r"(?<!\\)[ \t\r\n]+$", "", raw_input.lstrip())
    if not raw_trimmed:
        return Path("")

    # Windows backslashes are path separators, including the leading UNC pair.
    if sys.platform == "win32":
        if len(raw_trimmed) >= 2 and raw_trimmed[0] == raw_trimmed[-1] and raw_trimmed[0] in {"'", '"'}:
            raw_trimmed = raw_trimmed[1:-1]
        return Path(raw_trimmed).expanduser()

    # 1. Literal Finder Copy-as-Pathname check (e.g. unescaped "/Users/x/John's Audio.m4a")
    literal_candidate = Path(raw_trimmed).expanduser()
    if literal_candidate.is_file():
        return literal_candidate

    # 2. POSIX shell-style unquoting and backslash-unescaping (Terminal / iTerm2 drag-and-drop)
    try:
        tokens = shlex.split(raw_trimmed, posix=True)
        if len(tokens) == 1 and tokens[0].strip():
            return Path(tokens[0]).expanduser()
        if len(tokens) > 1:
            unescaped = _SHELL_ESCAPE_RE.sub(r"\1", raw_trimmed)
            if (unescaped.startswith("'") and unescaped.endswith("'")) or (
                unescaped.startswith('"') and unescaped.endswith('"')
            ):
                unescaped = unescaped[1:-1]
            return Path(unescaped).expanduser()
    except ValueError:
        pass

    # 3. Fallback cleanup for unbalanced quotes with backslash escapes
    fallback = raw_trimmed
    if len(fallback) >= 2 and fallback[0] == fallback[-1] and fallback[0] in {"'", '"'}:
        fallback = fallback[1:-1]
    fallback = _SHELL_ESCAPE_RE.sub(r"\1", fallback)
    return Path(fallback).expanduser()


def _pick_via_osascript() -> tuple[Path | None, bool]:
    """Invoke macOS Finder audio file dialog via osascript.

    Returns:
        (selected_path_or_none, user_cancelled_or_handled)
        If the user explicitly clicked Cancel (-128), returns (None, True) so no fallback popup opens.
    """
    apple_script = (
        'POSIX path of (choose file of type {"public.audio"} '
        'with prompt "Select an audio file to transcribe:")'
    )
    try:
        proc = subprocess.run(
            ["osascript", "-e", apple_script],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None, False

    if proc.returncode == 0:
        selected = proc.stdout.strip()
        return (Path(selected) if selected else None), True

    stderr_low = proc.stderr.lower()
    if "-128" in proc.stderr or "user canceled" in stderr_low or "user cancelled" in stderr_low:
        return None, True

    return None, False


def _pick_via_tkinter() -> Path | None:
    """Open cross-platform tkinter file dialog as fallback picker."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root: tk.Tk | None = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askopenfilename(
            title="Select an audio file to transcribe",
            filetypes=[
                ("Audio Files", " ".join("*" + ext for ext in sorted(FFMPEG_EXTENSIONS))),
                ("All Files", "*.*"),
            ],
        )
        return Path(selected) if selected else None
    except Exception:
        return None
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def open_native_audio_picker(
    *,
    platform_name: str | None = None,
    osascript_fn: Callable[[], tuple[Path | None, bool]] | None = None,
    tkinter_fn: Callable[[], Path | None] | None = None,
) -> Path | None:
    """Open native macOS Finder file dialog (osascript) with tkinter.filedialog fallback."""
    plat = platform_name if platform_name is not None else sys.platform
    if plat == "darwin":
        picked, handled = (osascript_fn or _pick_via_osascript)()
        if handled:
            return picked

    return (tkinter_fn or _pick_via_tkinter)()


def prompt_for_audio_file(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    picker_fn: Callable[[], Path | None] | None = None,
) -> Path | None:
    """Prompt user to paste/drag-and-drop an audio file path or press Enter for native file picker.

    Supports `'back'` / `'cancel'` (or Ctrl+C / EOF) to abort selection cleanly.
    """
    picker = picker_fn if picker_fn is not None else open_native_audio_picker
    output_fn("Drag & drop or paste an audio file path, or press [Enter] for a file picker.")
    output_fn("Type 'back' or 'cancel' to return.")

    while True:
        try:
            raw = input_fn("Audio file [Enter=picker / 'back']: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return None

        if is_cancel_command(raw):
            return None

        if raw.strip() == "":
            picked = picker()
            if picked is None:
                output_fn("Picker cancelled or unavailable. Enter a path, press [Enter] to retry, or type 'back'.")
                continue
            resolved = picked.expanduser()
            if resolved.is_file():
                return resolved
            output_fn(f"Selected path is not a readable file: {resolved}")
            continue

        candidate = parse_audio_path_input(raw)
        if candidate.is_file():
            return candidate
        if candidate.exists():
            output_fn(f"Path is not a regular file: {candidate}")
        else:
            output_fn(f"Audio file not found: {candidate}")


def run_file_transcription_session(
    audio_path: Path | str | None = None,
    *,
    chunk_timeout_sec: float = DEFAULT_CHUNK_TIMEOUT_SEC,
    no_speech_threshold: float = DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    no_save_prompt: bool = False,
    compact: bool = False,
    allow_cli_fallback: bool = True,
    output_format: str = "txt",
    clean_disfluencies: bool = False,
    summarize: bool = False,
    summarize_fn: Callable[[argparse.Namespace, list[dict[str, Any]]], str] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    picker_fn: Callable[[], Path | None] | None = None,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
) -> tuple[FileTranscriptionResult | None, Path | None]:
    """Run one interactive or non-interactive file transcription session end-to-end."""
    fmt = output_format.strip().lower()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported transcript format {output_format!r}; expected txt, srt, or vtt.")

    if audio_path is not None and str(audio_path).strip():
        target_path = parse_audio_path_input(str(audio_path))
        if not target_path.is_file():
            raise AudioIngestionError(f"Audio file not found: {target_path}")
    else:
        selected = prompt_for_audio_file(
            input_fn=input_fn,
            output_fn=output_fn,
            picker_fn=picker_fn,
        )
        if selected is None:
            return None, None
        target_path = selected

    def progress(chunk: TranscribedChunk, duration: float) -> None:
        if sys.stdout.isatty() and output_fn is print:
            print(f"\rProcessed to {format_timestamp_mm_ss(chunk.end_sec)} / "
                  f"{format_timestamp_mm_ss(duration)}", end="", flush=True)

    output_fn(f"\nPreparing audio: {target_path.name if compact else target_path}")
    result = transcribe_audio_file(
        target_path,
        progress_callback=progress if compact else None,
        chunk_timeout_sec=chunk_timeout_sec,
        no_speech_threshold=no_speech_threshold,
        allow_cli_fallback=allow_cli_fallback,
    )

    repaired_count = 0
    if clean_disfluencies and result.chunks:
        cleaned_chunks, repaired_count = clean_chunk_disfluencies(result.chunks)
        result = replace(result, chunks=cleaned_chunks)

    summary_text: str | None = None
    if summarize and result.plain_text.strip():
        output_fn("Generating transcript summary with local Qwen...")
        summary_text = summarize_transcript_ollama(
            result.plain_text,
            summarize_fn=summarize_fn,
        )

    present_transcription_result(
        result,
        output_fn=output_fn,
        output_format=fmt,
        summary_text=summary_text,
        disfluencies_repaired=repaired_count,
        compact=compact,
    )
    saved_path: Path | None = None
    if not no_save_prompt:
        saved_path = prompt_and_save_transcript(
            result,
            transcripts_dir=transcripts_dir,
            input_fn=input_fn,
            output_fn=output_fn,
            output_format=fmt,
            summary_text=summary_text,
        )
    return result, saved_path


def _synth_piper_wav(wav_path: Path, sentences_with_gaps: list[tuple[str, float]]) -> None:
    """Create a 16 kHz mono PCM16 WAV from Piper sentences separated by silence gaps."""
    from piper_loader import load_piper_voice
    from prepare_benchmark_audio import DEFAULT_PIPER_MODEL, save_pcm16_wav, synthesize_text_segment

    voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    pieces: list[np.ndarray] = []
    for text, gap_sec in sentences_with_gaps:
        audio_16k = synthesize_text_segment(voice, text)
        pieces.append(audio_16k)
        if gap_sec > 0.0:
            pieces.append(np.zeros(int(gap_sec * TARGET_SAMPLE_RATE), dtype=np.float32))

    combined = np.concatenate(pieces)
    save_pcm16_wav(wav_path, combined, sample_rate=TARGET_SAMPLE_RATE)


def run_self_tests() -> bool:
    """Verify Stage 23.3 - 23.5 runner, assembler, save UX, Finder picker, and CLI flag."""
    print("=" * 72)
    print(" Stage 23.3 - 23.5: Runner, Paragraph Assembler, Save & File UX")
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
    print("  [Pass 1/10] Calibrated no_speech >= 0.70 & cross/intra-chunk loop guards verified.")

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
    print("  [Pass 2/10] verbose_json segment-level no_speech filtering verified.")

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
        print(f"  [Pass 3/10] Multi-chunk resident whisper-server run verified ({res.completed_chunks}/2 chunks):")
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
        print("  [Pass 4/10] Unreachable HTTP port -> whisper-cli fallback verified.")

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
            f"  [Pass 5/10] Ctrl+C partial preservation verified "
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
    print(f"  [Pass 6/10] Paragraph break (>2.5s), spacing & telemetry verified ({res.word_count} words, {res.realtime_multiplier:.1f}x RT).")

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
        assert saved_path is not None and saved_path == expected_out and saved_path.is_file()
        disk_text = saved_path.read_text(encoding="utf-8")
        assert disk_text.strip() == res.plain_text.strip()
        assert saved_path.name == f"{res.source_path.stem}_transcript.txt"
        print(f"  [Pass 7/10] Opt-in [y/N] save verified (0 files on n/Enter/EOF; saved {saved_path.name} on 'y').")

    # Test 8: Stage 23.5 Drag-and-drop / shell-escaped / Finder path parser
    with tempfile.TemporaryDirectory(prefix="stage23_5_paths_") as path_td:
        spaced_dir = Path(path_td) / "My Audio (Drop)"
        spaced_dir.mkdir(parents=True, exist_ok=True)
        real_spaced = spaced_dir / "John's lecture #1.wav"
        real_spaced.write_bytes(b"RIFF0000WAVE")

        # 8a. macOS Terminal unquoted drag-and-drop with backslash spaces/parens + trailing space
        escaped_drag = str(real_spaced).replace(" ", r"\ ").replace("(", r"\(").replace(")", r"\)").replace("'", r"\'").replace("#", r"\#") + "  "
        if sys.platform == "win32":
            escaped_drag = f'"{real_spaced}" '
        parsed_a = parse_audio_path_input(escaped_drag)
        assert parsed_a == real_spaced, f"Failed Terminal drag-drop unescaping: {parsed_a!r} != {real_spaced!r}"

        # 8b. Double-quoted drag-and-drop + trailing whitespace
        double_quoted = f'"{real_spaced}"   '
        assert parse_audio_path_input(double_quoted) == real_spaced

        # 8c. Finder Option+Cmd+C raw unescaped path with spaces + apostrophe
        assert parse_audio_path_input(str(real_spaced)) == real_spaced

        # 8d. Single-quoted path (for filename without single quote)
        plain_spaced = spaced_dir / "lecture final 2026.m4a"
        plain_spaced.write_bytes(b"ftypM4A ")
        single_quoted = f"  '{plain_spaced}'  "
        assert parse_audio_path_input(single_quoted) == plain_spaced

        # 8e. Home tilde expansion (including inside quotes)
        tilde_path = parse_audio_path_input('"~/Music/Voice Memos/demo 1.m4a"')
        assert tilde_path == Path.home() / "Music/Voice Memos/demo 1.m4a", f"Tilde failed: {tilde_path}"
        assert parse_audio_path_input("~/sample.wav") == Path.home() / "sample.wav"

        # 8f. Escape words check
        for esc in ("back", " CANCEL ", "quit", "exit"):
            assert is_cancel_command(esc), f"Expected {esc!r} to trigger cancel/back"
        assert not is_cancel_command("/tmp/backup.wav")
        print("  [Pass 8/10] Drag-and-drop unquoting, backslash/tilde parsing & 'back'/'cancel' verified.")

        # Test 9: Stage 23.5 Native Finder picker + tkinter fallback + retry/escape prompt
        tk_called = {"count": 0}

        def _fake_tk() -> Path | None:
            tk_called["count"] += 1
            return plain_spaced

        # 9a. macOS osascript returns file cleanly without hitting tk fallback
        picked_mac = open_native_audio_picker(
            platform_name="darwin",
            osascript_fn=lambda: (real_spaced, True),
            tkinter_fn=_fake_tk,
        )
        assert picked_mac == real_spaced and tk_called["count"] == 0

        # 9b. macOS osascript Cancel (-128) returns None and MUST NOT trigger tk fallback popup
        cancelled_mac = open_native_audio_picker(
            platform_name="darwin",
            osascript_fn=lambda: (None, True),
            tkinter_fn=_fake_tk,
        )
        assert cancelled_mac is None and tk_called["count"] == 0

        # 9c. Non-macOS / unhandled osascript falls back cleanly to tkinter
        picked_fb = open_native_audio_picker(
            platform_name="linux",
            osascript_fn=lambda: (None, False),
            tkinter_fn=_fake_tk,
        )
        assert picked_fb == plain_spaced and tk_called["count"] == 1

        # 9d. Interactive prompt: empty Enter -> Finder cancel -> invalid path -> drag-drop valid path
        prompt_inputs = iter(["", "/no/such/missing_file.wav", escaped_drag])
        picker_calls = {"n": 0}

        def _finder_first_cancel() -> Path | None:
            picker_calls["n"] += 1
            return None

        chosen = prompt_for_audio_file(
            input_fn=lambda _p: next(prompt_inputs),
            output_fn=lambda _s: None,
            picker_fn=_finder_first_cancel,
        )
        assert chosen == real_spaced and picker_calls["n"] == 1

        # 9e. Interactive prompt: empty Enter -> Finder returns file cleanly
        one_enter = iter([""])
        chosen_finder = prompt_for_audio_file(
            input_fn=lambda _p: next(one_enter),
            output_fn=lambda _s: None,
            picker_fn=lambda: plain_spaced,
        )
        assert chosen_finder == plain_spaced

        # 9f. Interactive prompt: 'cancel' returns None cleanly
        assert prompt_for_audio_file(
            input_fn=lambda _p: "cancel",
            output_fn=lambda _s: None,
            picker_fn=lambda: plain_spaced,
        ) is None
        print("  [Pass 9/10] Finder picker (osascript + cancel + tk fallback) & prompt loop verified.")

        # Test 10: Stage 23.5 Non-interactive `--transcribe PATH` CLI execution with spaced filename
        cli_wav = spaced_dir / "CLI Test Clip (Spaced).wav"
        _synth_piper_wav(
            cli_wav,
            [("Non interactive command line transcription works reliably.", 0.3)],
        )
        cli_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--transcribe",
                f'"{cli_wav}"',
                "--no-save-prompt",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert cli_proc.returncode == 0, f"CLI --transcribe failed:\n{cli_proc.stderr}\n{cli_proc.stdout}"
        assert "transcription works reliably" in cli_proc.stdout.lower(), f"Missing text:\n{cli_proc.stdout}"
        assert "Word count:" in cli_proc.stdout
        print("  [Pass 10/12] Non-interactive `--transcribe PATH` CLI execution verified.")

        # Test 11: Stage 26.4 SRT / VTT subtitle cue formatting + overlap/overflow guards + opt-in save
        assert format_srt_timestamp(5.9999) == "00:00:06,000"
        assert format_vtt_timestamp(3661.25) == "01:01:01.250"
        sub_chunks = [
            TranscribedChunk(0, 0.5, 4.2, 3.7, 0.0, "  First cue with spaces. ", 0.05, 40.0, "whisper-server"),
            TranscribedChunk(1, 4.0, 8.75, 4.75, 0.0, "Overlapping onset cue clamped cleanly.", 0.05, 40.0, "whisper-server"),
        ]
        sub_res = replace(res, chunks=sub_chunks)
        srt_text = assemble_srt(sub_chunks)
        vtt_text = assemble_vtt(sub_chunks)
        assert "1\n00:00:00,500 --> 00:00:04,200\nFirst cue with spaces." in srt_text
        assert "2\n00:00:04,200 --> 00:00:08,750\nOverlapping onset cue clamped cleanly." in srt_text
        assert vtt_text.startswith("WEBVTT\n\n00:00:00.500 --> 00:00:04.200")
        assert "00:00:04.200 --> 00:00:08.750" in vtt_text
        with tempfile.TemporaryDirectory(prefix="stage26_4_sub_") as sub_td:
            sub_dir = Path(sub_td) / "transcripts"
            assert prompt_and_save_transcript(sub_res, transcripts_dir=sub_dir, input_fn=lambda _p: "n", output_fn=lambda _s: None, output_format="srt") is None
            assert not sub_dir.exists()
            srt_saved = prompt_and_save_transcript(sub_res, transcripts_dir=sub_dir, input_fn=lambda _p: "y", output_fn=lambda _s: None, output_format="srt")
            vtt_saved = prompt_and_save_transcript(sub_res, transcripts_dir=sub_dir, input_fn=lambda _p: "y", output_fn=lambda _s: None, output_format="vtt")
            assert srt_saved is not None and srt_saved.suffix == ".srt" and srt_saved.read_text(encoding="utf-8").strip() == srt_text
            assert vtt_saved is not None and vtt_saved.suffix == ".vtt" and vtt_saved.read_text(encoding="utf-8").strip() == vtt_text
        print("  [Pass 11/12] Valid .srt / .vtt subtitle formatting, overlap clamp & opt-in export verified.")

        # Test 12: Stage 26.4 DisfluencyParser chunk cleaning & opt-in summarization
        dirty_chunks = [
            TranscribedChunk(0, 1.0, 5.0, 4.0, 0.0, "Set meeting in Paris, wait no, Tokyo.", 0.04, 50.0, "whisper-server"),
            TranscribedChunk(1, 6.0, 10.0, 4.0, 1.0, "Budget is finalized.", 0.03, 50.0, "whisper-server"),
        ]
        cleaned_list, repaired_n = clean_chunk_disfluencies(dirty_chunks)
        assert repaired_n == 1
        assert cleaned_list[0].text == "Set meeting in Tokyo."
        assert cleaned_list[0].start_sec == 1.0 and cleaned_list[0].end_sec == 5.0
        sum_out = summarize_transcript_ollama(
            "Set meeting in Tokyo. Budget is finalized.",
            summarize_fn=lambda _args, _msgs: "Overview: Tokyo meeting confirmed and budget finalized.",
        )
        assert "Tokyo meeting confirmed" in sum_out
        print("  [Pass 12/12] Chunk DisfluencyParser cleanup & opt-in summarization verified.")

    print("=" * 72)
    print("  >>> ALL 12 STAGE 23.3 - 26.4 FILE TRANSCRIPTION & SUBTITLE TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-audio chunked Whisper transcription runner.")
    parser.add_argument("file", nargs="?", type=str, default=None, help="path to audio file")
    parser.add_argument(
        "--transcribe",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="transcribe PATH directly (or launch file picker/prompt when omitted)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=list(SUPPORTED_EXPORT_FORMATS),
        default="txt",
        help="output formatting for terminal display and opt-in export (default: txt)",
    )
    parser.add_argument(
        "--clean-disfluencies",
        action="store_true",
        default=False,
        help="apply deterministic DisfluencyParser self-correction cleanup across chunks",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        default=False,
        help="generate an opt-in concise summary using local Ollama Qwen",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_CHUNK_TIMEOUT_SEC, help="per-chunk HTTP timeout (sec)")
    parser.add_argument("--no-speech-threshold", type=float, default=DEFAULT_LONG_NO_SPEECH_THRESHOLD, help="calibrated no_speech_prob cutoff")
    parser.add_argument("--no-save-prompt", action="store_true", help="skip interactive [y/N] file save prompt after printing")
    parser.add_argument("--test", action="store_true", help="run Stage 23.3 - 26.4 self-tests")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)

    target_arg = args.transcribe if args.transcribe is not None else args.file
    if target_arg is None:
        parser.error("provide an audio path, --transcribe [PATH], or --test")

    try:
        result, _ = run_file_transcription_session(
            audio_path=target_arg if target_arg.strip() else None,
            chunk_timeout_sec=args.timeout,
            no_speech_threshold=args.no_speech_threshold,
            no_save_prompt=args.no_save_prompt,
            output_format=args.format,
            clean_disfluencies=args.clean_disfluencies,
            summarize=args.summarize,
        )
    except AudioIngestionError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    if result is None:
        print("Transcription cancelled.")


if __name__ == "__main__":
    main()
