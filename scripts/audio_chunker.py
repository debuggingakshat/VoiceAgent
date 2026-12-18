# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Silero VAD Pause-Aware Long-Audio Chunker (Stage 23.2).

Scans 16 kHz mono audio (up to 30+ minutes) through Silero VAD and segments it into
Whisper-optimal chunks (15–25s target, <= 28s hard cap) along natural silence valleys
(>= 300 ms), skipping extended dead silences cleanly and preserving timestamps.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import tempfile
import time
import wave

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

from audio_ingest import TARGET_SAMPLE_RATE, iter_wav_frames
from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SAMPLE_RATE, SileroVAD


DEFAULT_SPEECH_THRESHOLD = 0.45
DEFAULT_RELEASE_THRESHOLD = 0.30
DEFAULT_MIN_SPEECH_MS = 96.0       # Reject brief sub-100ms clicks/pops
DEFAULT_PRE_PAD_MS = 192.0         # ~6 frames before onset so opening plosives are preserved
DEFAULT_POST_PAD_MS = 192.0        # ~6 frames after offset so trailing phonemes are preserved
DEFAULT_MIN_PAUSE_MS = 300.0       # Minimum pause gap separating independent speech islands
DEFAULT_TARGET_CHUNK_SEC = 20.0    # Ideal speech context length for Whisper
DEFAULT_MAX_CHUNK_SEC = 28.0       # Hard ceiling inside Whisper's 30s receptive field
DEFAULT_MAX_GAP_MERGE_SEC = 2.0    # Gaps > 2s stay skipped (never fed as silence to Whisper)
DEFAULT_OFFLINE_VAD_THREADS = 4    # Intra-op threads for high-speed offline file scanning


@dataclass(frozen=True)
class SpeechChunk:
    """Represents one timestamped speech segment ready for Whisper inference."""

    chunk_index: int
    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float
    duration_sec: float
    preceding_silence_sec: float
    had_forced_split: bool = False


@dataclass(frozen=True)
class ChunkPlan:
    """Complete VAD segmentation plan and timing statistics for a recording."""

    sample_rate: int
    total_samples: int
    total_duration_sec: float
    chunks: list[SpeechChunk]
    speech_duration_sec: float
    skipped_silence_sec: float
    scan_latency_ms: float
    vad_frames_scanned: int


def _scan_probs_and_rms_from_array(
    samples: np.ndarray,
    vad: SileroVAD,
) -> tuple[list[float], list[float], int]:
    """Scan an in-memory 16 kHz mono float32 array frame-by-frame with Silero VAD."""
    flat = np.ascontiguousarray(samples.reshape(-1), dtype=np.float32)
    total_samples = len(flat)
    if total_samples == 0:
        return [], [], 0

    vad.reset()
    n_full = total_samples // FRAME_SIZE
    frames_2d = flat[: n_full * FRAME_SIZE].reshape(n_full, FRAME_SIZE)
    vad_step = vad.step
    probs: list[float] = [vad_step(frames_2d[i]) for i in range(n_full)]
    rms_vals: list[float] = (
        np.sqrt(np.mean(np.square(frames_2d), axis=1)).tolist() if n_full > 0 else []
    )

    rem = total_samples % FRAME_SIZE
    if rem > 0:
        tail = np.zeros(FRAME_SIZE, dtype=np.float32)
        tail[:rem] = flat[n_full * FRAME_SIZE :]
        probs.append(vad_step(tail))
        rms_vals.append(math.sqrt(float(np.dot(tail, tail)) / FRAME_SIZE))

    return probs, rms_vals, total_samples


def _scan_probs_and_rms_from_wav(
    wav_path: Path,
    vad: SileroVAD,
) -> tuple[list[float], list[float], int]:
    """Stream 512-sample frames sequentially from disk PCM16 WAV through Silero VAD."""
    vad.reset()
    probs: list[float] = []
    rms_vals: list[float] = []
    total_samples = 0
    vad_step = vad.step

    for frame in iter_wav_frames(wav_path, frame_size=FRAME_SIZE):
        n = len(frame)
        total_samples += n
        if n < FRAME_SIZE:
            padded = np.zeros(FRAME_SIZE, dtype=np.float32)
            padded[:n] = frame
            frame = padded
        probs.append(vad_step(frame))
        rms_vals.append(math.sqrt(float(np.dot(frame, frame)) / FRAME_SIZE))

    return probs, rms_vals, total_samples


def _extract_speech_islands(
    probs: list[float],
    speech_threshold: float,
    release_threshold: float,
    min_speech_frames: int,
    pre_pad_frames: int,
    post_pad_frames: int,
    min_pause_frames: int,
) -> list[tuple[int, int]]:
    """Convert raw per-frame speech probabilities into padded, hysteresis-smoothed frame spans."""
    n_frames = len(probs)
    if n_frames == 0:
        return []

    raw_spans: list[tuple[int, int]] = []
    in_speech = False
    span_start = 0

    for idx, p in enumerate(probs):
        if not in_speech:
            if p >= speech_threshold:
                in_speech = True
                span_start = idx
        else:
            if p < release_threshold:
                if (idx - span_start) >= min_speech_frames:
                    raw_spans.append((span_start, idx))
                in_speech = False

    if in_speech and (n_frames - span_start) >= min_speech_frames:
        raw_spans.append((span_start, n_frames))

    if not raw_spans:
        return []

    # Pad each span and merge nearby islands separated by < min_pause_frames
    merged: list[tuple[int, int]] = []
    cur_s = max(0, raw_spans[0][0] - pre_pad_frames)
    cur_e = min(n_frames, raw_spans[0][1] + post_pad_frames)

    for s, e in raw_spans[1:]:
        pad_s = max(0, s - pre_pad_frames)
        pad_e = min(n_frames, e + post_pad_frames)
        if pad_s - cur_e < min_pause_frames:
            cur_e = max(cur_e, pad_e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = pad_s, pad_e

    merged.append((cur_s, cur_e))
    return merged


def _split_long_island(
    island_start: int,
    island_end: int,
    probs: list[float],
    rms_vals: list[float],
    target_frames: int,
    max_frames: int,
) -> list[tuple[int, int, bool]]:
    """Split any contiguous speech island exceeding max_frames cleanly along lowest VAD/RMS valleys."""
    subchunks: list[tuple[int, int, bool]] = []
    cur = island_start
    min_cut_frames = max(1, int(max_frames * 0.45))

    while (island_end - cur) > max_frames:
        search_lo = min(island_end - 1, cur + min_cut_frames)
        search_hi = min(island_end, cur + max_frames)
        if search_lo >= search_hi:
            split_idx = min(island_end, cur + max_frames)
            subchunks.append((cur, split_idx, True))
            cur = split_idx
            continue

        # Search window prioritizing soft VAD valleys (with tie-breaking via lowest frame RMS),
        # gently preferring cuts closer to target_frames when valleys have equal quietness.
        best_idx = search_lo
        best_score = float("inf")
        prefer_end = cur + target_frames

        for k in range(search_lo, search_hi + 1):
            p_k = probs[k] if k < len(probs) else 0.0
            r_k = rms_vals[k] if k < len(rms_vals) else 0.0
            dist_penalty = abs(k - prefer_end) / float(max(1, max_frames))
            score = p_k * 10.0 + r_k * 5.0 + dist_penalty * 0.15
            if score < best_score:
                best_score = score
                best_idx = k

        best_idx = max(cur + 1, min(best_idx, island_end))
        # Mark forced split when there was no true quiet pause at the chosen valley
        had_forced = (probs[best_idx] if best_idx < len(probs) else 0.0) >= DEFAULT_RELEASE_THRESHOLD
        subchunks.append((cur, best_idx, had_forced))
        cur = best_idx

    if cur < island_end:
        subchunks.append((cur, island_end, False))

    return subchunks


def _build_chunk_plan(
    probs: list[float],
    rms_vals: list[float],
    total_samples: int,
    scan_latency_ms: float,
    sample_rate: int = SAMPLE_RATE,
    speech_threshold: float = DEFAULT_SPEECH_THRESHOLD,
    release_threshold: float = DEFAULT_RELEASE_THRESHOLD,
    min_speech_ms: float = DEFAULT_MIN_SPEECH_MS,
    pre_pad_ms: float = DEFAULT_PRE_PAD_MS,
    post_pad_ms: float = DEFAULT_POST_PAD_MS,
    min_pause_ms: float = DEFAULT_MIN_PAUSE_MS,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    max_gap_merge_sec: float = DEFAULT_MAX_GAP_MERGE_SEC,
) -> ChunkPlan:
    """Assemble final pause-aware, length-bounded SpeechChunk list from per-frame VAD stats."""
    frame_sec = FRAME_SIZE / float(sample_rate)
    ms_per_frame = frame_sec * 1000.0

    min_speech_frames = max(1, round(min_speech_ms / ms_per_frame))
    pre_pad_frames = max(0, round(pre_pad_ms / ms_per_frame))
    post_pad_frames = max(0, round(post_pad_ms / ms_per_frame))
    min_pause_frames = max(1, round(min_pause_ms / ms_per_frame))
    target_frames = max(1, round(target_chunk_sec / frame_sec))
    max_frames = max(target_frames, round(max_chunk_sec / frame_sec))
    max_gap_frames = max(1, round(max_gap_merge_sec / frame_sec))

    islands = _extract_speech_islands(
        probs=probs,
        speech_threshold=speech_threshold,
        release_threshold=release_threshold,
        min_speech_frames=min_speech_frames,
        pre_pad_frames=pre_pad_frames,
        post_pad_frames=post_pad_frames,
        min_pause_frames=min_pause_frames,
    )

    total_duration_sec = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
    if not islands:
        return ChunkPlan(
            sample_rate=sample_rate,
            total_samples=total_samples,
            total_duration_sec=total_duration_sec,
            chunks=[],
            speech_duration_sec=0.0,
            skipped_silence_sec=total_duration_sec,
            scan_latency_ms=scan_latency_ms,
            vad_frames_scanned=len(probs),
        )

    # First ensure every island individually obeys <= max_frames
    bounded: list[tuple[int, int, bool]] = []
    for s, e in islands:
        if (e - s) > max_frames:
            bounded.extend(_split_long_island(s, e, probs, rms_vals, target_frames, max_frames))
        else:
            bounded.append((s, e, False))

    # Next coalesce consecutive short islands across brief pauses (<= max_gap_frames)
    # until reaching target_frames (never exceeding max_frames), while preserving longer dead silence skips.
    coalesced: list[tuple[int, int, bool]] = []
    cur_s, cur_e, cur_forced = bounded[0]
    coalesce_limit = max(target_frames, min(max_frames, round((target_chunk_sec + 4.0) / frame_sec)))

    for s, e, forced in bounded[1:]:
        gap = s - cur_e
        combined_len = e - cur_s
        if not cur_forced and not forced and gap <= max_gap_frames and combined_len <= coalesce_limit:
            cur_e = e
        else:
            coalesced.append((cur_s, cur_e, cur_forced))
            cur_s, cur_e, cur_forced = s, e, forced

    coalesced.append((cur_s, cur_e, cur_forced))

    # Materialize final sample-bounded SpeechChunk list
    chunks: list[SpeechChunk] = []
    prev_end_sample = 0
    speech_dur_sum = 0.0

    for idx, (fs, fe, forced) in enumerate(coalesced, start=1):
        s_samp = min(total_samples, fs * FRAME_SIZE)
        e_samp = min(total_samples, fe * FRAME_SIZE)
        if e_samp <= s_samp:
            continue
        s_sec = s_samp / float(sample_rate)
        e_sec = e_samp / float(sample_rate)
        dur_sec = e_sec - s_sec
        prec_sil = max(0.0, (s_samp - prev_end_sample) / float(sample_rate))
        chunks.append(
            SpeechChunk(
                chunk_index=idx,
                start_sample=s_samp,
                end_sample=e_samp,
                start_sec=s_sec,
                end_sec=e_sec,
                duration_sec=dur_sec,
                preceding_silence_sec=prec_sil,
                had_forced_split=forced,
            )
        )
        speech_dur_sum += dur_sec
        prev_end_sample = e_samp

    skipped_sil = max(0.0, total_duration_sec - speech_dur_sum)
    return ChunkPlan(
        sample_rate=sample_rate,
        total_samples=total_samples,
        total_duration_sec=total_duration_sec,
        chunks=chunks,
        speech_duration_sec=speech_dur_sum,
        skipped_silence_sec=skipped_sil,
        scan_latency_ms=scan_latency_ms,
        vad_frames_scanned=len(probs),
    )


def plan_wav_chunks(
    wav_path: Path,
    vad: SileroVAD | None = None,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    max_gap_merge_sec: float = DEFAULT_MAX_GAP_MERGE_SEC,
) -> ChunkPlan:
    """Scan a normalized 16 kHz mono PCM16 WAV on disk and return pause-aware chunks."""
    vad_engine = (
        vad
        if vad is not None
        else SileroVAD(DEFAULT_VAD_MODEL, intra_op_num_threads=DEFAULT_OFFLINE_VAD_THREADS)
    )
    t0 = time.perf_counter()
    probs, rms_vals, total_samples = _scan_probs_and_rms_from_wav(wav_path, vad_engine)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    return _build_chunk_plan(
        probs=probs,
        rms_vals=rms_vals,
        total_samples=total_samples,
        scan_latency_ms=scan_ms,
        sample_rate=SAMPLE_RATE,
        target_chunk_sec=target_chunk_sec,
        max_chunk_sec=max_chunk_sec,
        max_gap_merge_sec=max_gap_merge_sec,
    )


def plan_array_chunks(
    samples_16k: np.ndarray,
    vad: SileroVAD | None = None,
    target_chunk_sec: float = DEFAULT_TARGET_CHUNK_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    max_gap_merge_sec: float = DEFAULT_MAX_GAP_MERGE_SEC,
) -> ChunkPlan:
    """Scan an in-memory 16 kHz mono float32 numpy array and return pause-aware chunks."""
    vad_engine = (
        vad
        if vad is not None
        else SileroVAD(DEFAULT_VAD_MODEL, intra_op_num_threads=DEFAULT_OFFLINE_VAD_THREADS)
    )
    t0 = time.perf_counter()
    probs, rms_vals, total_samples = _scan_probs_and_rms_from_array(samples_16k, vad_engine)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    return _build_chunk_plan(
        probs=probs,
        rms_vals=rms_vals,
        total_samples=total_samples,
        scan_latency_ms=scan_ms,
        sample_rate=TARGET_SAMPLE_RATE,
        target_chunk_sec=target_chunk_sec,
        max_chunk_sec=max_chunk_sec,
        max_gap_merge_sec=max_gap_merge_sec,
    )


def extract_wav_segment(wav_path: Path, start_sample: int, end_sample: int) -> np.ndarray:
    """Seek and read only the requested [start_sample, end_sample) slice from a mono PCM16 WAV."""
    if end_sample <= start_sample:
        return np.zeros(0, dtype=np.float32)
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16 WAV for segment extraction.")
        wf.setpos(max(0, start_sample))
        raw = wf.readframes(end_sample - start_sample)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def run_self_tests() -> bool:
    """Verify pause splitting, dead-silence skipping, >28s forced fallback, and 30-min VAD speed."""
    from piper.voice import PiperVoice
    from audio_backend import _resample_float32_linear
    from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL

    print("=" * 72)
    print(" Stage 23.2: Silero VAD Long-Audio Chunker & 30-Min Benchmark")
    print("=" * 72)

    vad = SileroVAD(DEFAULT_VAD_MODEL, intra_op_num_threads=DEFAULT_OFFLINE_VAD_THREADS)
    if not DEFAULT_PIPER_MODEL.exists():
        print(f"Error: Piper model missing at {DEFAULT_PIPER_MODEL}")
        return False
    voice = PiperVoice.load(str(DEFAULT_PIPER_MODEL))

    def synth_16k(txt: str) -> np.ndarray:
        chunks = list(voice.synthesize(txt))
        raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
        return _resample_float32_linear(raw, source_rate=voice.config.sample_rate, target_rate=16000)

    clip_a = synth_16k("First short sentence for speech chunking.")
    clip_b = synth_16k("Second sentence separated by a long five second dead silence gap.")
    clip_long = synth_16k(
        "This continuous uninterrupted passage repeats ideas quickly without pausing so that it exceeds "
        "twenty eight seconds and forces the chunker to find the quietest syllable energy valley automatically "
        "rather than exceeding Whisper's thirty second acoustic context limit."
    )

    # Test 1: Dead silence (> 2s) skipped cleanly + WAV segment extraction
    gap_5s = np.zeros(5 * 16000, dtype=np.float32)
    combined = np.concatenate([np.zeros(16000, dtype=np.float32), clip_a, gap_5s, clip_b, np.zeros(16000, dtype=np.float32)])

    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "test_gap.wav"
        pcm16 = np.rint(np.clip(combined, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())

        plan = plan_wav_chunks(wav_p, vad=vad)
        assert len(plan.chunks) == 2, f"Expected 2 chunks around 5s silence, got {len(plan.chunks)}"
        assert plan.chunks[1].preceding_silence_sec >= 4.0, f"Expected >=4s gap tracked, got {plan.chunks[1].preceding_silence_sec:.2f}s"
        assert plan.skipped_silence_sec >= 5.5, f"Expected >=5.5s skipped silence, got {plan.skipped_silence_sec:.2f}s"
        seg0 = extract_wav_segment(wav_p, plan.chunks[0].start_sample, plan.chunks[0].end_sample)
        assert len(seg0) == (plan.chunks[0].end_sample - plan.chunks[0].start_sample)
        print(
            f"  [Pass 1/3] Dead-silence skipping & WAV seeking verified "
            f"(2 chunks, gap={plan.chunks[1].preceding_silence_sec:.2f}s, skipped={plan.skipped_silence_sec:.2f}s)."
        )

    # Test 2: Continuous >28s monologue stress test (must keep every chunk <= 28.0s)
    nonstop_36s = np.concatenate([clip_long, clip_long, clip_long])[: 36 * 16000]
    plan_long = plan_array_chunks(nonstop_36s, vad=vad)
    max_dur = max(c.duration_sec for c in plan_long.chunks)
    assert len(plan_long.chunks) >= 2, f"Expected split on 36s continuous audio, got {len(plan_long.chunks)}"
    assert max_dur <= DEFAULT_MAX_CHUNK_SEC + 0.05, f"Chunk duration {max_dur:.2f}s exceeded 28.0s cap!"
    print(f"  [Pass 2/3] >28s continuous speech splitting verified ({len(plan_long.chunks)} chunks, max_dur={max_dur:.2f}s).")

    # Test 3: Temporary 30-minute synthetic WAV in RAM endurance test (< 5.0s Silero VAD scan target)
    phrase_5s = clip_a[: min(len(clip_a), 5 * 16000)]
    block_20s = np.concatenate([phrase_5s, np.zeros(16000, dtype=np.float32), phrase_5s, np.zeros(4 * 16000, dtype=np.float32)])
    # Tile to exact 30 minutes (1800s * 16000 = 28,800,000 float32 samples ~ 110 MB RAM temporarily)
    target_30m_samples = 30 * 60 * 16000
    repeats = (target_30m_samples // len(block_20s)) + 1
    synth_30m = np.tile(block_20s, repeats)[:target_30m_samples]

    plan_30m = plan_array_chunks(synth_30m, vad=vad)
    scan_sec = plan_30m.scan_latency_ms / 1000.0
    max_dur_30m = max(c.duration_sec for c in plan_30m.chunks) if plan_30m.chunks else 0.0
    del synth_30m

    print(
        f"  [Pass 3/3] 30-Minute Endurance Scan Verified:\n"
        f"      • Total audio:     {plan_30m.total_duration_sec/60:.1f} min ({plan_30m.vad_frames_scanned:,} VAD frames)\n"
        f"      • Silero scan time:{scan_sec:.2f} s ({plan_30m.scan_latency_ms:.1f} ms) [Target: < 5.00 s]\n"
        f"      • Chunks created:  {len(plan_30m.chunks)} (max duration={max_dur_30m:.2f}s <= 28.0s)\n"
        f"      • Speech vs Skip:  {plan_30m.speech_duration_sec:.1f}s speech | {plan_30m.skipped_silence_sec:.1f}s silence skipped"
    )
    assert scan_sec < 5.0, f"30-minute Silero VAD scan took {scan_sec:.2f}s (exceeded 5.0s target)!"
    assert max_dur_30m <= DEFAULT_MAX_CHUNK_SEC + 0.05
    assert len(plan_30m.chunks) > 50

    print("=" * 72)
    print("  >>> ALL 3 STAGE 23.2 CHUNKER & 30-MINUTE TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Silero VAD pause-aware long-audio chunker.")
    parser.add_argument("file", nargs="?", type=Path, default=None, help="16 kHz mono PCM16 WAV file")
    parser.add_argument("--test", action="store_true", help="run self-tests + 30-min RAM endurance benchmark")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)
    if args.file is None:
        parser.error("file is required unless running --test")

    plan = plan_wav_chunks(args.file)
    print(f"Duration: {plan.total_duration_sec:.2f}s | Speech: {plan.speech_duration_sec:.2f}s | Chunks: {len(plan.chunks)} | Scan: {plan.scan_latency_ms:.1f} ms")
    for ch in plan.chunks[:20]:
        print(f"  Chunk {ch.chunk_index:3d}: [{ch.start_sec:7.2f}s -> {ch.end_sec:7.2f}s] dur={ch.duration_sec:5.2f}s gap_before={ch.preceding_silence_sec:5.2f}s")


if __name__ == "__main__":
    main()
