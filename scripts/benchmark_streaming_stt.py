# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automated benchmark comparing Batch STT vs Streaming Chunked STT.

Demonstrates Optimization 2 of Stage 16:
- Compares sequential post-endpointing STT latency against streaming overlapped STT.
- Evaluates across representative audio interactions from the benchmark manifest.
- Reports nonempty normalized agreement, independent of recognition accuracy.
- Generates structured JSON Lines dataset in logs/benchmark_streaming_stt.jsonl.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import wave

import numpy as np

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from streaming_stt import StreamingSTT
from transcribe_audio import DEFAULT_SERVER_URL, transcribe

LOGS_DIR = Path("logs")
DEFAULT_LOG_FILE = LOGS_DIR / "benchmark_streaming_stt.jsonl"
BENCHMARK_AUDIO_DIR = Path("recordings/benchmark")


def run_comparison(prompts_to_test: list[tuple[str, str, Path]]) -> list[dict[str, Any]]:
    """Execute A/B comparative benchmark across Batch STT and Streaming STT."""
    records: list[dict[str, Any]] = []

    print("\n" + "=" * 95)
    print(f"{'ID':<10} | {'Category':<14} | {'Batch (ms)':<10} | {'Stream (ms)':<11} | {'Delta (ms)':<11} | {'Speedup':<9} | {'Match'}")
    print("-" * 95)

    for prompt_id, category, audio_path in prompts_to_test:
        if not audio_path.is_file():
            print(f"Warning: Audio file not found at {audio_path}; skipping.")
            continue

        # Load audio samples
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            if (sr, wf.getnchannels(), wf.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected mono 16 kHz PCM16 benchmark input")
            raw = wf.readframes(wf.getnframes())
        speech_samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        # Create 800 ms of trailing silence (12,800 samples @ 16 kHz) simulating VAD cutoff
        silence_samples = np.zeros(int(0.8 * sr), dtype=np.float32)
        full_audio = np.concatenate([speech_samples, silence_samples])

        # ---------------------------------------------------------
        # 1. BATCH MODE: STT called AFTER 800 ms silence cutoff
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        batch_text, _, _ = transcribe(
            full_audio,
            server_url=DEFAULT_SERVER_URL,
            allow_cli_fallback=False,
        )
        batch_lat_ms = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------
        # 2. STREAMING MODE: Progressive chunks + eager pause trigger
        # ---------------------------------------------------------
        with closing(StreamingSTT(chunk_step_sec=0.5, server_url=DEFAULT_SERVER_URL)) as stt:
            # Stream speech frames (512 samples = 32 ms)
            for i in range(0, len(speech_samples), 512):
                chunk = speech_samples[i : i + 512]
                stt.feed_frame(chunk)
                time.sleep(len(chunk) / sr)

            # Eager pause trigger when speech ends
            stt.trigger_pause()

            # Simulate VAD 800 ms silence countdown (25 frames of 32 ms each)
            for i in range(0, len(silence_samples), 512):
                time.sleep(0.032)

            # VAD endpointing confirmed: call finalize()
            stream_text, stream_lat_ms = stt.finalize_checked()
            if stream_text is None:
                raise RuntimeError(f"Incomplete streaming recognition for {prompt_id}")
            partials_count = len(stt.partials)


        delta_ms = batch_lat_ms - stream_lat_ms
        speedup_pct = (delta_ms / batch_lat_ms) * 100.0 if batch_lat_ms > 0 else 0.0

        # Normalize texts for equality comparison
        norm_batch = batch_text.lower().replace(".", "").replace(",", "").replace("?", "").strip()
        norm_stream = stream_text.lower().replace(".", "").replace(",", "").replace("?", "").strip()
        matches = bool(norm_stream) and norm_batch == norm_stream
        match_str = "MATCH OK" if matches else "DIFF"

        print(
            f"{prompt_id:<10} | {category:<14} | {batch_lat_ms:>9.1f} | {stream_lat_ms:>10.2f} | {delta_ms:>10.1f} | {speedup_pct:>8.1f}% | {match_str}"
        )

        records.append({
            "prompt_id": prompt_id,
            "category": category,
            "audio_file": audio_path.name,
            "batch_latency_ms": batch_lat_ms,
            "streaming_latency_ms": stream_lat_ms,
            "delta_ms": delta_ms,
            "speedup_pct": speedup_pct,
            "partials_count": partials_count,
            "transcript_batch": batch_text,
            "transcript_streaming": stream_text,
            "transcripts_match": matches,
        })

    return records


def print_statistical_summary(records: list[dict[str, Any]]) -> None:
    """Print statistical breakdown of Batch vs Streaming post-endpoint STT latency."""
    batch_lats = sorted(r["batch_latency_ms"] for r in records)
    stream_lats = sorted(r["streaming_latency_ms"] for r in records)
    deltas = sorted(r["delta_ms"] for r in records)
    n = len(records)

    def calc_stats(vals: list[float]) -> tuple[float, float, float, float, float]:
        min_v = vals[0]
        max_v = vals[-1]
        med_v = vals[n // 2] if n % 2 != 0 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0
        mean_v = sum(vals) / n
        p95_rank = math.ceil(0.95 * n) - 1
        p95_v = vals[p95_rank]
        return min_v, med_v, mean_v, p95_v, max_v

    b_min, b_med, b_mean, b_p95, b_max = calc_stats(batch_lats)
    s_min, s_med, s_mean, s_p95, s_max = calc_stats(stream_lats)
    d_min, d_med, d_mean, d_p95, d_max = calc_stats(deltas)

    print("\n" + "=" * 72)
    print("      STAGE 16: STREAMING STT BENCHMARK STATISTICAL REPORT      ")
    print("=" * 72)
    print(f"Total Test Interactions:     {n}")
    matches = sum(r["transcripts_match"] for r in records)
    print(f"Transcript agreement:        {matches} / {n} ({100 * matches / n:.1f}% normalized match)")
    print("-" * 72)
    print(f"{'Metric':<18} | {'Batch STT':<14} | {'Streaming STT':<14} | {'Residual wait saved'}")
    print("-" * 72)
    print(f"{'Minimum':<18} | {b_min:>12.1f} ms | {s_min:>12.2f} ms | {b_min - s_min:>13.1f} ms")
    print(f"{'Median (p50)':<18} | {b_med:>12.1f} ms | {s_med:>12.2f} ms | {b_med - s_med:>13.1f} ms ({((b_med-s_med)/b_med)*100:.1f}%)")
    print(f"{'Mean':<18} | {b_mean:>12.1f} ms | {s_mean:>12.2f} ms | {b_mean - s_mean:>13.1f} ms ({((b_mean-s_mean)/b_mean)*100:.1f}%)")
    print(f"{'95th Percentile':<18} | {b_p95:>12.1f} ms | {s_p95:>12.2f} ms | {b_p95 - s_p95:>13.1f} ms ({((b_p95-s_p95)/b_p95)*100:.1f}%)")
    print(f"{'Maximum':<18} | {b_max:>12.1f} ms | {s_max:>12.2f} ms | {b_max - s_max:>13.1f} ms")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Batch vs Streaming STT latency.")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    args = parser.parse_args()
    if args.log_file.exists():
        parser.error("Log already exists. Choose a new --log-file.")

    prompts_to_test = [
        ("Prompt-01", "Short Snappy", BENCHMARK_AUDIO_DIR / "prompt_01_01_hello.wav"),
        ("Prompt-02", "Short Snappy", BENCHMARK_AUDIO_DIR / "prompt_02_02_time_query.wav"),
        ("Prompt-03", "Short Snappy", BENCHMARK_AUDIO_DIR / "prompt_03_03_thank_you.wav"),
        ("Prompt-04", "Medium Info", BENCHMARK_AUDIO_DIR / "prompt_04_04_ocean_tides.wav"),
        ("Prompt-05", "Medium Info", BENCHMARK_AUDIO_DIR / "prompt_05_05_moon_distance.wav"),
        ("Prompt-06", "Medium Info", BENCHMARK_AUDIO_DIR / "prompt_06_06_bread_ingredients.wav"),
        ("Prompt-08", "Long Complex", BENCHMARK_AUDIO_DIR / "prompt_08_08_train_velocities.wav"),
        ("Prompt-10", "Long Complex", BENCHMARK_AUDIO_DIR / "prompt_10_10_compiler_pipeline.wav"),
        ("Prompt-14", "Multi-Turn", BENCHMARK_AUDIO_DIR / "prompt_14_14_context_turn1_jupiter.wav"),
        ("Prompt-18", "Acoustic Chal", BENCHMARK_AUDIO_DIR / "prompt_18_18_digits_serial_number.wav"),
    ]

    records = run_comparison(prompts_to_test)

    # Save structured JSONL records
    if not records:
        parser.error("No records collected. Check the benchmark fixtures.")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log_file, "x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved streaming benchmark records to: {args.log_file}")

    print_statistical_summary(records)


if __name__ == "__main__":
    main()
