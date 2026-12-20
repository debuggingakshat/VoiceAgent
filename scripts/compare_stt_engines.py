# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""A/B Benchmark comparison between subprocess CLI fallback and resident whisper-server loopback.

Demonstrates Optimization 1 of Stage 16:
- Compares cold/spawn subprocess overhead against warm in-memory loopback inference.
- Evaluates across 10 representative audio interactions from the benchmark manifest.
- Reports normalized transcript agreement between the two engines.
- Computes Min, Median, Mean, and p95 latency distributions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from transcribe_audio import (
    DEFAULT_SERVER_URL,
    clean_transcript,
    transcribe_via_cli,
    get_default_server_manager,
    transcribe,
)

LOGS_DIR = Path("logs")
DEFAULT_LOG_FILE = LOGS_DIR / "benchmark_stt.jsonl"
BENCHMARK_AUDIO_DIR = Path("recordings/benchmark")


def run_stt_comparison(prompts_to_test: list[tuple[str, str, Path]]) -> list[dict[str, Any]]:
    """Execute A/B comparative transcription across CLI and Server modes."""
    records: list[dict[str, Any]] = []
    manager = get_default_server_manager()

    print("\nEnsuring resident whisper-server is active on loopback...")
    t0 = time.perf_counter()
    manager.ensure_running()
    startup_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Resident whisper-server ready ({startup_ms:.1f} ms initialization).")

    # Warm up server with a quick inference to eliminate cold cache effects
    warmup_audio = prompts_to_test[0][2]
    transcribe(warmup_audio, server_url=DEFAULT_SERVER_URL, allow_cli_fallback=False)

    print("\n" + "=" * 90)
    print(f"{'ID':<10} | {'Category':<14} | {'CLI (ms)':<9} | {'Server (ms)':<11} | {'Delta (ms)':<11} | {'Speedup':<9} | {'Match'}")
    print("-" * 90)

    for prompt_id, category, audio_path in prompts_to_test:
        if not audio_path.is_file():
            print(f"Warning: Audio file not found at {audio_path}; skipping.")
            continue

        # 1. Measure CLI (subprocess spawn + model reload from disk)
        start = time.perf_counter()
        raw_cli = transcribe_via_cli(audio_path)
        lat_cli = (time.perf_counter() - start) * 1000.0
        text_cli = clean_transcript(raw_cli)

        # 2. Measure Server (persistent in-memory loopback)
        text_srv, lat_srv, _ = transcribe(
            audio_path,
            server_url=DEFAULT_SERVER_URL,
            allow_cli_fallback=False,
            autostart_server=False,
        )

        delta_ms = lat_cli - lat_srv
        speedup_pct = (delta_ms / lat_cli) * 100.0 if lat_cli > 0 else 0.0
        # Normalize transcripts for equality check
        norm_cli = text_cli.lower().replace(".", "").replace(",", "").strip()
        norm_srv = text_srv.lower().replace(".", "").replace(",", "").strip()
        matches = bool(norm_cli) and norm_cli == norm_srv

        match_str = "MATCH OK" if matches else "DIFF"
        print(
            f"{prompt_id:<10} | {category:<14} | {lat_cli:>8.1f} | {lat_srv:>10.1f} | {delta_ms:>10.1f} | {speedup_pct:>8.1f}% | {match_str}"
        )

        records.append({
            "prompt_id": prompt_id,
            "category": category,
            "audio_file": audio_path.name,
            "cli_latency_ms": lat_cli,
            "server_latency_ms": lat_srv,
            "delta_ms": delta_ms,
            "speedup_pct": speedup_pct,
            "transcript_cli": text_cli,
            "transcript_server": text_srv,
            "transcripts_match": matches,
        })

    return records


def print_statistical_summary(records: list[dict[str, Any]]) -> None:
    """Print statistical breakdown of CLI vs Server latency."""
    cli_lats = sorted(r["cli_latency_ms"] for r in records)
    srv_lats = sorted(r["server_latency_ms"] for r in records)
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

    cli_min, cli_med, cli_mean, cli_p95, cli_max = calc_stats(cli_lats)
    srv_min, srv_med, srv_mean, srv_p95, srv_max = calc_stats(srv_lats)
    d_min, d_med, d_mean, d_p95, d_max = calc_stats(deltas)

    print("\n" + "=" * 70)
    print("      STAGE 16: STT ENGINE A/B BENCHMARK STATISTICAL REPORT      ")
    print("=" * 70)
    print(f"Total Test Interactions:     {n}")
    matches = sum(r["transcripts_match"] for r in records)
    print(f"Transcript agreement:        {matches} / {n} ({100 * matches / n:.1f}% normalized match)")
    print("-" * 70)
    print(f"{'Metric':<18} | {'CLI Subprocess':<15} | {'Server Loopback':<15} | {'Savings'}")
    print("-" * 70)
    print(f"{'Minimum':<18} | {cli_min:>13.1f} ms | {srv_min:>13.1f} ms | {cli_min - srv_min:>14.1f} ms")
    print(f"{'Median (p50)':<18} | {cli_med:>13.1f} ms | {srv_med:>13.1f} ms | {cli_med - srv_med:>14.1f} ms ({((cli_med-srv_med)/cli_med)*100:.1f}%)")
    print(f"{'Mean':<18} | {cli_mean:>13.1f} ms | {srv_mean:>13.1f} ms | {cli_mean - srv_mean:>14.1f} ms ({((cli_mean-srv_mean)/cli_mean)*100:.1f}%)")
    print(f"{'95th Percentile':<18} | {cli_p95:>13.1f} ms | {srv_p95:>13.1f} ms | {cli_p95 - srv_p95:>14.1f} ms ({((cli_p95-srv_p95)/cli_p95)*100:.1f}%)")
    print(f"{'Maximum':<18} | {cli_max:>13.1f} ms | {srv_max:>13.1f} ms | {cli_max - srv_max:>14.1f} ms")
    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark STT latency between CLI and resident server.")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    args = parser.parse_args()
    if args.log_file.exists():
        parser.error("Log already exists. Choose a new --log-file.")

    # 10 representative prompt audio recordings from the benchmark manifest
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

    records = run_stt_comparison(prompts_to_test)

    # Save structured JSONL records
    if not records:
        parser.error("No records collected. Check the benchmark fixtures.")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log_file, "x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Saved benchmark records to: {args.log_file}")

    print_statistical_summary(records)


if __name__ == "__main__":
    main()
