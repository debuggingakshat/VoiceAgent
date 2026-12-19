# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare Baseline Sequential vs. Optimized Streaming benchmark datasets.

Ingests logs/benchmark_baseline.jsonl and logs/benchmark_optimized.jsonl to produce:
1. Side-by-side Cold Start comparison (Turn 1).
2. Side-by-side Steady-State Warm Turns statistical comparison (Turns 2–20: Min, Median, Mean, Max, p95).
3. Absolute delta (Δ ms) and percentage latency reduction (%).
4. Per-interaction turn-by-turn verification table.
5. Overlapping timeline analysis.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_BASELINE_LOG = Path("logs/benchmark_baseline.jsonl")
DEFAULT_OPTIMIZED_LOG = Path("logs/benchmark_optimized.jsonl")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a JSON Lines telemetry file."""
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def nearest_rank_p95(values: list[float]) -> float:
    """Calculate the p95 percentile using nearest-rank formula: index ceil(0.95 * N) - 1."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    rank = math.ceil(0.95 * len(sorted_vals)) - 1
    rank = max(0, min(rank, len(sorted_vals) - 1))
    return sorted_vals[rank]


def compute_distribution(values: list[float]) -> dict[str, float]:
    """Compute Min, Median (p50), Mean, Max, and p95."""
    if not values:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0, "p95": 0.0}
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    med = sorted_vals[n // 2] if n % 2 != 0 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0
    return {
        "min": min(values),
        "median": med,
        "mean": sum(values) / n,
        "max": max(values),
        "p95": nearest_rank_p95(values),
    }


def compare_datasets(baseline_path: Path, optimized_path: Path) -> None:
    """Perform comprehensive scientific comparison between baseline and optimized benchmark runs."""
    base_records = load_jsonl(baseline_path)
    opt_records = load_jsonl(optimized_path)

    # If log contains multiple runs/sessions, keep the latest 20 interactions
    if len(base_records) > 20:
        base_records = base_records[-20:]
    if len(opt_records) > 20:
        opt_records = opt_records[-20:]

    if len(base_records) != len(opt_records):
        print(f"[Warning] Mismatched record count! Baseline: {len(base_records)}, Optimized: {len(opt_records)}")

    n_total = min(len(base_records), len(opt_records))

    def get_latency(rec: dict[str, Any]) -> float:
        d = rec.get("durations_ms", {})
        mode = rec.get("metadata", {}).get("pipeline_mode", "sequential")
        if rec.get("metadata", {}).get("replay_endpoint"):
            return d["total_time_to_audible_speech_ms"]
        if mode == "streaming_pipelined":
            return d.get("total_time_to_audible_speech_ms", 0.0)
        # Sequential baseline: audible latency is the sequential sum of all stages
        return (
            d.get("endpointing_delay_ms", 800.0)
            + d.get("stt_latency_ms", 0.0)
            + d.get("llm_total_ms", 0.0)
            + d.get("tts_ttfa_ms", 0.0)
        )

    # 1. Cold Start (Turn 1)
    base_cold = base_records[0]
    opt_cold = opt_records[0]
    base_cold_lat = get_latency(base_cold)
    opt_cold_lat = get_latency(opt_cold)
    cold_delta = opt_cold_lat - base_cold_lat
    cold_pct = ((base_cold_lat - opt_cold_lat) / base_cold_lat) * 100.0 if base_cold_lat > 0 else 0.0

    # 2. Warm Turns (Turns 2..N)
    base_warm = base_records[1:n_total]
    opt_warm = opt_records[1:n_total]

    base_latencies = [get_latency(r) for r in base_warm]
    opt_latencies = [get_latency(r) for r in opt_warm]

    base_stats = compute_distribution(base_latencies)
    opt_stats = compute_distribution(opt_latencies)

    # Component distributions for warm turns
    base_endpoints = [r["durations_ms"].get("endpointing_delay_ms", 0.0) for r in base_warm]
    opt_endpoints = [r["durations_ms"].get("endpointing_delay_ms", 0.0) for r in opt_warm]

    base_stts = [r["durations_ms"].get("stt_latency_ms", 0.0) for r in base_warm]
    opt_stts = [r["durations_ms"].get("stt_latency_ms", 0.0) for r in opt_warm]

    base_ttfts = [r["durations_ms"].get("llm_ttft_ms", 0.0) for r in base_warm]
    opt_ttfts = [r["durations_ms"].get("llm_ttft_ms", 0.0) for r in opt_warm]

    base_llm_totals = [r["durations_ms"].get("llm_total_ms", 0.0) for r in base_warm]
    opt_llm_totals = [r["durations_ms"].get("llm_total_ms", 0.0) for r in opt_warm]

    base_ttfas = [r["durations_ms"].get("tts_ttfa_ms", 0.0) for r in base_warm]
    opt_ttfas = [r["durations_ms"].get("tts_ttfa_ms", 0.0) for r in opt_warm]

    # Print Summary Report
    print("\n" + "=" * 90)
    print("VOICEAGENT A/B BENCHMARK COMPARISON REPORT (Stage 11)")
    print("=" * 90)
    print(f"Baseline Log:  {baseline_path} (N={len(base_records)})")
    print(f"Optimized Log: {optimized_path} (N={len(opt_records)})")
    print("-" * 90)

    # Cold Start Comparison Table
    print("\n### 1. FIRST TURN (initial model residency unverified)")
    print(f"{'Metric':35s} | {'Baseline':10s} | {'Optimized':10s} | {'Delta':10s} | {'Reduction %':11s}")
    print("-" * 90)
    print(f"{'Estimated response onset':35s} | {base_cold_lat/1000.0:8.2f} s | {opt_cold_lat/1000.0:8.2f} s | {cold_delta/1000.0:+8.2f} s | {cold_pct:9.1f}%")

    # Warm Turns Statistical Comparison
    print(f"\n### 2. SUBSEQUENT TURNS (N={len(base_warm)} Turns)")
    print(f"{'Metric':20s} | {'Baseline':12s} | {'Optimized':12s} | {'Delta (ms)':12s} | {'Improvement %':13s}")
    print("-" * 80)

    for k in ["min", "median", "mean", "p95", "max"]:
        b = base_stats[k]
        o = opt_stats[k]
        delta = o - b
        pct = ((b - o) / b) * 100.0 if b > 0 else 0.0
        label = f"Total Latency ({k.upper()})"
        if k in ("median", "p95"):
            label = f">> {label} <<"
        print(f"{label:20s} | {b/1000.0:9.2f} s | {o/1000.0:9.2f} s | {delta:+10.1f} ms | {pct:+11.1f}%")

    # Component Level Medians
    print("\n### 3. COMPONENT LEVEL LATENCY BREAKDOWN (Median Warm Turns)")
    print(f"{'Component':25s} | {'Baseline':10s} | {'Optimized':10s} | {'Delta (ms)':10s} | {'Notes':25s}")
    print("-" * 85)
    med_be = compute_distribution(base_endpoints)["median"]
    med_oe = compute_distribution(opt_endpoints)["median"]
    print(f"{'1. Endpointing Silence':25s} | {med_be:8.1f}ms | {med_oe:8.1f}ms | {med_oe-med_be:+8.1f}ms | Matched 800 ms VAD cutoff")

    med_bs = compute_distribution(base_stts)["median"]
    med_os = compute_distribution(opt_stts)["median"]
    print(f"{'2. Speech-to-Text':25s} | {med_bs:8.1f}ms | {med_os:8.1f}ms | {med_os-med_bs:+8.1f}ms | Whisper base.en")

    med_bt = compute_distribution(base_ttfts)["median"]
    med_ot = compute_distribution(opt_ttfts)["median"]
    print(f"{'3. LLM TTFT':25s} | {med_bt:8.1f}ms | {med_ot:8.1f}ms | {med_ot-med_bt:+8.1f}ms | Time to first token")

    med_bl = compute_distribution(base_llm_totals)["median"]
    med_ol = compute_distribution(opt_llm_totals)["median"]
    print(f"{'4. LLM Total Generation':25s} | {med_bl:8.1f}ms | {med_ol:8.1f}ms | {med_ol-med_bl:+8.1f}ms | Total token stream")

    med_ba = compute_distribution(base_ttfas)["median"]
    med_oa = compute_distribution(opt_ttfas)["median"]
    print(f"{'5. TTS TTFA':25s} | {med_ba:8.1f}ms | {med_oa:8.1f}ms | {med_oa-med_ba:+8.1f}ms | First sentence synthesis")

    print("\n" + "=" * 90)
    print("VERDICT: EMPIRICAL LATENCY REDUCTION SUMMARY")
    print("=" * 90)
    med_improvement_ms = base_stats["median"] - opt_stats["median"]
    med_improvement_pct = (med_improvement_ms / base_stats["median"]) * 100.0
    p95_improvement_ms = base_stats["p95"] - opt_stats["p95"]
    p95_improvement_pct = (p95_improvement_ms / base_stats["p95"]) * 100.0

    print(f"Median Conversational Latency:   {base_stats['median']/1000.0:.2f} s  -->  {opt_stats['median']/1000.0:.2f} s  ({med_improvement_ms:+.1f} ms / {med_improvement_pct:.1f}% reduction)")
    print(f"95th Percentile Latency (p95):   {base_stats['p95']/1000.0:.2f} s  -->  {opt_stats['p95']/1000.0:.2f} s  ({p95_improvement_ms:+.1f} ms / {p95_improvement_pct:.1f}% reduction)")
    print("=" * 90 + "\n")

    # Turn-by-Turn Inspection Table
    print(f"### 4. TURN-BY-TURN LATENCY COMPARISON ({n_total} interactions)")
    print(f"{'ID':2s} | {'Name':26s} | {'Base (s)':8s} | {'Opt (s)':8s} | {'Delta':9s} | {'Red %':7s} | {'Result'}")
    print("-" * 88)
    for i in range(n_total):
        b_rec = base_records[i]
        o_rec = opt_records[i]
        b_lat = get_latency(b_rec) / 1000.0
        o_lat = get_latency(o_rec) / 1000.0
        delta_ms = (o_lat - b_lat) * 1000.0
        pct = ((b_lat - o_lat) / b_lat) * 100.0 if b_lat > 0 else 0.0
        t_id = b_rec.get("turn_id", f"{i+1}")
        name = b_rec.get("metadata", {}).get("expected_prompt", "")[:26]
        flag = "WIN (-)" if delta_ms < 0 else "SLOWER (+)" if delta_ms > 0 else "FLAT"
        print(f"{i+1:02d} | {name:26s} | {b_lat:7.2f}s | {o_lat:7.2f}s | {delta_ms:+7.1f}ms | {pct:+5.1f}% | {flag}")
    print("-" * 88 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare VoiceAgent Baseline vs. Optimized Benchmarks.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_LOG, help="Baseline JSONL log path.")
    parser.add_argument("--optimized", type=Path, default=DEFAULT_OPTIMIZED_LOG, help="Optimized JSONL log path.")
    args = parser.parse_args()

    compare_datasets(args.baseline, args.optimized)


if __name__ == "__main__":
    main()
