# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automated benchmark comparing Static Silence Endpointing vs Dynamic Turn Prediction.

Demonstrates Optimization 4 of Stage 17:
- Evaluates across all representative interactions in the benchmark manifest.
- Compares static 800 ms silence delay vs dynamic 288 ms turn-predicted silence delay.
- Counts silence frames after detected speech with accelerated speech input.
- A full wait does not establish that the whole prompt was captured.
- Saves structured dataset to logs/benchmark_turn_prediction.jsonl.
"""

from __future__ import annotations

import argparse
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

from detect_speech import FRAME_SIZE, SAMPLE_RATE, SileroVAD
from streaming_stt import StreamingSTT
from turn_predictor import TurnPredictor

LOGS_DIR = Path("logs")
DEFAULT_LOG_FILE = LOGS_DIR / "benchmark_turn_prediction.jsonl"
BENCHMARK_AUDIO_DIR = Path("recordings/benchmark")
PROMPTS_FILE = Path("benchmark/prompts.json")


def simulate_turn_endpointing(
    audio_path: Path,
    vad: SileroVAD,
    use_dynamic: bool = True,
    base_silence_ms: float = 800.0,
    fast_silence_ms: float = 288.0,
) -> dict[str, Any]:
    """Simulate accelerated speech and count silence frames to the first decision."""
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        if (sr, wf.getnchannels(), wf.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("Expected mono 16 kHz PCM16 benchmark input")
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    # Add 1.2s of trailing silence to simulate user silence after speech
    silence = np.zeros(int(1.2 * sr), dtype=np.float32)
    stream_samples = np.concatenate([samples, silence])

    vad.reset()
    stt = StreamingSTT(chunk_step_sec=0.5) if use_dynamic else None
    predictor = TurnPredictor(base_silence_ms=base_silence_ms, fast_silence_ms=fast_silence_ms)

    base_frames_needed = predictor.base_frames_needed
    current_frames_needed = base_frames_needed

    silence_counter = 0
    turn_predicted_fast = False
    prediction_reason = "static_threshold"
    speech_frames: list[np.ndarray] = []
    final_transcript = ""
    try:
        for i in range(0, len(stream_samples), FRAME_SIZE):
            chunk = stream_samples[i : i + FRAME_SIZE]
            if len(chunk) < FRAME_SIZE:
                chunk = np.pad(chunk, (0, FRAME_SIZE - len(chunk)))
            if vad.step(chunk) >= 0.5:
                # A prediction applies to just one pause.
                silence_counter = 0
                current_frames_needed = base_frames_needed
                turn_predicted_fast = False
                prediction_reason = "static_threshold"
                speech_frames.append(chunk)
                if stt is not None:
                    stt.feed_frame(chunk)
                time.sleep(0.002)
                continue
            if not speech_frames:
                continue

            silence_counter += 1
            time.sleep(0.032)
            if stt is not None:
                if silence_counter == 4:
                    stt.trigger_pause()
                elif 8 <= silence_counter < base_frames_needed and not turn_predicted_fast:
                    partial_txt = stt.get_partial_transcript()
                    is_complete, _, reason = predictor.evaluate_turn(partial_txt, speech_frames)
                    if is_complete and predictor.fast_frames_needed < base_frames_needed:
                        current_frames_needed = max(silence_counter, predictor.fast_frames_needed)
                        turn_predicted_fast = True
                        prediction_reason = reason
            if silence_counter >= current_frames_needed:
                break
        else:
            raise ValueError(f"No complete speech endpoint in {audio_path.name}")

        if stt is not None:
            text, _ = stt.finalize_checked()
            if text is None:
                raise RuntimeError(f"Incomplete streaming recognition for {audio_path.name}")
            final_transcript = text
    finally:
        if stt is not None:
            stt.close()

    decision_delay_ms = (silence_counter * 32.0)

    return {
        "audio_file": audio_path.name,
        "use_dynamic": use_dynamic,
        "silence_counter": silence_counter,
        "endpoint_delay_ms": decision_delay_ms,
        "turn_predicted_fast": turn_predicted_fast,
        "prediction_reason": prediction_reason,
        "transcript": final_transcript,
    }


def run_turn_benchmark(vad: SileroVAD) -> list[dict[str, Any]]:
    """Execute comparative benchmark across all manifest audio files."""
    with open(PROMPTS_FILE) as f:
        prompts = json.load(f)

    records: list[dict[str, Any]] = []

    print("\n" + "=" * 98)
    print(f"{'ID':<10} | {'Category':<14} | {'Static (ms)':<11} | {'Dynamic (ms)':<12} | {'Savings (ms)':<13} | {'Mode':<12} | {'Reason'}")
    print("-" * 98)

    for p in prompts:
        pid = f"Prompt-{p['id']:02d}"
        category = p["category"]
        fname = f"prompt_{p['id']:02d}_{p['name']}.wav"
        audio_path = BENCHMARK_AUDIO_DIR / fname

        if not audio_path.is_file():
            continue

        # 1. Static 800 ms baseline
        res_static = simulate_turn_endpointing(audio_path, vad, use_dynamic=False)

        # 2. Dynamic Turn Prediction
        res_dynamic = simulate_turn_endpointing(audio_path, vad, use_dynamic=True)

        delta_ms = res_static["endpoint_delay_ms"] - res_dynamic["endpoint_delay_ms"]
        mode_str = "FAST" if res_dynamic["turn_predicted_fast"] else "FULL WAIT"
        reason_short = res_dynamic["prediction_reason"][:20]

        print(
            f"{pid:<10} | {category:<14} | {res_static['endpoint_delay_ms']:>9.1f} ms | {res_dynamic['endpoint_delay_ms']:>10.1f} ms | {delta_ms:>11.1f} ms | {mode_str:<12} | {reason_short}"
        )

        records.append({
            "prompt_id": pid,
            "category": category,
            "audio_file": fname,
            "static_delay_ms": res_static["endpoint_delay_ms"],
            "dynamic_delay_ms": res_dynamic["endpoint_delay_ms"],
            "delta_ms": delta_ms,
            "turn_predicted_fast": res_dynamic["turn_predicted_fast"],
            "prediction_reason": res_dynamic["prediction_reason"],
            "transcript": res_dynamic["transcript"],
        })

    return records


def print_statistical_summary(records: list[dict[str, Any]]) -> None:
    """Print statistical breakdown of Static vs Dynamic endpointing delay."""
    static_delays = sorted(r["static_delay_ms"] for r in records)
    dyn_delays = sorted(r["dynamic_delay_ms"] for r in records)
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

    st_min, st_med, st_mean, st_p95, st_max = calc_stats(static_delays)
    dy_min, dy_med, dy_mean, dy_p95, dy_max = calc_stats(dyn_delays)
    d_min, d_med, d_mean, d_p95, d_max = calc_stats(deltas)

    fast_turns = sum(1 for r in records if r["turn_predicted_fast"])
    full_waits = n - fast_turns

    print("\n" + "=" * 76)
    print("      STAGE 17: DYNAMIC TURN PREDICTION BENCHMARK REPORT      ")
    print("=" * 76)
    print(f"Total Test Interactions:     {n}")
    print(f"Fast Turn Predictions:       {fast_turns} / {n} ({fast_turns/n*100:.1f}%)")
    print(f"Full silence waits:    {full_waits} / {n} ({full_waits/n*100:.1f}%)")
    print("-" * 76)
    print(f"{'Metric':<18} | {'Static Baseline':<16} | {'Dynamic Prediction':<18} | {'Time Saved'}")
    print("-" * 76)
    print(f"{'Minimum':<18} | {st_min:>13.1f} ms | {dy_min:>15.1f} ms | {st_min - dy_min:>14.1f} ms")
    print(f"{'Median (p50)':<18} | {st_med:>13.1f} ms | {dy_med:>15.1f} ms | {st_med - dy_med:>14.1f} ms ({((st_med-dy_med)/st_med)*100:.1f}%)")
    print(f"{'Mean':<18} | {st_mean:>13.1f} ms | {dy_mean:>15.1f} ms | {st_mean - dy_mean:>14.1f} ms ({((st_mean-dy_mean)/st_mean)*100:.1f}%)")
    print(f"{'95th Percentile':<18} | {st_p95:>13.1f} ms | {dy_p95:>15.1f} ms | {st_p95 - dy_p95:>14.1f} ms ({((st_p95-dy_p95)/st_p95)*100:.1f}%)")
    print(f"{'Maximum':<18} | {st_max:>13.1f} ms | {dy_max:>15.1f} ms | {st_max - dy_max:>14.1f} ms")
    print("=" * 76 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Static vs Dynamic Turn Prediction endpointing.")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    args = parser.parse_args()
    if args.log_file.exists():
        parser.error("Log already exists. Choose a new --log-file.")

    vad = SileroVAD()
    records = run_turn_benchmark(vad)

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
