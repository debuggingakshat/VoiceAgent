# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""A/B Benchmark comparison between Sentence-Level TTS and Phrase-Level TTS.

Demonstrates Optimization 3 of Stage 17:
- Compares sentence chunking vs 3-5 word phrase chunking.
- Simulates the delay to first dispatch using alternating words and whitespace.
- Measures Piper TTS synthesis latency for Chunk 1.
- Estimates first-chunk readiness without an LLM or speaker playback.
- Saves structured dataset to logs/benchmark_phrase_tts.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from piper.voice import PiperVoice

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from piper_loader import PiperModelError, load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL
from text_chunker import TextChunker

LOGS_DIR = Path("logs")
DEFAULT_LOG_FILE = LOGS_DIR / "benchmark_phrase_tts.jsonl"


# Representative LLM responses from the benchmark dataset
BENCHMARK_RESPONSES = [
    ("Prompt-01", "Short Snappy", "Hello! How can I help you today?"),
    ("Prompt-02", "Short Snappy", "The current time is approximately four thirty PM."),
    ("Prompt-03", "Short Snappy", "You're very welcome! Let me know if you need anything else."),
    ("Prompt-04", "Medium Info", "Ocean tides are caused primarily by the gravitational pull of the moon and the sun on Earth's oceans. As the Earth rotates, water bulges outward on opposite sides."),
    ("Prompt-05", "Medium Info", "The average distance from the Earth to the Moon is about two hundred thirty-eight thousand miles, which takes light about 1.3 seconds to travel."),
    ("Prompt-06", "Medium Info", "To make bread, you will need flour, water, yeast, and salt. Mixing these together allows the gluten network to develop."),
    ("Prompt-08", "Long Complex", "If train A travels east at sixty miles per hour and train B travels west at eighty miles per hour, their relative speed of approach is one hundred forty miles per hour."),
    ("Prompt-10", "Long Complex", "A compiler pipeline consists of several stages: lexical analysis, parsing, semantic analysis, intermediate code generation, optimization, and target code generation."),
    ("Prompt-14", "Multi-Turn", "Jupiter has ninety-five confirmed moons, with the four largest being Io, Europa, Ganymede, and Callisto."),
    ("Prompt-18", "Acoustic Chal", "Certainly, serial number four eight two zero nine dash X has been logged successfully into our database."),
]


def benchmark_chunker_mode(
    text: str,
    voice: PiperVoice,
    enable_phrase: bool,
    token_interval_ms: float = 33.0,  # ~30 tokens/sec typical local Qwen speed
) -> dict[str, Any]:
    """Simulate streaming token arrival and measure time to first audio (TTFA)."""
    tokens = re.findall(r"\S+|\s+", text)
    chunker = TextChunker(enable_phrase_streaming=enable_phrase)

    # 1. Stream tokens until Chunk 1 is produced
    tokens_fed = 0
    first_chunk = ""

    for tok in tokens:
        tokens_fed += 1
        # In a real pipeline, each token takes ~33 ms of LLM decoding
        chunks = chunker.add_token(tok)
        if chunks:
            first_chunk = chunks[0]
            break

    if not first_chunk:
        flushed = chunker.flush()
        if flushed:
            first_chunk = flushed[0]

    llm_tokens_delay_ms = tokens_fed * token_interval_ms

    if not first_chunk:
        raise ValueError("No speakable first chunk")

    # 2. Measure Piper synthesis latency for Chunk 1
    t_synth_start = time.perf_counter()
    raw_chunks = list(voice.synthesize(first_chunk))
    audio_float = np.concatenate([c.audio_float_array for c in raw_chunks]) if raw_chunks else np.zeros(0, dtype=np.float32)
    tts_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
    if not len(audio_float):
        raise ValueError("Piper returned no audio for the first chunk")
    audio_duration_sec = len(audio_float) / voice.config.sample_rate

    # Total TTFA = time to generate Chunk 1 tokens + TTS synthesis latency
    total_ttfa_ms = llm_tokens_delay_ms + tts_synth_ms

    return {
        "first_chunk": first_chunk,
        "first_chunk_words": len(first_chunk.split()),
        "tokens_fed": tokens_fed,
        "llm_token_time_ms": llm_tokens_delay_ms,
        "tts_synth_ms": tts_synth_ms,
        "audio_duration_sec": audio_duration_sec,
        "total_ttfa_ms": total_ttfa_ms,
    }


def run_phrase_benchmark(voice: PiperVoice) -> list[dict[str, Any]]:
    """Compare Sentence-level vs Phrase-level chunking across benchmark manifest."""
    records: list[dict[str, Any]] = []

    print("\n" + "=" * 96)
    print(f"{'ID':<10} | {'Category':<14} | {'Sentence TTFA':<14} | {'Phrase TTFA':<12} | {'Savings (ms)':<13} | {'Speedup':<9} | {'Phrase 1'}")
    print("-" * 96)

    # Exclude initialization and alternate which mode runs first in each pair.
    list(voice.synthesize("Warm up."))
    for i, (prompt_id, category, response_text) in enumerate(BENCHMARK_RESPONSES):
        order = (False, True) if i % 2 == 0 else (True, False)
        results = {mode: benchmark_chunker_mode(response_text, voice, enable_phrase=mode)
                   for mode in order}
        sent_res, phr_res = results[False], results[True]

        delta_ms = sent_res["total_ttfa_ms"] - phr_res["total_ttfa_ms"]
        speedup_pct = (delta_ms / sent_res["total_ttfa_ms"]) * 100.0 if sent_res["total_ttfa_ms"] > 0 else 0.0

        phrase_sample = phr_res["first_chunk"]
        if len(phrase_sample) > 24:
            phrase_sample = phrase_sample[:21] + "..."

        print(
            f"{prompt_id:<10} | {category:<14} | {sent_res['total_ttfa_ms']:>10.1f} ms  | {phr_res['total_ttfa_ms']:>9.1f} ms | {delta_ms:>11.1f} ms | {speedup_pct:>7.1f}% | \"{phrase_sample}\""
        )

        records.append({
            "prompt_id": prompt_id,
            "timing_basis": "simulated_33ms_per_text_fragment_plus_measured_synthesis",
            "first_mode": "phrase" if order[0] else "sentence",
            "category": category,
            "response_text": response_text,
            "sentence_chunk_1": sent_res["first_chunk"],
            "sentence_chunk_words": sent_res["first_chunk_words"],
            "sentence_synth_ms": sent_res["tts_synth_ms"],
            "sentence_ttfa_ms": sent_res["total_ttfa_ms"],
            "phrase_chunk_1": phr_res["first_chunk"],
            "phrase_chunk_words": phr_res["first_chunk_words"],
            "phrase_synth_ms": phr_res["tts_synth_ms"],
            "phrase_ttfa_ms": phr_res["total_ttfa_ms"],
            "delta_ms": delta_ms,
            "speedup_pct": speedup_pct,
            "playback_duration_sec": phr_res["audio_duration_sec"],
        })

    return records


def print_statistical_summary(records: list[dict[str, Any]]) -> None:
    """Print statistical breakdown of Sentence vs Phrase TTFA."""
    sent_ttfas = sorted(r["sentence_ttfa_ms"] for r in records)
    phr_ttfas = sorted(r["phrase_ttfa_ms"] for r in records)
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

    s_min, s_med, s_mean, s_p95, s_max = calc_stats(sent_ttfas)
    p_min, p_med, p_mean, p_p95, p_max = calc_stats(phr_ttfas)
    d_min, d_med, d_mean, d_p95, d_max = calc_stats(deltas)

    print("\n" + "=" * 76)
    print("      STAGE 17: PHRASE-LEVEL TTS STREAMING BENCHMARK REPORT      ")
    print("=" * 76)
    print("Estimated TTFA = 33 ms per word or whitespace fragment + measured synthesis. No playback.")
    print(f"Total Test Interactions:     {n}")
    print(f"Average Phrase 1 Words:      {sum(r['phrase_chunk_words'] for r in records) / n:.1f} words (vs {sum(r['sentence_chunk_words'] for r in records) / n:.1f} in sentence mode)")
    print("-" * 76)
    print(f"{'Metric':<18} | {'Sentence TTS TTFA':<18} | {'Phrase TTS TTFA':<16} | {'Time Saved'}")
    print("-" * 76)
    print(f"{'Minimum':<18} | {s_min:>15.1f} ms | {p_min:>13.1f} ms | {s_min - p_min:>14.1f} ms")
    print(f"{'Median (p50)':<18} | {s_med:>15.1f} ms | {p_med:>13.1f} ms | {s_med - p_med:>14.1f} ms ({((s_med-p_med)/s_med)*100:.1f}%)")
    print(f"{'Mean':<18} | {s_mean:>15.1f} ms | {p_mean:>13.1f} ms | {s_mean - p_mean:>14.1f} ms ({((s_mean-p_mean)/s_mean)*100:.1f}%)")
    print(f"{'95th Percentile':<18} | {s_p95:>15.1f} ms | {p_p95:>13.1f} ms | {s_p95 - p_p95:>14.1f} ms ({((s_p95-p_p95)/s_p95)*100:.1f}%)")
    print(f"{'Maximum':<18} | {s_max:>15.1f} ms | {p_max:>13.1f} ms | {s_max - p_max:>14.1f} ms")
    print("=" * 76 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Sentence vs Phrase TTS streaming.")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--piper-model", type=Path, default=DEFAULT_PIPER_MODEL)
    args = parser.parse_args()
    if args.log_file.exists():
        parser.error("Log already exists. Choose a new --log-file.")

    print(f"Loading Piper voice from {args.piper_model}...")
    voice = load_piper_voice(args.piper_model)

    records = run_phrase_benchmark(voice)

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
    try:
        main()
    except PiperModelError as exc:
        raise SystemExit(str(exc)) from None
