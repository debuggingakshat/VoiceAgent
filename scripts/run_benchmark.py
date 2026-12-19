# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Execute the 20-interaction baseline benchmark on frozen reference audio.

Feeds standardized audio clips into the pipeline, records structured telemetry,
and computes p50/p95 latency distributions and component bottleneck breakdowns.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time
import wave
from typing import Any

import numpy as np

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from chat_with_ollama import (
    DEFAULT_ENDPOINT as DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    stream_chat,
)
from detect_speech import (
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE,
    SileroVAD,
)
from latency_logger import EventName, LatencyLogger, TurnCollector
from streaming_pipeline import StreamingPipeline
from synthesize_speech import (
    DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL,
    PiperVoice,
    sanitize_text_for_tts,
    synthesize_and_play,
)
from transcribe_audio import transcribe


BENCHMARK_PROMPTS_PATH = Path("benchmark/prompts.json")
BENCHMARK_AUDIO_DIR = Path("recordings/benchmark")
BENCHMARK_LOG_PATH = Path("logs/benchmark_baseline.jsonl")
BENCHMARK_OPTIMIZED_LOG_PATH = Path("logs/benchmark_optimized.jsonl")


def load_pcm16_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a 16-bit PCM mono WAV file into float32 samples (-1.0 to +1.0)."""
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)
        samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate


def simulate_vad_stream(
    vad: SileroVAD,
    samples: np.ndarray,
    threshold: float = 0.5,
    silence_threshold_ms: float = 800.0,
    pre_roll_ms: float = 300.0,
    min_speech_ms: float = 250.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stream audio frames through Silero VAD to detect turn endpointing identically to live mic."""
    pre_roll_frames = max(1, int(pre_roll_ms / 32.0))
    silence_frames_needed = int(silence_threshold_ms / 32.0)
    min_speech_frames = int(min_speech_ms / 32.0)

    pre_roll_buffer: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    speech_frames: list[np.ndarray] = []

    state = "LISTENING"
    silence_counter = 0
    speech_frame_count = 0
    vad.reset()

    last_speech_time_sec = 0.0
    turn_start_time_sec = 0.0
    endpoint_decision_time_sec = 0.0

    n_chunks = len(samples) // FRAME_SIZE

    for i in range(n_chunks):
        chunk = samples[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        t_now = i * (FRAME_SIZE / SAMPLE_RATE)
        prob = vad.step(chunk)

        if state == "LISTENING":
            pre_roll_buffer.append(chunk)
            if prob >= threshold:
                state = "IN_SPEECH"
                turn_start_time_sec = t_now
                last_speech_time_sec = t_now
                speech_frame_count = 1
                silence_counter = 0
                speech_frames.extend(pre_roll_buffer)

        elif state == "IN_SPEECH":
            speech_frames.append(chunk)
            if prob >= threshold:
                speech_frame_count += 1
                silence_counter = 0
                last_speech_time_sec = t_now
            else:
                silence_counter += 1

            if silence_counter >= silence_frames_needed:
                endpoint_decision_time_sec = t_now
                if speech_frame_count >= min_speech_frames:
                    captured = np.concatenate(speech_frames)
                    endpoint_delay_ms = (endpoint_decision_time_sec - last_speech_time_sec) * 1000.0
                    return captured, {
                        "t_speech_start_sec": turn_start_time_sec,
                        "t_last_speech_sec": last_speech_time_sec,
                        "t_decision_sec": endpoint_decision_time_sec,
                        "endpoint_delay_ms": endpoint_delay_ms,
                        "speech_frames": speech_frame_count,
                        "audio_duration_sec": len(captured) / SAMPLE_RATE,
                        "truncated_early": (i < n_chunks - silence_frames_needed - 1),
                    }
                else:
                    state = "LISTENING"
                    speech_frames.clear()
                    pre_roll_buffer.clear()
                    silence_counter = 0
                    speech_frame_count = 0

    # If stream ends without formal cutoff
    if speech_frames:
        captured = np.concatenate(speech_frames)
        endpoint_delay_ms = (n_chunks * 0.032 - last_speech_time_sec) * 1000.0
        return captured, {
            "t_speech_start_sec": turn_start_time_sec,
            "t_last_speech_sec": last_speech_time_sec,
            "t_decision_sec": n_chunks * 0.032,
            "endpoint_delay_ms": endpoint_delay_ms,
            "speech_frames": speech_frame_count,
            "audio_duration_sec": len(captured) / SAMPLE_RATE,
            "truncated_early": False,
        }

    return np.zeros(0, dtype=np.float32), {
        "t_speech_start_sec": 0.0,
        "t_last_speech_sec": 0.0,
        "t_decision_sec": 0.0,
        "endpoint_delay_ms": 0.0,
        "speech_frames": 0,
        "audio_duration_sec": 0.0,
        "truncated_early": False,
    }


def nearest_rank_p95(values: list[float]) -> float:
    """Calculate the p95 percentile using nearest-rank formula: ceil(0.95 * N) - 1 index."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    rank = math.ceil(0.95 * len(sorted_vals)) - 1
    rank = max(0, min(rank, len(sorted_vals) - 1))
    return sorted_vals[rank]


def run_benchmark(
    manifest_path: Path = BENCHMARK_PROMPTS_PATH,
    audio_dir: Path = BENCHMARK_AUDIO_DIR,
    log_path: Path = BENCHMARK_OPTIMIZED_LOG_PATH,
    play_audio: bool = False,
    silence_threshold_ms: float = 800.0,
    stream_tts: bool = True,
    piper_model: Path = DEFAULT_PIPER_MODEL,
) -> None:
    """Execute the full 20-turn benchmark suite against either streaming or baseline pipeline."""
    with manifest_path.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    mode_title = (
        "VoiceAgent Optimized Streaming Benchmark (Stage 11)"
        if stream_tts
        else "VoiceAgent Baseline Sequential Benchmark (Stage 9)"
    )
    print(f"\n{'='*25} {mode_title} {'='*25}")
    print(f"Interactions to run: {len(prompts)}")
    print(f"Pipeline mode:       {'Streaming Pipelined TTS (overlapped)' if stream_tts else 'Sequential Baseline'}")
    print(f"Silence threshold:   {silence_threshold_ms} ms")
    print(f"Log destination:     {log_path}")
    print(f"Audio playback:      {'Enabled' if play_audio else 'Simulated timing (silent)'}")
    print(f"{'='*72}\n")

    # 1. Initialize models
    print(f"Initializing {'optimized' if stream_tts else 'baseline'} components...")
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    print(f"Reply voice: {piper_model.name}")
    voice = PiperVoice.load(str(piper_model))
    logger = LatencyLogger(log_file=log_path)

    streaming_pipeline: StreamingPipeline | None = None
    if stream_tts:
        streaming_pipeline = StreamingPipeline(piper_voice=voice, play_audio=play_audio)

    llm_args = argparse.Namespace(
        model=DEFAULT_OLLAMA_MODEL,
        system=DEFAULT_SYSTEM_PROMPT,
        keep_alive="10m",
        endpoint=DEFAULT_OLLAMA_ENDPOINT,
        timeout=30.0,
    )

    history: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []

    for item in prompts:
        item_id = item["id"]
        name = item["name"]
        category = item["category"]
        expected_text = item["prompt_text"]
        reset_history = item.get("reset_history_before", True)

        if reset_history:
            history.clear()

        audio_file = audio_dir / f"prompt_{item_id:02d}_{name}.wav"
        if not audio_file.is_file():
            print(f"[ERROR] Audio file not found: {audio_file}")
            continue

        raw_samples, sr = load_pcm16_wav(audio_file)
        collector = logger.new_turn(item_id)
        collector.set_metadata("category", category)
        collector.set_metadata("expected_prompt", expected_text)

        print(f"\n--- Interaction [{item_id:02d}/20]: {name} ({category}) ---")
        print(f"Prompt: \"{expected_text}\"")

        # -----------------------------------------------------------------
        # Stage 1: VAD & Endpointing
        # -----------------------------------------------------------------
        t_ref_start = time.perf_counter()
        captured_audio, vad_meta = simulate_vad_stream(
            vad,
            raw_samples,
            silence_threshold_ms=silence_threshold_ms,
        )

        # Map simulated VAD timing realistically relative to STT start
        endpoint_delay_sec = vad_meta["endpoint_delay_ms"] / 1000.0
        t_endpoint = time.perf_counter()
        t_last_speech = t_endpoint - endpoint_delay_sec
        t_speech_start = t_last_speech - vad_meta["audio_duration_sec"]

        collector.record_event(EventName.SPEECH_START, t_speech_start)
        collector.record_event(EventName.LAST_SPEECH_SAMPLE, t_last_speech)
        collector.record_event(EventName.ENDPOINT_DECISION, t_endpoint)
        collector.set_metadata("audio_duration_sec", vad_meta["audio_duration_sec"])
        collector.set_metadata("speech_frames", vad_meta["speech_frames"])
        collector.set_metadata("truncated_early", vad_meta["truncated_early"])

        if vad_meta["truncated_early"]:
            print(f"  [VAD Note] Premature cutoff triggered by intra-sentence pause! (Speech: {vad_meta['audio_duration_sec']:.2f}s)")

        # -----------------------------------------------------------------
        # Stage 2: Whisper STT
        # -----------------------------------------------------------------
        t_stt_start = time.perf_counter()
        collector.record_event(EventName.STT_START, t_stt_start)
        transcript, stt_latency_ms, stt_engine = transcribe(captured_audio)
        t_stt_end = time.perf_counter()

        collector.record_event(EventName.STT_END, t_stt_end)
        collector.set_metadata("stt_engine", stt_engine)
        print(f"  STT ({stt_engine}): \"{transcript}\" ({stt_latency_ms:.1f} ms)")

        # -----------------------------------------------------------------
        # Stage 3: Ollama Qwen LLM
        # -----------------------------------------------------------------
        messages = [*history, {"role": "user", "content": transcript or expected_text}]

        if stream_tts and streaming_pipeline is not None:
            output_wav = Path(f"recordings/derived/benchmark_turn_{item_id:02d}_assistant.wav")
            streaming_pipeline.output_path = output_wav
            stream_metrics = streaming_pipeline.execute_turn(llm_args, messages)
            reply_text = stream_metrics["assistant_reply"].strip()
            clean_reply = sanitize_text_for_tts(reply_text)
            llm_meta = stream_metrics.get("llm_meta", {})

            # Record telemetry events
            collector.record_event(EventName.LLM_REQUEST_START, stream_metrics["t_llm_start"])
            if stream_metrics.get("t_llm_first_token"):
                collector.record_event(EventName.LLM_FIRST_TOKEN, stream_metrics["t_llm_first_token"])
            collector.record_event(EventName.LLM_STREAM_END, stream_metrics["t_llm_stream_end"])
            collector.record_event(EventName.TTS_REQUEST_START, stream_metrics["t_tts_request_start"])
            collector.record_event(EventName.TTS_FIRST_CHUNK, stream_metrics["t_tts_first_chunk"])
            collector.record_event(EventName.TTS_SYNTH_END, stream_metrics["t_tts_synth_end"])
            collector.record_event(EventName.PLAYBACK_ONSET, stream_metrics["t_playback_onset"])
            collector.record_event(EventName.PLAYBACK_FINISHED, stream_metrics["t_playback_finished"])

            collector.set_metadata("pipeline_mode", "streaming_pipelined")
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
            collector.set_metadata("tts_audio_duration_sec", stream_metrics.get("audio_duration_sec"))
            collector.set_metadata("chunks_synthesized", stream_metrics.get("chunks_synthesized"))
            collector.set_metadata("chunks_played", stream_metrics.get("chunks_played"))

            t_first_audio = stream_metrics.get("t_playback_onset")
            t_last_speech = t_ref_start + vad_meta["t_last_speech_sec"]
            total_latency = (t_first_audio - t_last_speech) * 1000.0 if t_first_audio else 0.0

            llm_ttft = (stream_metrics["t_llm_first_token"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_first_token") and stream_metrics.get("t_llm_start")) else 0.0
            llm_total = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_llm_start")) else 0.0
            tts_ttfa = stream_metrics.get("ttfa_ms", 0.0) or 0.0
            overlap_ms = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_playback_onset"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_playback_onset")) else 0.0
            endpoint_delay = vad_meta["endpoint_delay_ms"]

            print(f"  Streaming: TTFT: {llm_ttft:.1f}ms | TTFA: {tts_ttfa:.1f}ms | Chunks: {stream_metrics['chunks_played']} | Audio: {stream_metrics['audio_duration_sec']:.2f}s")

        else:
            t_llm_start = time.perf_counter()
            collector.record_event(EventName.LLM_REQUEST_START, t_llm_start)

            try:
                llm_result = stream_chat(llm_args, messages, return_metadata=True)
                if isinstance(llm_result, tuple):
                    reply_text, llm_meta = llm_result
                else:
                    reply_text, llm_meta = llm_result, {}
                reply_text = reply_text.strip()
            except Exception as err:
                print(f"  [LLM Error] {err}")
                reply_text = ""
                llm_meta = {}

            t_llm_end = time.perf_counter()
            collector.record_event(EventName.LLM_STREAM_END, t_llm_end)
            if llm_meta.get("t_first_token"):
                collector.record_event(EventName.LLM_FIRST_TOKEN, llm_meta["t_first_token"])
            collector.set_metadata("pipeline_mode", "sequential_baseline")
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
            print(f"  LLM: \"{reply_text}\" (TTFT: {llm_meta.get('ttft_ms', 0):.1f} ms | Total: {llm_meta.get('total_ms', 0):.1f} ms)")

            # Stage 4: Piper TTS
            clean_reply = sanitize_text_for_tts(reply_text)
            t_tts_start = time.perf_counter()
            collector.record_event(EventName.TTS_REQUEST_START, t_tts_start)

            tts_metrics = synthesize_and_play(
                voice=voice,
                text=clean_reply,
                output_path=Path(f"recordings/derived/benchmark_turn_{item_id:02d}_assistant.wav"),
                play_audio=play_audio,
            )

            t_tts_end = time.perf_counter()
            collector.record_event(EventName.TTS_SYNTH_END, t_tts_end)
            if tts_metrics:
                collector.record_event(EventName.TTS_FIRST_CHUNK, tts_metrics.get("t_first_chunk"))
                collector.record_event(EventName.PLAYBACK_ONSET, tts_metrics.get("t_play_start") or (t_tts_start + 0.050))
                collector.record_event(EventName.PLAYBACK_FINISHED, tts_metrics.get("t_play_end") or (t_tts_end + tts_metrics.get("audio_duration_sec", 1.0)))
                collector.set_metadata("tts_audio_duration_sec", tts_metrics.get("audio_duration_sec"))
                collector.set_metadata("tts_rtf", tts_metrics.get("rtf"))
                print(f"  TTS: TTFA {tts_metrics.get('ttfa_ms', 0):.1f} ms | Synth: {tts_metrics.get('total_synth_ms', 0):.1f} ms | RTF: {tts_metrics.get('rtf', 0):.3f}")

        # Update dialogue history
        history.extend([
            {"role": "user", "content": transcript or expected_text},
            {"role": "assistant", "content": clean_reply},
        ])
        history = history[-6:]  # Bounded 3 turns

        # Finalize turn
        collector.set_transcripts(transcript, clean_reply)
        record = collector.finish(include_transcripts=True)
        durations = record.durations_ms

        endpoint_delay = durations.get("endpointing_delay_ms", 0.0)
        stt_latency = durations.get("stt_latency_ms", 0.0)
        llm_ttft = durations.get("llm_ttft_ms", 0.0)
        llm_total = durations.get("llm_total_ms", 0.0)
        tts_ttfa = durations.get("tts_ttfa_ms", 0.0)

        if stream_tts:
            total_latency = durations.get(
                "total_time_to_audible_speech_ms",
                endpoint_delay + stt_latency + llm_ttft + tts_ttfa,
            )
            overlap_ms = llm_total - (total_latency - endpoint_delay - stt_latency)
            print(f"  >> Turn [{item_id:02d}] Latency: Endpoint: {endpoint_delay:.1f}ms | STT: {stt_latency:.1f}ms | LLM TTFT: {llm_ttft:.1f}ms | TTS TTFA: {tts_ttfa:.1f}ms | TOTAL: {total_latency:.1f}ms ({total_latency/1000.0:.2f}s)")
            if overlap_ms > 0:
                print(f"     [Overlap Advantage: Speech started {overlap_ms:.1f}ms before LLM finished]")
        else:
            total_latency = endpoint_delay + stt_latency + llm_total + tts_ttfa
            print(f"  >> Turn [{item_id:02d}] Latency: Endpoint: {endpoint_delay:.1f}ms | STT: {stt_latency:.1f}ms | LLM: {llm_total:.1f}ms | TTS: {tts_ttfa:.1f}ms | TOTAL: {total_latency:.1f}ms ({total_latency/1000.0:.2f}s)")

        results.append({
            "id": item_id,
            "name": name,
            "category": category,
            "prompt": expected_text,
            "transcript": transcript,
            "reply": clean_reply,
            "endpoint_delay_ms": endpoint_delay,
            "stt_ms": stt_latency,
            "llm_ttft_ms": llm_ttft,
            "llm_total_ms": llm_total,
            "tts_ttfa_ms": tts_ttfa,
            "total_ms": total_latency,
            "truncated_early": vad_meta["truncated_early"],
            "cold_start": (item_id == 1),
        })

    # -----------------------------------------------------------------
    # Statistical Analysis and Summary Report
    # -----------------------------------------------------------------
    print_benchmark_report(results, stream_tts=stream_tts)


def print_benchmark_report(results: list[dict[str, Any]], stream_tts: bool = False) -> None:
    """Print the formatted statistical summary table for either baseline or streaming benchmark."""
    title = (
        "OPTIMIZED STREAMING BENCHMARK REPORT (Stage 11)"
        if stream_tts
        else "BASELINE SEQUENTIAL BENCHMARK REPORT (Stage 9)"
    )
    print(f"\n\n{'='*30} {title} {'='*30}")
    print(f"{'ID':2s} | {'Category':20s} | {'Endpoint':8s} | {'STT':7s} | {'LLM TTFT':8s} | {'LLM Tot':8s} | {'TTS TTFA':8s} | {'Total (s)':9s} | {'Status':8s}")
    print("-" * 105)

    for r in results:
        status = "TRUNCATED" if r["truncated_early"] else ("COLD" if r["cold_start"] else "OK")
        print(
            f"{r['id']:2d} | "
            f"{r['category'][:20]:20s} | "
            f"{r['endpoint_delay_ms']:7.1f}m | "
            f"{r['stt_ms']:6.1f}m | "
            f"{r['llm_ttft_ms']:7.1f}m | "
            f"{r['llm_total_ms']:7.1f}m | "
            f"{r['tts_ttfa_ms']:7.1f}m | "
            f"{(r['total_ms']/1000.0):7.2f} s | "
            f"{status:8s}"
        )

    # Separate Cold Start (Turn 1) from Warm Turns (Turns 2-20)
    warm_turns = [r for r in results if not r["cold_start"]]

    def stats(key: str) -> tuple[float, float, float, float, float]:
        vals = [r[key] for r in warm_turns]
        if not vals:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        s_vals = sorted(vals)
        mean_v = sum(vals) / len(vals)
        med_v = s_vals[len(s_vals) // 2]
        p95_v = nearest_rank_p95(vals)
        return min(vals), med_v, mean_v, max(vals), p95_v

    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY (Warm Turns N=19, Cold Turn Separated)")
    print("=" * 80)

    cold_turn = results[0]
    print(f"Cold Start (Turn 1): Total Latency = {cold_turn['total_ms']:.1f} ms ({cold_turn['total_ms']/1000.0:.2f} s)")
    print(f"  Endpoint: {cold_turn['endpoint_delay_ms']:.1f}ms | STT: {cold_turn['stt_ms']:.1f}ms | LLM: {cold_turn['llm_total_ms']:.1f}ms | TTS: {cold_turn['tts_ttfa_ms']:.1f}ms")

    metrics = [
        ("Endpointing Delay", "endpoint_delay_ms"),
        ("Speech-to-Text (STT)", "stt_ms"),
        ("LLM Time to First Token", "llm_ttft_ms"),
        ("LLM Total Stream", "llm_total_ms"),
        ("TTS Time to First Audio", "tts_ttfa_ms"),
        ("TOTAL TIME TO AUDIBLE SPEECH", "total_ms"),
    ]

    print("\nMetric                       |    Min   |  Median  |   Mean   |    Max   |    p95   |")
    print("-" * 75)
    for label, key in metrics:
        mn, med, avg, mx, p95 = stats(key)
        unit = "s" if "TOTAL" in label else "ms"
        if unit == "s":
            print(f"{label:28s} | {mn/1000.0:6.2f}s | {med/1000.0:6.2f}s | {avg/1000.0:6.2f}s | {mx/1000.0:6.2f}s | {p95/1000.0:6.2f}s |")
        else:
            print(f"{label:28s} | {mn:6.1f}ms | {med:6.1f}ms | {avg:6.1f}ms | {mx:6.1f}ms | {p95:6.1f}ms |")

    # Component Bottleneck Contribution
    _, med_endpoint, _, _, _ = stats("endpoint_delay_ms")
    _, med_stt, _, _, _ = stats("stt_ms")
    _, med_llm, _, _, _ = stats("llm_total_ms")
    _, med_tts, _, _, _ = stats("tts_ttfa_ms")
    _, med_total, _, _, _ = stats("total_ms")

    if stream_tts:
        med_engine = max(0.0, med_total - med_endpoint - med_stt)
        print("\n" + "=" * 80)
        print("MEDIAN CRITICAL PATH CONTRIBUTIONS (Streaming Pipelined)")
        print("=" * 80)
        print(f"1. Endpointing Silence Delay: {med_endpoint:6.1f} ms  ({(med_endpoint/med_total)*100:4.1f}%)")
        print(f"2. Speech-to-Text (Whisper):  {med_stt:6.1f} ms  ({(med_stt/med_total)*100:4.1f}%)")
        print(f"3. First Audio Engine:        {med_engine:6.1f} ms  ({(med_engine/med_total)*100:4.1f}%) [LLM Sentence 1 + TTS TTFA]")
        print("-" * 40)
        print(f"Pipelined Median Latency:     {med_total:6.1f} ms  (100.0%)")

        bottleneck_map = {
            "Endpointing Silence": med_endpoint,
            "Speech-to-Text": med_stt,
            "First Audio Engine": med_engine,
        }
        primary_bottleneck = max(bottleneck_map, key=lambda k: bottleneck_map[k])
        print(f"\nPRIMARY LATENCY BOTTLENECK: >>> {primary_bottleneck.upper()} <<<")
        print("=" * 80 + "\n")
    else:
        med_total_sum = med_endpoint + med_stt + med_llm + med_tts
        print("\n" + "=" * 80)
        print("MEDIAN CRITICAL PATH CONTRIBUTIONS (Sequential Baseline)")
        print("=" * 80)
        print(f"1. Endpointing Delay: {med_endpoint:6.1f} ms  ({(med_endpoint/med_total_sum)*100:4.1f}%)")
        print(f"2. Speech-to-Text:    {med_stt:6.1f} ms  ({(med_stt/med_total_sum)*100:4.1f}%)")
        print(f"3. LLM Response:      {med_llm:6.1f} ms  ({(med_llm/med_total_sum)*100:4.1f}%)")
        print(f"4. TTS TTFA:          {med_tts:6.1f} ms  ({(med_tts/med_total_sum)*100:4.1f}%)")
        print("-" * 40)
        print(f"Sequential Total:     {med_total_sum:6.1f} ms  (100.0%)")

        bottleneck_map = {
            "Endpointing Silence": med_endpoint,
            "Speech-to-Text": med_stt,
            "Language Model Generation": med_llm,
            "Text-to-Speech TTFA": med_tts,
        }
        primary_bottleneck = max(bottleneck_map, key=lambda k: bottleneck_map[k])
        print(f"\nPRIMARY LATENCY BOTTLENECK: >>> {primary_bottleneck.upper()} <<<")
        print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoiceAgent 20-interaction benchmark.")
    parser.add_argument("--manifest", type=Path, default=BENCHMARK_PROMPTS_PATH)
    parser.add_argument("--audio-dir", type=Path, default=BENCHMARK_AUDIO_DIR)
    parser.add_argument(
        "--stream-tts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable streaming sentence-chunked TTS pipelining (default: True). Pass --no-stream-tts for baseline sequential mode.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="destination path for JSONL telemetry (default: logs/benchmark_optimized.jsonl when streaming, logs/benchmark_baseline.jsonl when baseline)",
    )
    parser.add_argument("--play-audio", action="store_true", help="audibly play TTS responses")
    parser.add_argument("--silence-ms", type=float, default=800.0, help="silence threshold in ms (default: 800 ms)")
    parser.add_argument("--piper-model", type=Path, default=DEFAULT_PIPER_MODEL, help="Piper ONNX voice for agent replies")
    args = parser.parse_args()

    if args.log is not None:
        target_log = args.log
    else:
        target_log = BENCHMARK_OPTIMIZED_LOG_PATH if args.stream_tts else BENCHMARK_LOG_PATH

    run_benchmark(
        manifest_path=args.manifest,
        audio_dir=args.audio_dir,
        log_path=target_log,
        play_audio=args.play_audio,
        silence_threshold_ms=args.silence_ms,
        stream_tts=args.stream_tts,
        piper_model=args.piper_model,
    )


if __name__ == "__main__":
    main()
