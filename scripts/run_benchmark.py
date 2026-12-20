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
from analyze_waveform_timing import analyze_acoustic_speech_end
from detect_speech import (
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE,
    SileroVAD,
)
from latency_logger import EventName, LatencyLogger, TurnCollector
from streaming_pipeline import StreamingPipeline
from benchmark_fixtures import FixtureError, digest, fixture_names, inspect_inputs, voice_identity
from piper_loader import PiperModelError, load_piper_voice
from synthesize_speech import (
    DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL,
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
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16")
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
    """Stream audio frames through Silero VAD on a simulated frame clock."""
    pre_roll_frames = max(1, int(pre_roll_ms / 32.0))
    silence_frames_needed = max(1, int(np.ceil(silence_threshold_ms / 32.0)))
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

    samples = np.pad(samples, (0, -len(samples) % FRAME_SIZE))
    n_chunks = len(samples) // FRAME_SIZE

    for i in range(n_chunks):
        chunk = samples[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
        t_now = (i + 1) * (FRAME_SIZE / SAMPLE_RATE)
        prob = vad.step(chunk)

        if state == "LISTENING":
            pre_roll_buffer.append(chunk)
            if prob >= threshold:
                state = "IN_SPEECH"
                turn_start_time_sec = t_now - FRAME_SIZE / SAMPLE_RATE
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
                        "truncated_early": endpoint_decision_time_sec < analyze_acoustic_speech_end(samples)["ground_truth_speech_end_sec"],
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

    names = fixture_names(prompts)
    fixtures = inspect_inputs(audio_dir, manifest_path, names)
    print(f"Input voice: {fixtures['input_voice']['model']}")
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
    print(f"Reply voice: {piper_model.name}")
    voice = load_piper_voice(piper_model)
    reply_voice = voice_identity(piper_model)
    vad = SileroVAD(DEFAULT_VAD_MODEL)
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

    for item, filename in zip(prompts, names, strict=True):
        item_id = item["id"]
        name = item["name"]
        category = item["category"]
        expected_text = item["prompt_text"]
        reset_history = item.get("reset_history_before", True)

        if reset_history:
            history.clear()

        audio_file = audio_dir / filename
        if digest(audio_file) != fixtures["files"][filename]:
            raise FixtureError(f"Changed input for prompt {item_id}")
        raw_samples, sr = load_pcm16_wav(audio_file)
        if sr != SAMPLE_RATE:
            raise ValueError("Expected 16 kHz audio")
        collector = logger.new_turn(item_id)
        collector.set_metadata("input_voice", fixtures["input_voice"])
        collector.set_metadata("input_sha256", fixtures["files"][filename])
        collector.set_metadata("manifest_sha256", fixtures["manifest_sha256"])
        collector.set_metadata("reply_voice", reply_voice)
        collector.set_metadata("category", category)
        collector.set_metadata("replay_endpoint", True)
        collector.set_metadata("silence_ms", silence_threshold_ms)
        collector.set_metadata("play_audio", play_audio)
        collector.set_metadata("expected_prompt", expected_text)

        print(f"\n--- Interaction [{item_id:02d}/20]: {name} ({category}) ---")
        print(f"Prompt: \"{expected_text}\"")

        # -----------------------------------------------------------------
        # Stage 1: VAD & Endpointing
        # -----------------------------------------------------------------
        captured_audio, vad_meta = simulate_vad_stream(
            vad,
            raw_samples,
            silence_threshold_ms=silence_threshold_ms,
        )

        if not captured_audio.size or vad_meta["endpoint_delay_ms"] + .01 < silence_threshold_ms:
            raise ValueError(f"No complete endpoint for prompt {item_id}")

        # Map simulated VAD timing realistically relative to STT start
        endpoint_delay_sec = vad_meta["endpoint_delay_ms"] / 1000.0
        t_endpoint = time.perf_counter()
        t_last_speech = t_endpoint - endpoint_delay_sec
        t_speech_start = t_endpoint - (vad_meta["t_decision_sec"] - vad_meta["t_speech_start_sec"])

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
        transcript, stt_latency_ms, stt_engine = transcribe(captured_audio, speech_confirmed=True)
        t_stt_end = time.perf_counter()

        collector.record_event(EventName.STT_END, t_stt_end)
        collector.set_metadata("stt_engine", stt_engine)
        print(f"  STT ({stt_engine}): \"{transcript}\" ({stt_latency_ms:.1f} ms)")

        # -----------------------------------------------------------------
        # Stage 3: Ollama Qwen LLM
        # -----------------------------------------------------------------
        if not transcript.strip():
            collector.set_metadata("error", "empty_transcript")
            collector.finish()
            raise RuntimeError(f"Empty transcription on prompt {item_id}")
        messages = [*history, {"role": "user", "content": transcript}]

        if stream_tts and streaming_pipeline is not None:
            output_wav = Path(f"recordings/derived/benchmark_turn_{item_id:02d}_assistant.wav")
            streaming_pipeline.output_path = output_wav
            stream_metrics = streaming_pipeline.execute_turn(llm_args, messages)
            reply_text = stream_metrics["assistant_reply"].strip()
            clean_reply = sanitize_text_for_tts(reply_text)
            llm_meta = stream_metrics.get("llm_meta", {})

            # Record telemetry events
            collector.record_stream_timing(stream_metrics)

            collector.set_metadata("pipeline_mode", "streaming_pipelined")
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
            collector.set_metadata("tts_audio_duration_sec", stream_metrics.get("audio_duration_sec"))
            collector.set_metadata("chunks_synthesized", stream_metrics.get("chunks_synthesized"))
            collector.set_metadata("chunks_played", stream_metrics.get("chunks_played"))

            llm_ttft = llm_meta["ttft_ms"]
            tts_ttfa = stream_metrics["ttfa_ms"]
            print(f"  Streaming: TTFT: {llm_ttft:.1f}ms | TTFA: {tts_ttfa:.1f}ms | Chunks: {stream_metrics['chunks_played']} | Audio: {stream_metrics['audio_duration_sec']:.2f}s")

        else:
            t_llm_start = time.perf_counter()
            collector.record_event(EventName.LLM_REQUEST_START, t_llm_start)

            reply_text, llm_meta = stream_chat(llm_args, messages, return_metadata=True)
            reply_text = reply_text.strip()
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

            if not tts_metrics:
                raise RuntimeError("Missing synthesis output")
            collector.record_event(EventName.TTS_SYNTH_END, tts_metrics["t_synth_end"])
            collector.record_event(EventName.TTS_FIRST_CHUNK, tts_metrics["t_first_chunk"])
            if play_audio:
                collector.set_metadata("playback_basis", "playback_request")
                collector.record_event(EventName.PLAYBACK_ONSET, tts_metrics["t_play_start"])
                collector.record_event(EventName.PLAYBACK_FINISHED, tts_metrics["t_play_end"])
            else:
                collector.set_metadata("playback_basis", "synthesis_complete")
                collector.record_event(EventName.PLAYBACK_ONSET, tts_metrics["t_synth_end"])
            collector.set_metadata("tts_audio_duration_sec", tts_metrics.get("audio_duration_sec"))
            collector.set_metadata("tts_rtf", tts_metrics.get("rtf"))
            print(f"  TTS: TTFA {tts_metrics.get('ttfa_ms', 0):.1f} ms | Synth: {tts_metrics.get('total_synth_ms', 0):.1f} ms | RTF: {tts_metrics.get('rtf', 0):.3f}")
        # Update dialogue history
        history.extend([
            {"role": "user", "content": transcript},
            {"role": "assistant", "content": clean_reply},
        ])
        history = history[-6:]  # Bounded 3 turns

        # Finalize turn
        collector.set_transcripts(transcript, clean_reply)
        record = collector.finish(include_transcripts=True)
        durations = record.durations_ms

        endpoint_delay = durations["endpointing_delay_ms"]
        stt_latency = durations["stt_latency_ms"]
        llm_ttft = durations["llm_ttft_ms"]
        llm_total = durations["llm_total_ms"]
        tts_ttfa = durations["tts_ttfa_ms"]
        total_latency = durations["total_time_to_audible_speech_ms"]
        print(f"  Turn {item_id} estimated output readiness: {total_latency:.1f} ms")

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
        status = "TRUNCATED" if r["truncated_early"] else ("FIRST" if r["cold_start"] else "OK")
        print(
            f"{r['id']:2d} | "
            f"{r['category'][:20]:20s} | "
            f"{r['endpoint_delay_ms']:7.1f}ms | "
            f"{r['stt_ms']:6.1f}ms | "
            f"{r['llm_ttft_ms']:7.1f}ms | "
            f"{r['llm_total_ms']:7.1f}ms | "
            f"{r['tts_ttfa_ms']:7.1f}ms | "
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
        med_v = float(np.median(s_vals))
        p95_v = nearest_rank_p95(vals)
        return min(vals), med_v, mean_v, max(vals), p95_v

    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY (First turn separated)")
    print("=" * 80)

    cold_turn = results[0]
    print(f"First turn: estimated latency = {cold_turn['total_ms']:.1f} ms ({cold_turn['total_ms']/1000.0:.2f} s)")
    print(f"  Endpoint: {cold_turn['endpoint_delay_ms']:.1f}ms | STT: {cold_turn['stt_ms']:.1f}ms | LLM: {cold_turn['llm_total_ms']:.1f}ms | TTS: {cold_turn['tts_ttfa_ms']:.1f}ms")

    if not warm_turns:
        print("No subsequent turns to summarize.")
        return
    metrics = [
        ("Endpointing Delay", "endpoint_delay_ms"),
        ("Speech-to-Text (STT)", "stt_ms"),
        ("LLM Time to First Token", "llm_ttft_ms"),
        ("LLM Total Stream", "llm_total_ms"),
        ("TTS Time to First Audio", "tts_ttfa_ms"),
        ("TOTAL TO OUTPUT READINESS", "total_ms"),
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
    try:
        main()
    except (PiperModelError, FixtureError) as exc:
        raise SystemExit(str(exc)) from None
