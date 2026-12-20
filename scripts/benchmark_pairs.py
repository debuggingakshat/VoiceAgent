# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Alternate warm sequential and phrase-streamed replies on identical WAVs."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from analyze_waveform_timing import analyze_acoustic_speech_end
from audio_backend import StandardSoundDeviceBackend
from benchmark_fixtures import digest, fixture_names, inspect_inputs, voice_identity
from chat_with_ollama import DEFAULT_ENDPOINT, DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, stream_chat, warm_ollama_model
from detect_speech import DEFAULT_VAD_MODEL, SAMPLE_RATE, SileroVAD
from piper_loader import load_piper_voice
from run_benchmark import BENCHMARK_AUDIO_DIR, BENCHMARK_PROMPTS_PATH, load_pcm16_wav, simulate_vad_stream
from streaming_pipeline import StreamingPipeline
from synthesize_speech import DEFAULT_MODEL_PATH, sanitize_text_for_tts
from transcribe_audio import get_default_server_manager, transcribe


class MutedOutput(StandardSoundDeviceBackend):
    """Observe the first above-threshold sample before silencing this stream only."""

    onset: float | None = None
    underflow = False

    def _render(self, out: np.ndarray, frames: int, timing: Any, status: Any) -> None:
        now = time.perf_counter()
        try:
            super()._render(out, frames, timing, status)
            if status.output_underflow:
                self.underflow = True
            if self.onset is None:
                hits = np.flatnonzero(np.abs(out[:, 0]) >= 0.005)
                if hits.size:
                    self.onset = now + float(hits[0]) / self.sample_rate
        finally:
            out.fill(0)


def measure(voice, pipeline, backend, vad, samples, history, streaming, silence_ms):
    captured, meta = simulate_vad_stream(vad, samples, silence_threshold_ms=silence_ms)
    boundary = analyze_acoustic_speech_end(samples)["ground_truth_speech_end_sec"]
    endpoint = 1000 * (meta["t_decision_sec"] - boundary)
    if not len(captured) or meta["endpoint_delay_ms"] + .01 < silence_ms:
        raise ValueError("No complete endpoint")
    # Extra endpoint waiting time should not change the decoder's silence context.
    trailing = round(max(0, meta["endpoint_delay_ms"] - 800) * SAMPLE_RATE / 1000)
    if trailing:
        captured = captured[:-trailing]
    backend.onset = None
    backend.underflow = False
    start = time.perf_counter()
    text, _, engine = transcribe(captured, allow_cli_fallback=False, autostart_server=False, speech_confirmed=True)
    stt_ms = 1000 * (time.perf_counter() - start)
    if not text.strip():
        raise ValueError("Empty transcription")
    messages = [*history, {"role": "user", "content": text}]
    args = argparse.Namespace(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, system=DEFAULT_SYSTEM_PROMPT,
                              keep_alive="10m", timeout=30, verbose=False, benchmark_options={"temperature": 0, "seed": 42})
    if streaming:
        m = pipeline.execute_turn(args, messages, audio_backend=backend, keep_backend_open=True, enable_barge_in=False)
        if m["stream_stalled"] or m["loop_detected"] or m["playback_state"] != "COMPLETED":
            raise RuntimeError("Incomplete generation or playback")
        reply, llm = m["assistant_reply"], m["llm_meta"]
        synth_start, first = m["t_tts_request_start"], m["t_tts_first_chunk"]
    else:
        reply, llm = stream_chat(args, messages, return_metadata=True, verbose=False)
        synth_start = time.perf_counter()
        pieces = []
        first = None
        for chunk in voice.synthesize(sanitize_text_for_tts(reply)):
            pieces.append(chunk.audio_float_array)
            if first is None:
                first = time.perf_counter()
        if not pieces or not backend.write_speaker(np.concatenate(pieces), voice.config.sample_rate):
            raise RuntimeError("No synthesized output")
        deadline = time.perf_counter() + 60
        while backend.playback_queued():
            if time.perf_counter() > deadline:
                raise TimeoutError("Output did not drain")
            time.sleep(.01)
    if backend.onset is None or backend.underflow or first is None or not reply.strip():
        raise RuntimeError("Missing signal or output underflow")
    if llm.get("ttft_ms") is None or llm.get("total_ms") is None:
        raise RuntimeError("Missing generation timing")
    history.extend([messages[-1], {"role": "assistant", "content": reply.strip()}])
    del history[:-6]
    return dict(transcript=text, reply=reply, engine=engine, endpoint_ms=endpoint, vad_silence_ms=meta["endpoint_delay_ms"],
                early_cutoff=endpoint < 0, stt_ms=stt_ms, ttft_ms=llm["ttft_ms"], llm_ms=llm["total_ms"],
                output_tokens=llm["output_tokens"], cached_tokens=llm["cached_prompt_tokens"],
                load_ms=llm["load_duration_ms"], ttfa_ms=(first-synth_start)*1000,
                generation_before_tts_ms=(synth_start-start)*1000-stt_ms,
                output_delay_ms=(backend.onset-first)*1000,
                estimated_onset_ms=endpoint+(backend.onset-start)*1000)


def prepare_services():
    """Check each local service before reserving the output log."""
    if not get_default_server_manager().ensure_running(timeout_sec=15.0):
        raise RuntimeError("Whisper startup failed. Check whisper-server, base.en and port 8080.")
    status = warm_ollama_model()
    if not status.reachable or status.error:
        raise RuntimeError(f"Ollama warm-up failed for {DEFAULT_MODEL}. {status.error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, default=BENCHMARK_AUDIO_DIR)
    parser.add_argument("--silence-ms", type=int, default=800)
    args = parser.parse_args()
    if args.silence_ms <= 0 or args.silence_ms % 32:
        parser.error("Use a positive multiple of 32 ms")
    prompts = json.loads(BENCHMARK_PROMPTS_PATH.read_text())
    names = fixture_names(prompts)
    fixtures = inspect_inputs(args.audio_dir, BENCHMARK_PROMPTS_PATH, names)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if len(prompts) != len({p["id"] for p in prompts}):
        raise ValueError("Duplicate prompt ID")
    if args.log.exists():
        parser.error("Log already exists. Choose a new --log path.")
    voice = load_piper_voice(DEFAULT_MODEL_PATH)
    vad = SileroVAD(DEFAULT_VAD_MODEL)
    prepare_services()
    pipeline = StreamingPipeline(voice, play_audio=True)
    identity = voice_identity(DEFAULT_MODEL_PATH)
    with args.log.open("x") as log:
        histories = [[], []]
        with MutedOutput(sample_rate=16000) as output:
            for index, filename in enumerate([names[0], *names]):
                path = args.audio_dir / filename
                if digest(path) != fixtures["files"][filename]:
                    raise ValueError("Changed input")
                samples, rate = load_pcm16_wav(path)
                if rate != SAMPLE_RATE:
                    raise ValueError("Expected 16 kHz")
                item = prompts[max(0, index-1)]
                if index <= 1 or item.get("reset_history_before", True):
                    histories = [[], []]
                for order, mode in enumerate((0, 1) if index % 2 else (1, 0)):
                    row = dict(silence_ms=args.silence_ms, id=item["id"], warmup=index == 0, order=order+1, streaming=bool(mode),
                               input_sha256=fixtures["files"][filename], input_voice=fixtures["input_voice"],
                               manifest_sha256=fixtures["manifest_sha256"], reply_voice=identity, model=DEFAULT_MODEL)
                    try:
                        row.update(measure(voice, pipeline, output, vad, samples, histories[mode], bool(mode), args.silence_ms))
                    except Exception as exc:
                        row["error"] = str(exc)
                        output.clear_playback(0)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print("PAIR", index, mode, row.get("estimated_onset_ms"), row.get("error"), flush=True)


if __name__ == "__main__":
    main()
