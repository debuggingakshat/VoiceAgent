# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""VoiceAgent Baseline Conversational Coordinator (Sequential Pipeline).

Connects: Microphone -> Silero VAD -> Whisper STT -> Ollama Qwen -> Piper TTS -> Playback.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import select
import sys
import threading
import time
from typing import Any, Literal, TextIO
from urllib.parse import urlparse

# Ensure scripts directory is in sys.path so sibling imports resolve cleanly
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import sounddevice as sd

from chat_with_ollama import (
    DEFAULT_ENDPOINT as DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TOOLS_SYSTEM_SUFFIX,
    stream_chat,
    stream_chat_with_tools,
    warm_ollama_model,
)
from detect_speech import (
    DEFAULT_CALIBRATION_MS,
    DEFAULT_VAD_MODEL,
    FRAME_SIZE,
    SAMPLE_RATE,
    AmbientNoiseProfile,
    SileroVAD,
    calibrate_ambient_noise,
    listen_and_endpoint,
)
from builtin_tools import (
    TimerManager,
    create_builtin_tool_registry,
    synthesize_timer_expiry_chime,
)
from latency_logger import EventName, LatencyLogger
from local_tools import ToolRegistry
from conversational_resumption import ResumptionEngine
from disfluency_repair import (
    MODE_HYBRID,
    MODE_NORMALIZE,
    MODE_STEERING,
    DisfluencyParser,
)
from streaming_pipeline import (
    StreamingPipeline,
    make_tool_indicator_callbacks,
    synthesize_tool_indicator_chime,
)
from streaming_stt import StreamingSTT
from text_chunker import is_stall_phrase
from turn_predictor import TurnPredictor
from audio_dsp import resample_to_16k
from piper_loader import PiperModelError, load_piper_voice, speech_text
from synthesize_speech import (
    DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL,
    sanitize_text_for_tts,
    synthesize_and_play,
)
from audio_backend import AudioBackend, active_audio_session, get_audio_backend, playback_blocks, queue_limit
from backchannel_detector import BackchannelDetector
from transcribe_audio import transcribe
from transcribe_file import (
    DEFAULT_CHUNK_TIMEOUT_SEC,
    DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    run_file_transcription_session,
)
from audio_ingest import AudioIngestionError
from transcript_rag import (
    DEFAULT_INDEX_DB,
    RecordingSummary,
    TranscriptIndexStore,
    TranscriptRetriever,
    build_rag_turn_prompt,
    prompt_and_index_transcript,
    resolve_kb_target,
)


def strip_interruption_markers(text: str) -> str:
    """Remove UI interruption markers (`— [interrupted]`) before saving turns into LLM history."""
    cleaned = re.sub(
        r"\s*—?\s*\[interrupted(?:\s+before\s+speaking)?\]\s*",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).rstrip("— ").strip()


_CANCEL_CONFIRM_PHRASES = (
    "never mind",
    "nevermind",
    "do not",
    "forget it",
    "wait no",
    "abort",
    "cancel",
    "decline",
    "deny",
    "don't",
    "dont",
    "nah",
    "nope",
    "no",
    "skip",
    "stop",
)

_APPROVE_CONFIRM_PHRASES = (
    "go ahead",
    "yes go ahead",
    "yes please",
    "yes please do",
    "yes do it",
    "yes confirm",
    "yes proceed",
    "please do",
    "do it",
    "affirmative",
    "confirmed",
    "confirm",
    "approve",
    "proceed",
    "yeah",
    "yep",
    "yup",
    "yes",
    "sure",
    "okay",
    "ok",
)


def format_confirmation_prompt(tool_name: str, arguments: dict[str, Any]) -> str:
    """Build a concise spoken yes/no confirmation question for a `SIDE_EFFECT` action."""
    if tool_name == "open_macos_app":
        app = str(arguments.get("app_name") or "that application").strip()
        return f"Should I open {app}? Say yes to confirm, or no to cancel."
    if tool_name == "open_web_url":
        raw_url = str(arguments.get("url") or "").strip()
        host = urlparse(raw_url).netloc or "that website"
        return f"Should I open {host} in your browser? Say yes to confirm, or no to cancel."
    if tool_name == "add_macos_reminder":
        title = str(arguments.get("title") or "that item").strip()
        return f"Should I add this reminder: {title}? Say yes to confirm, or no to cancel."
    readable = tool_name.replace("_", " ").strip()
    return f"Action {readable} requires confirmation. Say yes to confirm, or no to cancel."


def parse_confirmation_intent(transcript: str) -> Literal["confirm", "cancel", "unclear"]:
    """Classify a spoken response into explicit 'confirm', 'cancel', or fail-safe 'unclear'."""
    norm = " ".join(re.findall(r"[a-z0-9']+", transcript.lower())).strip()
    if not norm:
        return "unclear"

    for phrase in _CANCEL_CONFIRM_PHRASES:
        if re.search(rf"(?<![a-z0-9']){re.escape(phrase)}(?![a-z0-9'])", norm):
            return "cancel"

    # Approval must be the entire reply. Quoted or qualified assent is ambiguous.
    if norm in _APPROVE_CONFIRM_PHRASES and not re.search(r"[^a-zA-Z\s,.!]", transcript):
        return "confirm"

    return "unclear"


_SESSION_NEGATION_RE = re.compile(
    r"\b(?:don't|dont|do\s+not|didn't|didnt|did\s+not|won't|wont|will\s+not|"
    r"cannot|can't|cant|not|never|avoid|without|no\s+(?:exit|quit|goodbye|bye))\b"
)
_SESSION_QUESTION_RE = re.compile(
    r"\b(?:what|why|how|when|where|who|which|explain|define|describe|meaning|means|write)\b"
)
_SESSION_TOPIC_PHRASE_RE = re.compile(
    r"\b(?:exit\s+(?:code|status|ramp|sign|interview|wound|door|strategy)|"
    r"emergency\s+exit|quit\s+(?:smoking|job|jobs))\b"
)
_SESSION_FILLER_WORDS = frozenset(
    {
        "ok", "okay", "alright", "all", "right", "done", "well", "so",
        "um", "uh", "ah", "please", "thank", "thanks", "you", "now",
        "hey", "assistant", "agent", "session", "i", "im", "i'm",
        "we", "we're", "are", "just", "lets", "let's", "for", "good",
        "can", "will", "time", "to", "gotta", "got",
    }
)
_SESSION_EXIT_CORES = frozenset(
    {
        "exit",
        "quit",
        "goodbye",
        "bye",
        "bye bye",
        "good bye",
        "shut down",
        "shutdown",
        "stop listening",
        "end session",
        "end conversation",
        "close session",
        "see you",
        "see you later",
        "see ya",
    }
)
_SESSION_RESET_CORES = frozenset(
    {
        "reset",
        "reset conversation",
        "clear conversation",
        "reset history",
        "clear history",
        "start over",
        "new conversation",
    }
)


def classify_session_control_command(transcript: str) -> Literal["exit", "reset", "none"]:
    """Classify conversational session exit/reset commands while rejecting negations and questions."""
    norm = " ".join(re.findall(r"[a-z0-9']+", transcript.lower())).strip()
    if not norm:
        return "none"

    if (
        _SESSION_NEGATION_RE.search(norm)
        or _SESSION_QUESTION_RE.search(norm)
        or _SESSION_TOPIC_PHRASE_RE.search(norm)
    ):
        return "none"

    words = norm.split()
    core = " ".join(w for w in words if w not in _SESSION_FILLER_WORDS)
    if core in _SESSION_EXIT_CORES:
        return "exit"
    if core in _SESSION_RESET_CORES:
        return "reset"

    clauses = [c.strip() for c in re.split(r"[.!?,;—]+", transcript) if c.strip()]
    if clauses:
        last_words = re.findall(r"[a-z0-9']+", clauses[-1].lower())
        last_core = " ".join(w for w in last_words if w not in _SESSION_FILLER_WORDS)
        if last_core in _SESSION_EXIT_CORES:
            return "exit"
        if last_core in _SESSION_RESET_CORES and last_core != "reset":
            return "reset"

    return "none"


def print_turn_scorecard(
    turn_id: str,
    vad_delay_ms: float,
    is_fast_turn: bool,
    stt_latency_ms: float,
    stt_engine: str,
    ttft_ms: float,
    llm_model: str,
    ttfa_ms: float,
    total_time_ms: float | None,
    overlap_ms: float = 0.0,
    llm_total_ms: float = 0.0,
    is_streaming: bool = True,
    user_audio_sec: float = 0.0,
    user_frames: int = 0,
    assistant_audio_sec: float = 0.0,
    chunks_count: int = 0,
    llm_meta: dict[str, Any] | None = None,
    is_zero_llm: bool = False,
    disfluency_meta: dict[str, Any] | None = None,
    rag_meta: dict[str, Any] | None = None,
    playback_basis: str = "backend_acceptance",
    compact: bool = False,
) -> None:
    """Print turn metrics in the diagnostic views."""
    if compact:
        return
    vad_badge = "\033[1;96m⚡ [FAST 288ms PATH]\033[0m" if is_fast_turn else "\033[33m🛡️  [SAFE 800ms BUFFER]\033[0m"
    total_badge = "\033[1;92m🚀 [SUB-SECOND!]\033[0m" if total_time_ms is not None and total_time_ms < 1000.0 else "\033[1;96m✨ [OPTIMIZED]\033[0m"
    tts_desc = "phrase streaming onset" if is_streaming else "first chunk synthesis"

    meta = llm_meta or {}
    output_tokens = int(meta.get("output_tokens") or 0)
    prompt_tokens = int(meta.get("prompt_tokens") or 0)
    cached_tokens = int(meta.get("cached_prompt_tokens") or 0)
    load_ms = float(meta.get("load_duration_ms") or 0.0)
    prompt_eval_ms = float(meta.get("prompt_eval_duration_ms") or 0.0)
    eval_ms = float(meta.get("eval_duration_ms") or 0.0)

    # Throughput and caching
    tok_per_sec = (output_tokens / (eval_ms / 1000.0)) if eval_ms > 0 else 0.0
    cache_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0

    print(f"\n\033[1;36m┌──────────────────────── {turn_id} Latency Scorecard ────────────────────────┐\033[0m")
    print(f"│  1. Endpointing Silence Delay:   {vad_delay_ms:>7.1f} ms   {vad_badge}")
    print(f"│  2. Speech-to-Text (STT):        {stt_latency_ms:>7.1f} ms   \033[2m({stt_engine})\033[0m")
    if is_zero_llm:
        print(f"│  3. LLM First Token (TTFT):          0.0 ms   \033[1;92m⚡ [ZERO-LLM RESUMPTION BYPASS]\033[0m")
    else:
        print(f"│  3. LLM First Token (TTFT):      {ttft_ms:>7.1f} ms   \033[2m({llm_model})\033[0m")
    print(f"│  4. First Audio TTS (TTFA):      {ttfa_ms:>7.1f} ms   \033[2m({tts_desc})\033[0m")
    print(f"\033[1;36m├──────────────────────────────────────────────────────────────────────────┤\033[0m")
    if total_time_ms is None:
        print("│  Playback onset unavailable")
    else:
        label = "Simulated onset" if playback_basis == "simulated" else "Estimated playback onset"
        print(f"│  {label}: {total_time_ms:>7.1f} ms  {total_badge}")
    if is_zero_llm:
        print(f"│  \033[1;92m🚀 Zero-LLM Fast Path: Resuming saved text without an LLM request.\033[0m")
    elif overlap_ms > 0:
        print(f"│  \033[1;92m✨ Overlap Advantage: Speech began {overlap_ms:.1f} ms before LLM finished generating!\033[0m")

    # System & Model Telemetry Section
    print(f"\033[1;36m├──────────────────────────────────────────────────────────────────────────┤\033[0m")
    print(f"│  \033[1;35m📊 System & Model Telemetry:\033[0m")
    if is_zero_llm:
        print(f"│  • \033[1mFast Path:\033[0m 100% LLM bypass | Instant conversational overlap rewind")
    if disfluency_meta and disfluency_meta.get("is_disfluent"):
        rep = disfluency_meta.get("reparandum", "")
        rpr = disfluency_meta.get("repair", "")
        cat = disfluency_meta.get("pivot_category", "")
        lat_us = float(disfluency_meta.get("latency_ms", 0.0)) * 1000.0
        print(f"│  • \033[1;95mCognitive NLP:\033[0m Disfluency Repaired ({cat}) | Pruned '{rep}' -> '{rpr}' ({lat_us:.1f}µs)")
    tool_calls = meta.get("tool_calls_executed") or []
    if tool_calls:
        names = ", ".join(str(tc.get("tool") or tc.get("name") or "unknown") for tc in tool_calls)
        tool_ms = sum(float(tc.get("elapsed_ms", 0.0)) for tc in tool_calls)
        print(f"│  • \033[1;33mTools:\033[0m   {len(tool_calls)} call(s) ({names}) | exec: {tool_ms:.1f} ms")
    if rag_meta:
        rag_hits = int(rag_meta.get("hits", 0))
        rag_ms = float(rag_meta.get("latency_ms", 0.0))
        rag_mode = str(rag_meta.get("mode", "bm25"))
        cites = ", ".join(rag_meta.get("citations") or [])
        cite_str = f" {cites}" if cites else ""
        print(f"│  • \033[1;34mVoice RAG:\033[0m {rag_hits} excerpt(s){cite_str} ({rag_mode}, {rag_ms:.2f} ms)")
    if output_tokens > 0:
        speed_str = f"{tok_per_sec:.1f} tok/s" if tok_per_sec > 0 else "N/A"
        print(f"│  • \033[1mTokens:\033[0m  {output_tokens} output tokens ({speed_str}) | LLM gen: {llm_total_ms:.1f} ms (load: {load_ms:.1f} ms)")
    if prompt_tokens > 0:
        print(f"│  • \033[1mContext:\033[0m {cached_tokens} / {prompt_tokens} prompt tokens cached ({cache_pct:.1f}% cache hit rate)")
    if prompt_eval_ms > 0 or eval_ms > 0:
        print(f"│  • \033[1mEval:\033[0m    Prompt eval: {prompt_eval_ms:.1f} ms | Output eval: {eval_ms:.1f} ms")
    if user_audio_sec > 0 or assistant_audio_sec > 0:
        chunks_str = f" ({chunks_count} chunks)" if chunks_count > 0 else ""
        print(f"│  • \033[1mAudio:\033[0m   User: {user_audio_sec:.2f}s ({user_frames} frames) | Assistant: {assistant_audio_sec:.2f}s{chunks_str}")
    print(f"\033[1;36m└──────────────────────────────────────────────────────────────────────────┘\033[0m\n")


def print_compact_reply(metrics: dict[str, Any]) -> None:
    """Use playback accounting so cancellation does not reveal an unspoken tail."""
    text = strip_interruption_markers(metrics.get("spoken_reply") or "")
    if text and not metrics.get("pre_playback_collision"):
        print(f"Assistant  {text}")


class VoiceAgentCoordinator:
    """Manages the full sequential conversational loop and state machine."""

    compact: bool = False

    def __init__(
        self,
        vad_model_path: Path = DEFAULT_VAD_MODEL,
        piper_model_path: Path = DEFAULT_PIPER_MODEL,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
        silence_threshold_ms: float = 800.0,
        pre_roll_ms: float = 300.0,
        max_history_turns: int = 3,
        inject_delay_ms: float = 0.0,
        stream_tts: bool = True,
        stream_stt: bool = True,
        phrase_tts: bool = True,
        dynamic_turn_prediction: bool = True,
        listen_timeout_sec: float = 20.0,
        enable_barge_in: bool = True,
        interruption_watermark_ms: float = 96.0,
        interruption_prob_threshold: float = 0.62,
        enable_ducking: bool = True,
        ducking_gain: float = 0.25,
        ducking_ramp_ms: float = 50.0,
        unducking_ramp_ms: float = 100.0,
        barge_in_watermark_ms: float = 650.0,
        enable_lexical_backchannel: bool = True,
        anchor_word_count: int = 5,
        disfluency_mode: str = "normalize",
        force_webrtc: bool = False,
        warm_llm: bool = False,
        persistent_audio: bool = False,
        audio_backend: AudioBackend | None = None,
        calibrate_ambient: bool = True,
        min_rms: float | None = None,
        wake_word: str | None = None,
        ptt: bool = False,
        enable_tools: bool = False,
        tool_registry: ToolRegistry | None = None,
        timer_manager: TimerManager | None = None,
        confirmation_handler: Callable[[str, dict[str, Any]], bool] | None = None,
        kb_path: str | Path | None = None,
        use_last_transcript: bool = False,
        rag_store: TranscriptIndexStore | None = None,
        rag_top_k: int = 4,
        verbose: bool = False,
        compact: bool = False,
    ) -> None:
        norm_wake = normalize_wake_phrase(wake_word) if wake_word is not None else ""
        if wake_word is not None and not norm_wake:
            raise ValueError("wake_word must be a non-empty phrase.")
        if norm_wake and ptt:
            raise ValueError("Cannot combine wake_word and ptt activation modes.")
        self.silence_threshold_ms = silence_threshold_ms
        self.pre_roll_ms = pre_roll_ms
        self.max_history_turns = max_history_turns
        self.inject_delay_ms = inject_delay_ms
        self.stream_tts = stream_tts
        self.stream_stt = stream_stt
        self.phrase_tts = phrase_tts
        self.dynamic_turn_prediction = dynamic_turn_prediction
        self.listen_timeout_sec = listen_timeout_sec
        self.enable_barge_in = enable_barge_in
        self.interruption_watermark_ms = interruption_watermark_ms
        self.interruption_prob_threshold = interruption_prob_threshold
        self.enable_ducking = enable_ducking
        self.ducking_gain = ducking_gain
        self.ducking_ramp_ms = ducking_ramp_ms
        self.unducking_ramp_ms = unducking_ramp_ms
        self.barge_in_watermark_ms = barge_in_watermark_ms
        self.enable_lexical_backchannel = enable_lexical_backchannel
        self.anchor_word_count = anchor_word_count
        self.resumption_engine = ResumptionEngine(anchor_word_count=anchor_word_count)
        self.backchannel_detector = BackchannelDetector()
        self.disfluency_mode = disfluency_mode
        self.disfluency_parser = DisfluencyParser() if disfluency_mode != "off" else None
        self.force_webrtc = force_webrtc
        self.persistent_audio = persistent_audio
        self.session_backend: AudioBackend | None = audio_backend
        self.calibrate_ambient = calibrate_ambient
        self.min_rms = min_rms
        self.ambient_profile: AmbientNoiseProfile | None = None
        self._ambient_calibrated = min_rms is not None
        self.wake_word: str | None = wake_word.strip() if wake_word is not None and norm_wake else None
        self.ptt = ptt
        if tool_registry is not None:
            self.tool_registry = tool_registry
            self.timer_manager = timer_manager
        elif enable_tools:
            self.tool_registry, self.timer_manager = create_builtin_tool_registry(
                timer_manager=timer_manager
            )
        else:
            self.tool_registry = None
            self.timer_manager = timer_manager
        self.confirmation_handler: Callable[[str, dict[str, Any]], bool] | None = confirmation_handler
        self.rag_retriever: TranscriptRetriever | None = None
        self.rag_source: str | None = None
        self.rag_summary: RecordingSummary | None = None
        self.rag_top_k: int = max(1, rag_top_k)
        if kb_path is not None or use_last_transcript:
            target_db = rag_store.db_path if rag_store is not None else DEFAULT_INDEX_DB
            resolved_store, resolved_src, resolved_sum = resolve_kb_target(
                kb_path,
                use_last=use_last_transcript,
                db_path=target_db,
                endpoint=ollama_endpoint,
            )
            self.rag_retriever = TranscriptRetriever(resolved_store, endpoint=ollama_endpoint)
            self.rag_source = resolved_src
            self.rag_summary = resolved_sum
        self.compact = compact
        self.verbose = verbose
        self.history: list[dict[str, Any]] = []
        self.turn_counter = 0
        self.logger = LatencyLogger()
        self.turn_predictor = TurnPredictor(base_silence_ms=silence_threshold_ms, fast_silence_ms=288.0) if dynamic_turn_prediction else None
        self.carryover_audio_frames: list[np.ndarray] = []

        # LLM Arguments namespace
        effective_system_prompt = (
            DEFAULT_SYSTEM_PROMPT + DEFAULT_TOOLS_SYSTEM_SUFFIX
            if self.tool_registry is not None
            else DEFAULT_SYSTEM_PROMPT
        )
        self.llm_args = argparse.Namespace(
            model=ollama_model,
            system=effective_system_prompt,
            keep_alive="10m",
            endpoint=ollama_endpoint,
            timeout=30.0,
            verbose=verbose,
            compact=compact,
        )

        total_init_steps = 4 if warm_llm else 3
        print("Initializing local voice agent components...")

        # 1. Load Piper TTS voice into RAM
        t0 = time.perf_counter()
        self.piper_voice = load_piper_voice(piper_model_path)
        if not self.compact:
            print(f"  [1/{total_init_steps}] Piper TTS voice loaded: {piper_model_path.name} ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 2. Load VAD
        t0 = time.perf_counter()
        self.vad = SileroVAD(vad_model_path)
        if not self.compact:
            print(f"  [2/{total_init_steps}] Silero VAD loaded ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 3. Check Whisper availability
        t0 = time.perf_counter()
        # Quick test audio array to verify STT engine
        dummy_audio = np.zeros(16000, dtype=np.float32)
        _, _, stt_engine = transcribe(dummy_audio)
        if not self.compact:
            print(f"  [3/{total_init_steps}] Whisper STT engine ready: {stt_engine} ({(time.perf_counter() - t0)*1000:.1f} ms)")

        # 4. Optionally pre-warm local Ollama LLM weights & system prompt KV cache
        llm_ready = False
        if warm_llm:
            if self.compact:
                print(f"Connecting to {ollama_model}…", flush=True)
            else:
                print(f"  [4/4] Warming up Ollama LLM ({ollama_model})...", end=" ", flush=True)
            warm_res = warm_ollama_model(
                model=ollama_model,
                system_prompt=effective_system_prompt,
                endpoint=ollama_endpoint,
                keep_alive="10m",
                tools=self.tool_registry.ollama_tools() if self.tool_registry is not None else None,
                autostart=True,
            )
            llm_ready = warm_res.reachable
            if llm_ready:
                extra = "auto-started ollama serve, " if warm_res.started_server else ""
                if not self.compact:
                    print(
                        f"ready ({extra}{warm_res.latency_ms:.1f} ms, "
                        f"load={warm_res.load_duration_ms:.1f} ms, "
                        f"cached={warm_res.cached_prompt_tokens}/{warm_res.prompt_tokens} tok)"
                    )
            else:
                print(
                    f"unavailable ({warm_res.error}). "
                    f"Check ollama serve and confirm {ollama_model} is installed with ollama list."
                )

        # 4. Initialize StreamingPipeline if enabled
        if self.stream_tts:
            self.streaming_pipeline = StreamingPipeline(
                piper_voice=self.piper_voice,
                play_audio=True,
                enable_phrase_streaming=self.phrase_tts,
            )

        if llm_ready:
            print("\nSpeech models and Ollama ready. Starting conversational loop.")
        elif warm_llm:
            print("\nSpeech models ready. Ollama warm-up failed. Live replies may be unavailable.")
        else:
            print("\nSpeech models ready. Ollama warm-up skipped. Live replies are unverified.")
        mode_parts = []
        if self.stream_stt:
            mode_parts.append("Overlapped STT")
        if self.dynamic_turn_prediction:
            mode_parts.append("Dynamic Turn Prediction (288ms)")
        if self.stream_tts:
            mode_parts.append("Phrase-Pipelined TTS" if self.phrase_tts else "Sentence-Pipelined TTS")
        if self.enable_ducking:
            mode_parts.append(f"Dynamic Ducking ({self.ducking_gain:.0%})")
        if self.enable_lexical_backchannel:
            mode_parts.append("Micro-STT Backchannel Discrimination")
        mode_parts.append("Zero-LLM Overlap Resumption")
        if self.session_backend is None:
            requested = "WebRTC AEC3" if self.force_webrtc or sys.platform != "darwin" else "CoreAudio VPIO"
            mode_parts.append(f"Requested backend: {requested}")

        if self.wake_word:
            mode_parts.append(f"Wake-Word Gate ('{self.wake_word}')")
        elif self.ptt:
            mode_parts.append("Push-to-Talk (Space/Enter)")
        if self.tool_registry is not None:
            mode_parts.append(f"Local Tools ({len(self.tool_registry.names())}, Confirmation-Gated)")
        if self.rag_summary is not None:
            mode_parts.append(
                f"Voice RAG ({Path(self.rag_summary.source_file).name}, {self.rag_summary.chunk_count} chunks)"
            )
        mode_str = " + ".join(mode_parts) if mode_parts else "Sequential Baseline"
        if self.compact:
            print(f"Tools {'on' if self.tool_registry is not None else 'off'} · Ctrl+C to exit.")
        else:
            print(f"\033[1;32mMode:\033[0m {mode_str}")
            print(
                f"\033[2mSettings: Silence cutoff={self.silence_threshold_ms}ms, Pre-roll={self.pre_roll_ms}ms, "
                f"History limit={self.max_history_turns} turns, Inactivity timeout={self.listen_timeout_sec:.0f}s.\033[0m"
            )
            print("Press Ctrl+C to exit. Use headphones if you hear feedback.")

            if not self.verbose:
                print("\033[2m(Run with --verbose to view granular Ollama token metrics & debug frames)\033[0m\n")
            else:
                print("\033[33m(Verbose mode active: displaying granular model & timing breakdowns)\033[0m\n")

        # Start the transcription worker only after model initialization succeeds.
        self.streaming_stt = StreamingSTT() if stream_stt else None

    def ensure_audio_backend(self, *, start: bool = False) -> AudioBackend:
        """Initialize (and optionally start) the session-persistent AudioBackend across all turns."""
        if self.session_backend is None:
            self.session_backend = get_audio_backend(force_webrtc=self.force_webrtc)
            print(f"[HAL] Selected backend: {self.session_backend.get_name()}")
        if start and not self.session_backend.is_running():
            self.session_backend.start()
            self.session_backend.clear_capture()
        return self.session_backend

    def ensure_ambient_calibration(
        self, *, active_backend: AudioBackend | None = None
    ) -> float | None:
        """Measure a ~300 ms room baseline once at session start and derive adaptive min RMS gate."""
        if self.min_rms is not None:
            return self.min_rms
        if not self.calibrate_ambient or self._ambient_calibrated:
            return self.min_rms

        self._ambient_calibrated = True
        print("\033[2mCalibrating ambient room noise (~300 ms)...\033[0m", end=" ", flush=True)
        profile = calibrate_ambient_noise(
            duration_ms=DEFAULT_CALIBRATION_MS,
            audio_backend=active_backend,
            keep_backend_open=active_backend is not None,
        )
        self.ambient_profile = profile
        self.min_rms = profile.min_rms
        if self.compact:
            print("ready")
        else:
            print(
                f"\033[2mready (median={profile.median_rms:.4f}, peak={profile.peak_rms:.4f} -> "
                f"gate={profile.min_rms:.4f} RMS)\033[0m"
            )
        return self.min_rms

    def await_wake_word_or_command(
        self,
        *,
        active_backend: AudioBackend | None = None,
        min_rms: float | None = None,
        listen_fn: Callable[..., tuple[np.ndarray, dict[str, Any]] | None] = listen_and_endpoint,
        transcribe_fn: Callable[..., tuple[str, float, str]] = transcribe,
    ) -> tuple[str, str | None, np.ndarray, dict[str, Any], float, str] | None:
        """Listen idly until `self.wake_word` is spoken (alone or with an inline command)."""
        assert self.wake_word is not None
        deadline = time.perf_counter() + max(1.0, float(self.listen_timeout_sec))
        print(
            f"\n\033[1;35m🔒 [Wake Word] Listening for \"{self.wake_word}\"...\033[0m "
            f"\033[2m(timeout: {self.listen_timeout_sec:.0f}s)\033[0m"
        )
        while True:
            if self.timer_manager is not None and self.timer_manager.has_pending_expired():
                return None
            remaining = deadline - time.perf_counter()
            if remaining <= 0.25:
                return None
            listen_kwargs: dict[str, Any] = {
                "vad": self.vad,
                "output_path": None,
                "threshold": 0.5,
                "silence_threshold_ms": min(self.silence_threshold_ms, 400.0),
                "pre_roll_ms": self.pre_roll_ms,
                "listen_timeout_sec": remaining,
                "streaming_stt": None,
                "turn_predictor": None,
                "verbose": self.verbose,
                "compact": self.compact,
                "audio_backend": active_backend,
                "keep_backend_open": active_backend is not None,
                "min_rms": min_rms,
            }
            if self.timer_manager is not None:
                listen_kwargs["stop_event"] = self.timer_manager.due_event
            wake_listen = listen_fn(**listen_kwargs)
            if wake_listen is None:
                return None

            wake_audio, wake_meta = wake_listen
            text, stt_ms, stt_engine = transcribe_fn(wake_audio)
            matched, trailing = parse_wake_word_utterance(text, self.wake_word)
            if not matched:
                if self.verbose and text:
                    print(f"[Wake Word] Ignored non-wake speech: {text!r}")
                continue

            if trailing:
                print(
                    f"\033[1;92m🔓 [Wake Word] Detected \"{self.wake_word}\"\033[0m "
                    f"\033[2m-> inline query: \"{trailing}\"\033[0m"
                )
                return ("INLINE", trailing, wake_audio, wake_meta, stt_ms, stt_engine)

            print(
                f"\033[1;92m🔓 [Wake Word] Detected \"{self.wake_word}\"! Listening for your question...\033[0m"
            )
            return ("TRIGGERED", None, wake_audio, wake_meta, 0.0, stt_engine)

    def close(self) -> None:
        """Idempotently stop session audio and background timers without stale locks."""
        timer, self.timer_manager = self.timer_manager, None
        if timer is not None:
            try:
                timer.shutdown()
            except Exception:
                pass
        if self.session_backend is not None:
            backend = self.session_backend
            self.session_backend = None
            try:
                backend.stop()
            except Exception:
                pass
            try:
                backend.close()
            except Exception:
                pass

        stt = getattr(self, "streaming_stt", None)
        if stt is not None:
            self.streaming_stt = None
            stt.close()

    def _play_pcm_clip(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        active_backend: AudioBackend | None = None,
    ) -> bool:
        """Return whether the clip was submitted and its software queue drained."""
        if not len(audio) or not np.any(audio) or not np.isfinite(audio).all():
            return False
        if self.stream_tts and not self.streaming_pipeline.play_audio:
            return False
        if active_backend is None:
            try:
                sd.play(audio, samplerate=sample_rate, blocking=True)
            except Exception:
                return False
            return True

        with active_audio_session(active_backend, keep_open=True):
            deadline = time.perf_counter() + len(audio) / sample_rate + 0.2
            for block, rate, _ in playback_blocks(active_backend, audio, sample_rate):
                while active_backend.playback_queued() > queue_limit(active_backend):
                    if not active_backend.is_running() or time.perf_counter() >= deadline:
                        active_backend.clear_playback()
                        return False
                    time.sleep(0.01)
                if active_backend.write_speaker(block, source_rate=rate) <= 0:
                    active_backend.clear_playback()
                    return False
            while active_backend.playback_queued() > 0:
                if not active_backend.is_running() or time.perf_counter() >= deadline:
                    active_backend.clear_playback()
                    return False
                time.sleep(0.02)
            if not active_backend.is_running():
                return False
            active_backend.clear_capture()
        return True

    def request_side_effect_confirmation(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        active_backend: AudioBackend | None = None,
        listen_fn: Callable[..., tuple[np.ndarray, dict[str, Any]] | None] = listen_and_endpoint,
        transcribe_fn: Callable[..., tuple[str, float, str]] = transcribe,
    ) -> bool:
        """Ask the user aloud to confirm a `SIDE_EFFECT` action; fail closed unless explicit Yes/Confirm."""
        prompt_text = format_confirmation_prompt(tool_name, arguments)
        print(f"\n\033[1;93m🛡️  [Confirmation Required] {prompt_text}\033[0m", flush=True)

        try:
            chunks = list(self.piper_voice.synthesize(speech_text(self.piper_voice, prompt_text)))
            if not chunks or not self._play_pcm_clip(
                np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32),
                self.piper_voice.config.sample_rate,
                active_backend=active_backend,
            ):
                print("[Cancelled] Confirmation prompt did not play.")
                return False
        except Exception as exc:
            print(f"[Cancelled] Confirmation playback failed ({type(exc).__name__}).")
            return False

        listen_res = listen_fn(
            vad=self.vad,
            output_path=None,
            threshold=0.5,
            silence_threshold_ms=min(self.silence_threshold_ms, 500.0),
            pre_roll_ms=self.pre_roll_ms,
            listen_timeout_sec=8.0,
            streaming_stt=None,
            turn_predictor=None,
            verbose=self.verbose,
            compact=self.compact,
            audio_backend=active_backend,
            keep_backend_open=active_backend is not None,
            min_rms=self.min_rms,
        )
        if listen_res is None:
            print("  \033[93m🛑 [Cancelled]\033[0m Confirmation timed out; action aborted safely.", flush=True)
            return False

        reply_audio, _ = listen_res
        reply_tx, _, _ = transcribe_fn(reply_audio)
        print(f"  \033[1;36m🗣️  [Confirmation Response]\033[0m \"{reply_tx}\"", flush=True)

        # Never normalize away a refusal or turn a correction into permission.
        intent = parse_confirmation_intent(reply_tx)
        if intent == "confirm":
            print(f"  \033[92m✓ [Confirmed]\033[0m Executing {tool_name}.", flush=True)
            return True

        print(f"  \033[93m🛑 [Cancelled]\033[0m Aborted {tool_name} cleanly ({intent}).", flush=True)
        return False

    def announce_due_timers(self, *, active_backend: AudioBackend | None = None) -> str | None:
        """Chime and vocalize any expired background timers/alarms, returning spoken notice."""
        if self.timer_manager is None:
            return None
        expired = self.timer_manager.pop_expired()
        if not expired:
            return None

        notice = " ".join(entry.format_expiry_notice() for entry in expired).strip()
        print(f"\n\033[1;93m⏰ [Timer/Alarm] {notice}\033[0m", flush=True)
        alert_wav = Path(f"recordings/derived/turn_{self.turn_counter}_timer.wav")

        if self.stream_tts:
            sample_rate = self.streaming_pipeline.sample_rate
            self._play_pcm_clip(
                synthesize_timer_expiry_chime(sample_rate),
                sample_rate,
                active_backend=active_backend,
            )
            self.streaming_pipeline.output_path = alert_wav
            self.streaming_pipeline.execute_text_turn(
                text=notice,
                vad=self.vad,
                enable_barge_in=False,
                enable_ducking=False,
                audio_backend=active_backend,
                keep_backend_open=active_backend is not None,
            )
        else:
            self._play_pcm_clip(
                synthesize_timer_expiry_chime(22050),
                22050,
                active_backend=None,
            )
            synthesize_and_play(
                voice=self.piper_voice,
                text=notice,
                output_path=alert_wav,
                play_audio=True,
            )

        if active_backend is not None and active_backend.is_running():
            active_backend.clear_capture()
        return notice

    def _try_announce_timer_alert(
        self,
        *,
        collector: Any,
        active_backend: AudioBackend | None,
    ) -> bool:
        """Announce any expired background timers and log telemetry; return True if handled."""
        due_notice = self.announce_due_timers(active_backend=active_backend)
        if not due_notice:
            return False
        collector.set_transcripts("[TIMER_EXPIRED]", due_notice)
        collector.set_metadata("timer_alert", True)
        collector.finish(include_transcripts=False)
        return True

    def reset_history(self) -> None:
        """Clear conversational context and interruption residual from process memory."""
        self.history.clear()
        self.resumption_engine.clear()
        print("\n[Coordinator] Conversation history and interruption envelopes cleared.")

    def _append_history_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        tool_exchange: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Append a conversational turn (plus any tool-call trace) and trim whole turns."""
        if self.max_history_turns <= 0:
            self.history.clear()
            return
        self.history.append({"role": "user", "content": user_text})
        for msg in tool_exchange:
            self.history.append(dict(msg))
        self.history.append({"role": "assistant", "content": assistant_text})
        user_indices = [idx for idx, m in enumerate(self.history) if m.get("role") == "user"]
        if len(user_indices) > self.max_history_turns:
            self.history = self.history[user_indices[-self.max_history_turns] :]

    def run_turn(self) -> bool:
        """Execute one complete conversational turn sequentially. Returns False if exiting."""
        self.turn_counter += 1
        turn_id = f"Turn-{self.turn_counter}"
        collector = self.logger.new_turn(self.turn_counter)
        if not self.compact:
            print(f"\n\033[1;34m{'='*25} {turn_id} {'='*25}\033[0m")

        active_session_backend = (
            self.ensure_audio_backend(start=True)
            if (self.persistent_audio and self.stream_tts) or self.session_backend is not None
            else None
        )
        active_min_rms = self.ensure_ambient_calibration(active_backend=active_session_backend)

        if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
            return True

        # ----------------------------------------------------
        # STATE 1: LISTENING & ENDPOINTING (VAD)
        # ----------------------------------------------------
        if self.verbose:
            print("[State: LISTENING] Speak into your microphone...")

        initial_frames = list(self.carryover_audio_frames) if self.carryover_audio_frames else None
        is_carryover = initial_frames is not None
        self.carryover_audio_frames.clear()
        turn_audio_out = Path(f"recordings/processed/turn_{self.turn_counter}_user.wav")
        inline_wake_transcript: tuple[str, float, str] | None = None
        timer_due_event = self.timer_manager.due_event if self.timer_manager is not None else None

        if initial_frames is None and self.ptt:
            if not wait_for_ptt_trigger(wake_event=timer_due_event):
                if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
                    return True
                print("\n[Push-to-Talk] Session exited cleanly.")
                return False
            if active_session_backend is not None and active_session_backend.is_running():
                active_session_backend.clear_capture()
            ptt_stop_event = threading.Event()
            with _ptt_stop_watcher(ptt_stop_event):
                endpoint_result = listen_and_endpoint(
                    vad=self.vad,
                    output_path=turn_audio_out,
                    threshold=0.5,
                    silence_threshold_ms=self.silence_threshold_ms,
                    pre_roll_ms=self.pre_roll_ms,
                    listen_timeout_sec=self.listen_timeout_sec,
                    streaming_stt=self.streaming_stt if self.stream_stt else None,
                    turn_predictor=self.turn_predictor if self.dynamic_turn_prediction else None,
                    verbose=self.verbose,
                    compact=self.compact,
                    audio_backend=active_session_backend,
                    keep_backend_open=active_session_backend is not None,
                    min_rms=active_min_rms,
                    stop_event=ptt_stop_event,
                )
            if endpoint_result is None:
                if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
                    return True
                print("\n[Push-to-Talk] No speech captured; ready for next Space/Enter trigger.")
                return True
        elif initial_frames is None and self.wake_word is not None:
            wake_res = self.await_wake_word_or_command(
                active_backend=active_session_backend,
                min_rms=active_min_rms,
            )
            if wake_res is None:
                if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
                    return True
                print(
                    f"\n[State: IDLE] Wake word \"{self.wake_word}\" not heard within "
                    f"{self.listen_timeout_sec:.0f} seconds. Exiting cleanly."
                )
                return False
            wake_kind, wake_cmd, wake_audio, wake_meta, wake_stt_ms, wake_stt_engine = wake_res
            if wake_kind == "INLINE" and wake_cmd is not None:
                endpoint_result = (wake_audio, wake_meta)
                inline_wake_transcript = (wake_cmd, wake_stt_ms, f"{wake_stt_engine} (wake-word inline)")
            else:
                endpoint_result = listen_and_endpoint(
                    vad=self.vad,
                    output_path=turn_audio_out,
                    threshold=0.5,
                    silence_threshold_ms=self.silence_threshold_ms,
                    pre_roll_ms=self.pre_roll_ms,
                    listen_timeout_sec=self.listen_timeout_sec,
                    streaming_stt=self.streaming_stt if self.stream_stt else None,
                    turn_predictor=self.turn_predictor if self.dynamic_turn_prediction else None,
                    verbose=self.verbose,
                    compact=self.compact,
                    audio_backend=active_session_backend,
                    keep_backend_open=active_session_backend is not None,
                    min_rms=active_min_rms,
                    stop_event=timer_due_event,
                )
                if endpoint_result is None:
                    if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
                        return True
                    print("\n[Wake Word] No follow-up command captured; returning to wake listening.")
                    return True
        else:
            endpoint_result = listen_and_endpoint(
                vad=self.vad,
                output_path=turn_audio_out,
                threshold=0.5,
                silence_threshold_ms=self.silence_threshold_ms,
                pre_roll_ms=self.pre_roll_ms,
                listen_timeout_sec=self.listen_timeout_sec,
                streaming_stt=self.streaming_stt if self.stream_stt else None,
                turn_predictor=self.turn_predictor if self.dynamic_turn_prediction else None,
                verbose=self.verbose,
                compact=self.compact,
                initial_speech_frames=initial_frames,
                audio_backend=active_session_backend,
                keep_backend_open=active_session_backend is not None,
                min_rms=active_min_rms,
                stop_event=timer_due_event,
            )

        if endpoint_result is None:
            if self._try_announce_timer_alert(collector=collector, active_backend=active_session_backend):
                return True
            print(f"\n[State: IDLE] No speech detected within {self.listen_timeout_sec:.0f} seconds. Exiting cleanly.")
            return False

        captured_audio, vad_metrics = endpoint_result
        vad_delay_ms = vad_metrics["endpoint_delay_ms"]
        audio_dur_sec = vad_metrics["audio_duration_sec"]

        # Record VAD timing events
        collector.record_event(EventName.SPEECH_START, vad_metrics.get("t_speech_start"))
        collector.record_event(EventName.LAST_SPEECH_SAMPLE, vad_metrics.get("t_last_speech"))
        collector.record_event(EventName.ENDPOINT_DECISION, vad_metrics.get("t_decision"))
        collector.set_metadata("audio_duration_sec", audio_dur_sec)
        collector.set_metadata("speech_frames", vad_metrics.get("speech_frames"))
        if active_min_rms is not None:
            collector.set_metadata("energy_floor_rms", active_min_rms)
            collector.set_metadata("energy_gated_frames", vad_metrics.get("energy_gated_frames", 0))

        # ----------------------------------------------------
        # STATE 2: TRANSCRIBING (Whisper STT)
        # ----------------------------------------------------
        t_stt_start = time.perf_counter()
        t_stt_end = None

        if inline_wake_transcript is not None:
            transcript, stt_latency_ms, stt_engine = inline_wake_transcript
        elif self.stream_stt and vad_metrics.get("stream_text") is not None:
            transcript = str(vad_metrics["stream_text"])
            stt_latency_ms = float(vad_metrics.get("stream_stt_lat_ms") or 0.0)
            t_stt_start = vad_metrics.get("stream_stt_start", t_stt_start)
            t_stt_end = vad_metrics.get("stream_stt_end")
            stt_engine = "whisper-streaming (finalization wait)"
        else:
            if self.verbose:
                print(f"[State: TRANSCRIBING] Transcribing {audio_dur_sec:.2f}s audio with Whisper...")
            transcript, stt_latency_ms, stt_engine = transcribe(captured_audio, speech_confirmed=True)

        collector.record_event(EventName.STT_START, t_stt_start)
        collector.record_event(EventName.STT_END, t_stt_end)
        collector.set_metadata("stt_engine", stt_engine)
        
        if not transcript:
            print("[STT] No intelligible speech recognized (audio was silence or inaudible). Skipping turn.")
            collector.set_metadata("empty_stt", True)
            collector.finish(include_transcripts=False)
            return True

        if self.compact:
            print(f"You        {transcript}", flush=True)
        else:
            print(f"\n\033[1;96m👤 User Said:\033[0m \"\033[1m{transcript}\033[0m\" \033[2m({stt_latency_ms:.1f} ms via {stt_engine})\033[0m")

        # Check and resolve conversational disfluencies / mid-utterance self-corrections (Stage 22)
        disfluency_meta: dict[str, Any] | None = None
        effective_transcript = transcript
        if self.disfluency_parser is not None:
            disfluency_res = self.disfluency_parser.parse(transcript)
            if disfluency_res.is_disfluent:
                disfluency_meta = disfluency_res.to_dict()
                collector.set_metadata("disfluency", disfluency_meta)
                if not self.compact:
                    print(
                        f"\n\033[1;95m✨ [DISFLUENCY REPAIRED] ({disfluency_res.pivot_category})\033[0m\n"
                        f"  \033[91mRetracted:\033[0m   \"{disfluency_res.reparandum}\" \033[2m(abandoned via '{disfluency_res.interregnum}')\033[0m\n"
                        f"  \033[92mIntended:\033[0m    \"{disfluency_res.repair}\"\n"
                        f"  \033[96mClean Query:\033[0m \"{disfluency_res.normalized_text}\" \033[2m({disfluency_res.latency_ms*1000:.1f}µs parse latency)\033[0m\n"
                    )
                if self.disfluency_mode == "normalize":
                    effective_transcript = disfluency_res.normalized_text
                elif self.disfluency_mode == "steering":
                    effective_transcript = disfluency_res.to_steering_prompt()
                elif self.disfluency_mode == "hybrid":
                    effective_transcript, _ = self.disfluency_parser.resolve_turn(
                        transcript, mode=MODE_HYBRID
                    )

        control_intent = classify_session_control_command(effective_transcript)
        if control_intent == "exit":
            if not self.compact:
                print("\n[Coordinator] Exit command detected. Shutting down gracefully.")
            collector.set_transcripts(transcript, "Goodbye.")
            collector.finish(include_transcripts=False)
            return False

        if control_intent == "reset":
            self.reset_history()
            collector.set_transcripts(transcript, "Conversation history reset.")
            collector.finish(include_transcripts=False)
            return True

        if (
            is_carryover
            and self.enable_lexical_backchannel
            and self.backchannel_detector.classify_text(effective_transcript).is_backchannel
        ):
            if self.compact:
                print("Acknowledgement received.")
            else:
                print(
                    f"\n\033[2m[Carryover Guard] Ignored late continuer (\"{effective_transcript}\") "
                    "— returning to listening without spawning a new turn.\033[0m\n"
                )
            collector.set_metadata("carryover_continuer_filtered", True)
            collector.set_transcripts(transcript, "")
            collector.finish(include_transcripts=False)
            return True

        if is_stall_phrase(effective_transcript):
            if not self.compact:
                print(f"\n[Coordinator] Short stall/hold phrase detected (\"{effective_transcript}\"). Acknowledging immediately...")
            ack_text = "I'm listening, go ahead."
            if self.compact:
                print(f"Assistant  {ack_text}")
            ack_wav = Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav")
            if active_session_backend is not None and self.stream_tts:
                self.streaming_pipeline.output_path = ack_wav
                self.streaming_pipeline.execute_text_turn(
                    text=ack_text,
                    vad=self.vad,
                    enable_barge_in=False,
                    enable_ducking=False,
                    audio_backend=active_session_backend,
                    keep_backend_open=True,
                )
            else:
                synthesize_and_play(
                    voice=self.piper_voice,
                    text=ack_text,
                    output_path=ack_wav,
                    play_audio=True,
                )
                if active_session_backend is not None and active_session_backend.is_running():
                    active_session_backend.clear_capture()
            collector.set_transcripts(transcript, ack_text)
            collector.finish(include_transcripts=False)
            # Playback controls should not evict substantive conversation turns.
            if not self.compact:
                print(f"[Telemetry] Saved turn {self.turn_counter} metrics to {self.logger.log_file}")
            return True

        # ----------------------------------------------------
        # STATE 3: GENERATING RESPONSE (Zero-LLM Resumption OR Ollama Qwen)
        # ----------------------------------------------------
        is_resumption = (
            self.resumption_engine.is_resumption_intent(effective_transcript)
            and self.resumption_engine.active_envelope is not None
            and self.resumption_engine.active_envelope.has_residual()
        )

        messages = [*self.history, {"role": "user", "content": effective_transcript}]
        stream_metrics: dict[str, Any] = {}
        clean_reply: str = ""
        assistant_reply: str = ""
        llm_meta: dict[str, Any] = {}
        rag_meta: dict[str, Any] | None = None

        envelope = self.resumption_engine.active_envelope
        if is_resumption:
            assert envelope is not None
            resumption_text = self.resumption_engine.build_resumption_text()
            assert resumption_text is not None

            if self.compact:
                print("Resuming saved reply…", flush=True)
            else:
                print(
                    f"\n\033[1;92m⚡ [ZERO-LLM FAST PATH: CONVERSATIONAL RESUMPTION]\033[0m\n"
                    f"  \033[93mOverlap Anchor:\033[0m \"{envelope.anchor_words}\"\n"
                    f"  \033[96mResumed Utterance:\033[0m \"{resumption_text}\"\n"
                    f"  \033[2m[100% LLM Bypass] Synthesizing saved text with Piper...\033[0m\n"
                )

            if self.stream_tts:
                output_wav = Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav")
                self.streaming_pipeline.output_path = output_wav
                try:
                    stream_metrics = self.streaming_pipeline.execute_text_turn(
                        text=resumption_text,
                        vad=self.vad,
                        enable_barge_in=self.enable_barge_in,
                        interruption_watermark_ms=self.interruption_watermark_ms,
                        interruption_prob_threshold=self.interruption_prob_threshold,
                        audio_backend=active_session_backend,
                        enable_ducking=self.enable_ducking,
                        ducking_gain=self.ducking_gain,
                        ducking_ramp_ms=self.ducking_ramp_ms,
                        unducking_ramp_ms=self.unducking_ramp_ms,
                        barge_in_watermark_ms=self.barge_in_watermark_ms,
                        enable_lexical_backchannel=self.enable_lexical_backchannel,
                        force_webrtc=self.force_webrtc,
                        keep_backend_open=active_session_backend is not None,
                    )
                except Exception as error:
                    print(f"[Streaming Error] Failed during resumption turn: {error}")
                    if active_session_backend is not None and active_session_backend.is_running():
                        active_session_backend.clear_capture()
                    collector.set_metadata("stream_error", str(error))
                    collector.finish(include_transcripts=False)
                    return True

                # Keep the saved reply available on playback failure. A new
                # interruption replaces it when the common handler runs below.
                if not stream_metrics.get("interrupted") and stream_metrics.get("samples_played_total", 0) > 0:
                    self.resumption_engine.clear()
                assistant_reply = stream_metrics["assistant_reply"].strip()
                clean_reply = sanitize_text_for_tts(assistant_reply)
                llm_meta = stream_metrics.get("llm_meta", {})
            else:
                assistant_reply = resumption_text
                clean_reply = sanitize_text_for_tts(resumption_text)
                llm_meta = {"prompt_tokens": 0, "output_tokens": 0, "load_duration_ms": 0.0}
        else:
            # User spoke a new query or different topic; clear any pending interruption residual
            self.resumption_engine.clear()

            if self.inject_delay_ms > 0:
                print(f"[Timing Validation] Injecting {self.inject_delay_ms:.0f} ms artificial delay before LLM request...")
                time.sleep(self.inject_delay_ms / 1000.0)

            if self.verbose:
                print("[State: GENERATING] Requesting response from local Qwen...")
            llm_user_message = effective_transcript
            if self.rag_retriever is not None:
                rag_report = self.rag_retriever.search(
                    effective_transcript,
                    source_file=self.rag_source,
                    top_k=self.rag_top_k,
                )
                llm_user_message, used_hits = build_rag_turn_prompt(
                    effective_transcript,
                    rag_report,
                    retriever=self.rag_retriever,
                    source_file=self.rag_source,
                    top_k=self.rag_top_k,
                )
                rag_meta = {
                    "hits": len(used_hits),
                    "latency_ms": round(rag_report.latency_ms, 3),
                    "mode": "hybrid" if rag_report.vector_used else "bm25",
                    "citations": [h.chunk.timestamp_range for h in used_hits],
                    "chunks_searched": rag_report.total_chunks_searched,
                }
                collector.set_metadata("rag", rag_meta)
            messages = [*self.history, {"role": "user", "content": llm_user_message}]

            if self.stream_tts:
                if self.verbose:
                    print("[State: GENERATING & VOCALIZING] Streaming response with pipelined TTS...")
                output_wav = Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav")
                self.streaming_pipeline.output_path = output_wav

                try:
                    confirm_cb = self.confirmation_handler or (
                        lambda t_name, t_args: self.request_side_effect_confirmation(
                            t_name,
                            t_args,
                            active_backend=active_session_backend,
                        )
                    )
                    stream_metrics = self.streaming_pipeline.execute_turn(
                        self.llm_args,
                        messages,
                        vad=self.vad,
                        enable_barge_in=self.enable_barge_in,
                        interruption_watermark_ms=self.interruption_watermark_ms,
                        interruption_prob_threshold=self.interruption_prob_threshold,
                        audio_backend=active_session_backend,
                        enable_ducking=self.enable_ducking,
                        ducking_gain=self.ducking_gain,
                        ducking_ramp_ms=self.ducking_ramp_ms,
                        unducking_ramp_ms=self.unducking_ramp_ms,
                        barge_in_watermark_ms=self.barge_in_watermark_ms,
                        enable_lexical_backchannel=self.enable_lexical_backchannel,
                        force_webrtc=self.force_webrtc,
                        keep_backend_open=active_session_backend is not None,
                        tool_registry=self.tool_registry,
                        confirm_side_effect=confirm_cb,
                    )
                except Exception as error:
                    print(f"[Streaming Error] Failed during turn execution: {error}")
                    if active_session_backend is not None and active_session_backend.is_running():
                        active_session_backend.clear_capture()
                    collector.set_metadata("stream_error", str(error))
                    collector.finish(include_transcripts=False)
                    return True

                assistant_reply = stream_metrics["assistant_reply"].strip()
                clean_reply = sanitize_text_for_tts(assistant_reply)
                llm_meta = stream_metrics.get("llm_meta", {})

        if self.stream_tts:
            # Record telemetry events
            collector.record_stream_timing(stream_metrics)

            collector.set_metadata("pipeline_mode", "streaming_pipelined")
            collector.set_metadata("is_zero_llm_resumption", is_resumption)
            collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
            collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
            collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
            collector.set_metadata("tts_audio_duration_sec", stream_metrics.get("audio_duration_sec"))
            collector.set_metadata("chunks_synthesized", stream_metrics.get("chunks_synthesized"))
            collector.set_metadata("chunks_played", stream_metrics.get("chunks_played"))
            tool_calls_exec = llm_meta.get("tool_calls_executed") or stream_metrics.get("tool_calls_executed") or []
            if tool_calls_exec:
                collector.set_metadata("tool_calls_executed", tool_calls_exec)
                collector.set_metadata("tool_steps", len(tool_calls_exec))
            collector.set_metadata(
                "short_filler_suppressed", bool(stream_metrics.get("short_filler_suppressed", False))
            )
            for key in ("recovered_command", "recovery_error", "recovery_ms",
                        "ack_check_ms", "ack_confirmed", "ack_check_error", "mic_monitor_error", "classification_error"):
                if key in stream_metrics:
                    collector.set_metadata(key, stream_metrics[key])
            spoken_reply = stream_metrics.get("spoken_reply", clean_reply)
            if self.compact:
                print_compact_reply(stream_metrics)
            if stream_metrics.get("interrupted"):
                interrupt_lat = stream_metrics.get("interruption_latency_ms", 0.0)
                sustained_ms = stream_metrics.get("interruption_sustained_ms", 0.0)
                is_pre_playback = stream_metrics.get("pre_playback_collision", False)
                int_type = stream_metrics.get("interruption_type", "barge_in")
                int_transcript = stream_metrics.get("interruption_transcript")
                collector.set_metadata("interrupted", True)
                collector.set_metadata("interruption_type", int_type)
                collector.set_metadata("pre_playback_collision", is_pre_playback)
                collector.set_metadata("interruption_latency_ms", interrupt_lat)
                collector.set_metadata("interruption_sustained_ms", sustained_ms)
                if self.compact:
                    print("Yielded before playback." if is_pre_playback else "Playback interrupted.")
                else:
                    if is_pre_playback:
                        print(
                            f"\n\033[1;91m⚡ [TURN COLLISION DETECTED] User spoke during generation!\033[0m "
                            f"\033[93mGeneration aborted in {interrupt_lat:.1f} ms before speaker onset.\033[0m\n"
                            f"\033[2m[User Precedence] Assistant yielded to user prompt without playing outdated reply.\033[0m\n"
                        )
                    else:
                        int_desc = f" ({int_type}: '{int_transcript}')" if int_transcript else f" ({int_type})"
                        print(
                            f"\n\033[1;91m🛑 [BARGE-IN DETECTED] Playback halted by user interruption!{int_desc}\033[0m "
                            f"\033[93mDetection to abort decision: {interrupt_lat:.1f} ms (Sustained speech: {sustained_ms:.1f} ms)\033[0m\n"
                            f"\033[2m[Context Preservation] Assistant speech truncated to: \"{spoken_reply}\"\033[0m\n"
                        )

                if is_resumption and envelope is not None:
                    env = self.resumption_engine.recapture(envelope, spoken_reply, self.turn_counter, int_type)
                else:
                    env = self.resumption_engine.capture_interruption(
                        turn_id=self.turn_counter,
                        full_reply=stream_metrics["assistant_reply"],
                        spoken_reply=spoken_reply,
                        interruption_type=int_type,
                    )
                if env.has_residual() and not self.compact:
                    residual_wc = len(env.unspoken_residual.split())
                    print(f"\033[2m[Resumption Context] Preserved unspoken residual ({residual_wc} words) with anchor \"{env.anchor_words}\" for overlap resumption.\033[0m\n")

                # Pre-Roll Carryover (Stage 18.3B): Preserve collision/barge-in audio frames for next turn
                carryover = stream_metrics.get("carryover_audio_frames") or stream_metrics.get("interruption_audio_frames")
                if carryover:
                    self.carryover_audio_frames = list(carryover)
                    if self.verbose:
                        print(f"[Collision Carryover] Preserved {len(self.carryover_audio_frames)} audio frames for next turn pre-roll.")

            if stream_metrics.get("backchannel_detected") and not stream_metrics.get("interrupted"):
                bc_tx = stream_metrics.get("backchannel_transcript", "continuer")
                duck_ms = stream_metrics.get("ducking_duration_ms", 0.0)
                recovery = (
                    f"Requested volume restoration {duck_ms:.0f} ms after ducking began."
                    if stream_metrics.get("t_restore_requested") is not None
                    else "No volume restoration requested."
                )
                if self.compact:
                    print(f"Acknowledgement  {bc_tx}")
                else:
                    print(
                        f"\n\033[1;96m💬 [BACKCHANNEL CONTINUER DETECTED] User vocalized: \"{bc_tx}\"\033[0m\n"
                        f"\033[2m[Floor Yielding] {recovery}\033[0m\n"
                    )

            if stream_metrics.get("loop_detected"):
                loop_pat = stream_metrics.get("loop_pattern", "unknown")
                loop_type = stream_metrics.get("loop_type", "repetition")
                print(
                    f"\n\033[1;93m⚠️ [WATCHDOG ACTIVATED] Degenerate LLM {loop_type} caught: '{loop_pat}'.\033[0m\n"
                    f"\033[2m[Context Preservation] Truncated assistant reply to: \"{spoken_reply}\"\033[0m\n"
                )

            if stream_metrics.get("stream_stalled"):
                stall_err = stream_metrics.get("stall_error", "Connection stall")
                print(
                    f"\n\033[1;93m⚠️ [WATCHDOG ACTIVATED] Ollama stream stall recovered ({stall_err}).\033[0m\n"
                    f"\033[2m[Conversational Recovery] Assistant spoke fallback phrase to user without freezing audio loop.\033[0m\n"
                )

            # Calculate pipelined timing
            t_first_audio = stream_metrics.get("t_playback_onset")
            t_last_speech = vad_metrics.get("t_last_speech")
            if t_first_audio and t_last_speech:
                total_time_to_first_audio_ms = (t_first_audio - t_last_speech) * 1000.0
            else:
                total_time_to_first_audio_ms = 0.0

            ttft_ms = (stream_metrics["t_llm_first_token"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_first_token") and stream_metrics.get("t_llm_start") and not is_resumption) else 0.0
            ttfa_ms = stream_metrics.get("ttfa_ms", 0.0) or 0.0
            llm_latency_ms = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_llm_start"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_llm_start") and not is_resumption) else 0.0
            overlap_ms = (stream_metrics["t_llm_stream_end"] - stream_metrics["t_playback_onset"]) * 1000.0 if (stream_metrics.get("t_llm_stream_end") and stream_metrics.get("t_playback_onset") and not is_resumption) else 0.0

            is_fast = bool(vad_metrics.get("turn_predicted_fast", False))
            print_turn_scorecard(
                compact=self.compact,
                turn_id=turn_id,
                vad_delay_ms=vad_delay_ms,
                is_fast_turn=is_fast,
                stt_latency_ms=stt_latency_ms,
                stt_engine=stt_engine,
                ttft_ms=ttft_ms,
                llm_model=self.llm_args.model,
                ttfa_ms=ttfa_ms,
                total_time_ms=total_time_to_first_audio_ms if t_first_audio and t_last_speech else None,
                playback_basis=stream_metrics.get("playback_basis", "unknown"),
                overlap_ms=overlap_ms,
                llm_total_ms=llm_latency_ms,
                is_streaming=True,
                user_audio_sec=audio_dur_sec,
                user_frames=vad_metrics.get("speech_frames", 0),
                assistant_audio_sec=float(stream_metrics.get("audio_duration_sec") or 0.0),
                chunks_count=int(stream_metrics.get("chunks_played") or 0),
                llm_meta=llm_meta,
                is_zero_llm=is_resumption,
                disfluency_meta=disfluency_meta,
                rag_meta=rag_meta,
            )

        else:
            # ----------------------------------------------------
            # STATE 3 & 4: SEQUENTIAL BASELINE (Non-Streaming)
            # ----------------------------------------------------
            if not is_resumption:
                if not self.compact:
                    print("[State: GENERATING] Requesting response from local Qwen...")
                t_llm_start = time.perf_counter()
                collector.record_event(EventName.LLM_REQUEST_START, t_llm_start)
                try:
                    if self.tool_registry is not None:
                        def _play_seq_chime() -> None:
                            chime = synthesize_tool_indicator_chime(22050)
                            sd.play(chime, samplerate=22050, blocking=False)

                        on_start, on_res = make_tool_indicator_callbacks(chime_player=_play_seq_chime)
                        confirm_cb = self.confirmation_handler or (
                            lambda t_name, t_args: self.request_side_effect_confirmation(
                                t_name,
                                t_args,
                                active_backend=active_session_backend,
                            )
                        )
                        assistant_reply, llm_meta = stream_chat_with_tools(
                            self.llm_args,
                            [dict(m) for m in messages],
                            self.tool_registry,
                            return_metadata=True,
                            on_tool_start=on_start,
                            on_tool_result=on_res,
                            confirm_side_effect=confirm_cb,
                        )
                    else:
                        assistant_reply, llm_meta = stream_chat(
                            self.llm_args,
                            [dict(m) for m in messages],
                            return_metadata=True,
                        )
                    assistant_reply = assistant_reply.strip()
                except Exception as error:
                    print(f"[LLM Error] Failed to generate response: {error}")
                    collector.set_metadata("llm_error", str(error))
                    collector.finish(include_transcripts=False)
                    return True
                t_llm_end = time.perf_counter()
                llm_latency_ms = (t_llm_end - t_llm_start) * 1000.0

                if llm_meta.get("t_first_token"):
                    collector.record_event(EventName.LLM_FIRST_TOKEN, llm_meta["t_first_token"])
                collector.record_event(EventName.LLM_STREAM_END, llm_meta.get("t_stream_end", t_llm_end))
                collector.set_metadata("pipeline_mode", "sequential_baseline")
                collector.set_metadata("prompt_tokens", llm_meta.get("prompt_tokens"))
                collector.set_metadata("output_tokens", llm_meta.get("output_tokens"))
                collector.set_metadata("ollama_load_ms", llm_meta.get("load_duration_ms"))
                if llm_meta.get("tool_calls_executed"):
                    collector.set_metadata("tool_calls_executed", llm_meta.get("tool_calls_executed"))
                    collector.set_metadata("tool_steps", len(llm_meta.get("tool_calls_executed", [])))

                if not assistant_reply:
                    print("[LLM] Empty response returned; skipping synthesis.")
                    collector.set_metadata("empty_llm", True)
                    collector.finish(include_transcripts=False)
                    return True

                clean_reply = sanitize_text_for_tts(assistant_reply)
            else:
                llm_latency_ms = 0.0
                collector.set_metadata("pipeline_mode", "sequential_baseline")
                collector.set_metadata("is_zero_llm_resumption", True)

            # Synthesize & play sequentially
            if not clean_reply:
                print("[TTS] Reply contained only emojis/symbols; skipping synthesis.")
                collector.set_metadata("empty_clean_reply", True)
                collector.finish(include_transcripts=False)
                return True

            if self.verbose:
                print("[State: SYNTHESIZING & PLAYING] Vocalizing answer through headphones...")
            tts_metrics = synthesize_and_play(
                voice=self.piper_voice,
                text=clean_reply,
                output_path=Path(f"recordings/derived/turn_{self.turn_counter}_assistant.wav"),
                play_audio=True,
            )

            if tts_metrics:
                if is_resumption:
                    self.resumption_engine.clear()
                collector.record_event(EventName.TTS_REQUEST_START, tts_metrics.get("t_synth_start"))
                collector.record_event(EventName.TTS_FIRST_CHUNK, tts_metrics.get("t_first_chunk"))
                collector.record_event(EventName.TTS_SYNTH_END, tts_metrics.get("t_synth_end"))
                collector.record_event(EventName.PLAYBACK_ONSET, tts_metrics.get("t_play_start"))
                collector.record_event(EventName.PLAYBACK_FINISHED, tts_metrics.get("t_play_end"))
                collector.set_metadata("tts_audio_duration_sec", tts_metrics.get("audio_duration_sec"))
                collector.set_metadata("tts_rtf", tts_metrics.get("rtf"))

            if self.compact:
                print(f"Assistant  {clean_reply}")
            else:
                print(f"\033[1;92m🤖 Assistant:\033[0m {clean_reply}")

            # Calculate sequential timeline to first audible sound
            ttfa_ms = tts_metrics.get("ttfa_ms", 0.0) if tts_metrics else 0.0
            is_fast = bool(vad_metrics.get("turn_predicted_fast", False))

            print_turn_scorecard(
                compact=self.compact,
                turn_id=turn_id,
                vad_delay_ms=vad_delay_ms,
                is_fast_turn=is_fast,
                stt_latency_ms=stt_latency_ms,
                stt_engine=stt_engine,
                ttft_ms=llm_latency_ms if not is_resumption else 0.0,
                llm_model=self.llm_args.model,
                ttfa_ms=ttfa_ms,
                total_time_ms=collector.compute_durations().get("total_time_to_audible_speech_ms"),
                overlap_ms=0.0,
                llm_total_ms=llm_latency_ms,
                is_streaming=False,
                user_audio_sec=audio_dur_sec,
                user_frames=vad_metrics.get("speech_frames", 0),
                assistant_audio_sec=float(tts_metrics.get("audio_duration_sec") or 0.0) if tts_metrics else 0.0,
                chunks_count=1,
                llm_meta=llm_meta,
                is_zero_llm=is_resumption,
                disfluency_meta=disfluency_meta,
                rag_meta=rag_meta,
            )

        # Determine actual spoken reply to record in telemetry and dialogue history
        if self.stream_tts:
            recorded_reply = stream_metrics.get("spoken_reply") or clean_reply
        else:
            recorded_reply = clean_reply

        # Finalize and log structured telemetry record
        collector.set_transcripts(transcript, recorded_reply)
        record = collector.finish(include_transcripts=False)
        if self.verbose:
            print(f"[Telemetry] Saved turn {self.turn_counter} metrics to {self.logger.log_file}")

        # Update bounded conversational history using sanitized assistant text (never leak `[interrupted]` tags)
        history_assistant_text = strip_interruption_markers(recorded_reply)
        if is_resumption and envelope is not None:
            # Track progress in the original answer, even across repeated stops.
            pending = self.resumption_engine.active_envelope
            progress = pending.spoken_reply if pending is not None else envelope.full_assistant_reply
            history_assistant_text = strip_interruption_markers(progress)
            if (envelope.spoken_reply and self.history and self.history[-1].get("role") == "assistant"
                    and self.history[-1].get("content") == strip_interruption_markers(envelope.spoken_reply)):
                self.history[-1]["content"] = history_assistant_text
            elif transcript and history_assistant_text:
                self._append_history_turn(transcript, history_assistant_text)
        elif transcript and history_assistant_text:
            history_user_text = (
                str(disfluency_meta.get("normalized_text", transcript))
                if (disfluency_meta and disfluency_meta.get("is_disfluent"))
                else transcript
            )
            tool_exchange = llm_meta.get("history_messages") or ()
            self._append_history_turn(
                history_user_text,
                history_assistant_text,
                tool_exchange=tool_exchange if not is_resumption else (),
            )

        # Timing validation: assert monotonic forward progression
        timestamps = record.timestamps_mono
        if self.stream_tts:
            # In streaming mode, playback onset can precede LLM stream completion
            ordered_events = [
                EventName.SPEECH_START,
                EventName.LAST_SPEECH_SAMPLE,
                EventName.ENDPOINT_DECISION,
                EventName.STT_START,
                EventName.STT_END,
                EventName.LLM_REQUEST_START,
                EventName.TTS_REQUEST_START,
                EventName.TTS_FIRST_CHUNK,
                EventName.PLAYBACK_ONSET,
                EventName.PLAYBACK_FINISHED,
            ]
        else:
            ordered_events = [
                EventName.SPEECH_START,
                EventName.LAST_SPEECH_SAMPLE,
                EventName.ENDPOINT_DECISION,
                EventName.STT_START,
                EventName.STT_END,
                EventName.LLM_REQUEST_START,
                EventName.LLM_FIRST_TOKEN,
                EventName.LLM_STREAM_END,
                EventName.TTS_REQUEST_START,
                EventName.TTS_FIRST_CHUNK,
                EventName.TTS_SYNTH_END,
                EventName.PLAYBACK_ONSET,
                EventName.PLAYBACK_FINISHED,
            ]
        present_events = [e for e in ordered_events if e in timestamps]
        is_strictly_ordered = all(
            timestamps[present_events[i]] <= timestamps[present_events[i + 1]]
            for i in range(len(present_events) - 1)
        )
        if self.verbose:
            if is_strictly_ordered:
                print(f"[Timing Validation] Monotonic order verified ({len(present_events)} events in forward progression).")
            else:
                print("[Timing Warning] Monotonic ordering anomaly detected!")

        if self.inject_delay_ms > 0:
            measured_queue = record.durations_ms.get("queue_stt_to_llm_ms", 0.0)
            delta_err = abs(measured_queue - self.inject_delay_ms)
            print(
                f"[Timing Validation] Injected delay: {self.inject_delay_ms:.1f} ms | "
                f"Measured queue: {measured_queue:.1f} ms (Delta: {delta_err:.2f} ms)"
            )

        # Legacy half-duplex buffer settle pause only needed when no persistent duplex capture runs
        if active_session_backend is None or not active_session_backend.supports_capture():
            time.sleep(0.1)
        return True

    def loop(self) -> None:
        """Run the interactive conversation until interrupted or exited, releasing audio on exit."""
        try:
            backend = (
                self.ensure_audio_backend(start=True)
                if (self.persistent_audio and self.stream_tts) or self.session_backend is not None
                else None
            )
            self.ensure_ambient_calibration(active_backend=backend)
            while True:
                continue_loop = self.run_turn()
                if not continue_loop:
                    break
        except KeyboardInterrupt:
            print("\n\n[Coordinator] Keyboard interrupt received. Exiting.")
        finally:
            self.close()
            print("Voice Agent session ended cleanly. Goodbye!")


LAUNCHER_ACTION_LIVE = "live"
LAUNCHER_ACTION_TRANSCRIBE = "transcribe"
LAUNCHER_ACTION_QUIT = "quit"


def get_launcher_items(has_transcribed: bool = False) -> list[tuple[str, str]]:
    """Return ordered (label, action) choices for the VoiceAgent launcher menu."""
    transcribe_label = (
        "Transcribe Another Audio File" if has_transcribed else "Audio File Transcription"
    )
    return [
        ("Live Voice Agent", LAUNCHER_ACTION_LIVE),
        (transcribe_label, LAUNCHER_ACTION_TRANSCRIBE),
        ("Quit", LAUNCHER_ACTION_QUIT),
    ]


def render_menu_lines(
    items: list[tuple[str, str]],
    active_index: int,
    title: str = "VoiceAgent Launcher",
    ansi_highlight: bool = True,
    compact: bool = False,
) -> list[str]:
    """Render visual menu lines with the active row highlighted."""
    lines = [
        "=" * 72,
        f" {title}",
        "=" * 72,
    ]
    if compact:
        lines = [f"  {title}", ""]
    for idx, (label, _action) in enumerate(items, start=1):
        is_active = (idx - 1) == active_index
        if is_active:
            if ansi_highlight:
                lines.append(f"  \033[1;7;96m ❯ {idx}. {label:<34} \033[0m")
            else:
                lines.append(f"  ❯ {idx}. {label}")
        else:
            lines.append(f"    {idx}. {label}")
    lines.append("" if compact else "-" * 72)
    if ansi_highlight:
        lines.append("  ↑/↓ move  |  Enter confirm  |  Ctrl+C quit")
    else:
        lines.append("  Enter option number (no default) and press Enter, or 'q' to quit")
    return lines


def read_posix_menu_key(
    read_byte: Callable[[], bytes],
    has_pending: Callable[[float], bool],
) -> str:
    """Decode single keypress or ANSI escape arrow sequence from a raw file descriptor."""
    ch = read_byte()
    if not ch or ch == b"\x04":
        return "EOF"
    if ch == b"\x03":
        return "CTRL_C"
    if ch in (b"\r", b"\n"):
        return "ENTER"
    if ch == b" ":
        return "SPACE"
    if ch in (b"k", b"K", b"w", b"W"):
        return "UP"
    if ch in (b"j", b"J", b"s", b"S", b"\t"):
        return "DOWN"
    if ch in (b"q", b"Q"):
        return "QUIT"
    if b"1" <= ch <= b"9":
        return f"DIGIT:{int(ch.decode('ascii')) - 1}"
    if ch == b"\x1b":
        if not has_pending(0.05):
            return "ESC"
        nxt = read_byte()
        if nxt in (b"[", b"O"):
            seq_end = b""
            for _ in range(8):
                if not has_pending(0.05):
                    break
                part = read_byte()
                if not part:
                    break
                seq_end = part
                if part.isalpha() or part == b"~":
                    break
            if seq_end in (b"A", b"Z"):
                return "UP"
            if seq_end == b"B":
                return "DOWN"
        return "OTHER"
    return "OTHER"


def _can_use_posix_raw_menu(input_stream: TextIO, output_stream: TextIO) -> bool:
    """Check whether both I/O streams back an interactive POSIX TTY with termios."""
    if sys.platform == "win32":
        return False
    try:
        if not (input_stream.isatty() and output_stream.isatty()):
            return False
        input_stream.fileno()
        import termios  # noqa: F401
        import tty  # noqa: F401
        return True
    except (OSError, ValueError, ImportError, AttributeError):
        return False


@contextmanager
def _posix_raw_cbreak(
    input_stream: TextIO,
    *,
    hide_cursor: bool = False,
    output_stream: TextIO | None = None,
) -> Generator[int, None, None]:
    """Enter raw POSIX cbreak mode (passing Ctrl+C as 0x03) and restore termios in finally."""
    if sys.platform == "win32":
        raise OSError("Raw terminal mode requires POSIX.")
    import termios
    import tty

    fd = input_stream.fileno()
    old_attrs = termios.tcgetattr(fd)
    if hide_cursor and output_stream is not None:
        output_stream.write("\033[?25l")
        output_stream.flush()
    try:
        tty.setcbreak(fd, termios.TCSADRAIN)
        cbreak_attrs = termios.tcgetattr(fd)
        cbreak_attrs[3] = int(cbreak_attrs[3]) & ~(termios.ISIG | termios.IEXTEN)
        termios.tcsetattr(fd, termios.TCSADRAIN, cbreak_attrs)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        if hide_cursor and output_stream is not None:
            output_stream.write("\033[?25h\n")
            output_stream.flush()


def normalize_wake_phrase(phrase: str) -> str:
    """Normalize a wake phrase into lowercase single-spaced words."""
    return " ".join(re.sub(r"[^\w\s]", " ", phrase.lower()).split())


def parse_wake_word_utterance(transcript: str, wake_word: str) -> tuple[bool, str]:
    """Match `wake_word` at word boundaries and return `(matched, trailing_command)`."""
    wake_tokens = normalize_wake_phrase(wake_word).split()
    if not wake_tokens:
        return True, transcript.strip()
    if not transcript.strip():
        return False, ""

    pattern = r"\b" + r"[\s,.:;!?-]+".join(re.escape(tok) for tok in wake_tokens) + r"\b"
    match = re.search(pattern, transcript, flags=re.IGNORECASE)
    if match is None:
        return False, ""
    trailing = transcript[match.end() :].lstrip(" \t\n,.:;!?-").strip()
    return True, trailing


def wait_for_ptt_trigger(
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] = print,
    wake_event: threading.Event | None = None,
) -> bool:
    """Block until user triggers Push-to-Talk (Space/Enter), quits, or wake_event fires."""
    in_s = input_stream if input_stream is not None else sys.stdin
    out_s = output_stream if output_stream is not None else sys.stdout

    if input_fn is None and _can_use_posix_raw_menu(in_s, out_s):
        output_fn("\033[1;36m🎙️ [Push-to-Talk] Press Space or Enter to speak (q/Esc to quit)...\033[0m")
        with _posix_raw_cbreak(in_s) as fd:
            while True:
                if wake_event is not None:
                    while not select.select([fd], [], [], 0.1)[0]:
                        if wake_event.is_set():
                            return False
                key = read_posix_menu_key(
                    lambda: os.read(fd, 1),
                    lambda timeout_sec: bool(select.select([fd], [], [], timeout_sec)[0]),
                )
                if key in ("SPACE", "ENTER"):
                    return True
                if key in ("QUIT", "ESC", "EOF"):
                    return False
                if key == "CTRL_C":
                    raise KeyboardInterrupt

    reader = input_fn if input_fn is not None else input
    while True:
        try:
            raw = reader("🎙️ [Push-to-Talk] Press Enter (or Space+Enter) to speak, 'q' to quit: ")
        except EOFError:
            return False
        cleaned = raw.strip().lower()
        if cleaned in ("q", "quit", "exit"):
            return False
        if cleaned == "" or raw == " ":
            return True
        output_fn("Press Enter (or Space) to start recording, or 'q' to quit.")


@contextmanager
def _ptt_stop_watcher(
    stop_event: threading.Event,
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> Generator[None, None, None]:
    """Allow a second Space/Enter press on TTYs to conclude a Push-to-Talk turn early."""
    in_s = input_stream if input_stream is not None else sys.stdin
    out_s = output_stream if output_stream is not None else sys.stdout
    if not _can_use_posix_raw_menu(in_s, out_s):
        yield
        return

    done = threading.Event()

    def _watch() -> None:
        try:
            with _posix_raw_cbreak(in_s) as fd:
                while not done.is_set() and not stop_event.is_set():
                    ready, _, _ = select.select([fd], [], [], 0.05)
                    if not ready or done.is_set():
                        continue
                    key = read_posix_menu_key(
                        lambda: os.read(fd, 1),
                        lambda timeout_sec: bool(select.select([fd], [], [], timeout_sec)[0]),
                    )
                    if key in ("SPACE", "ENTER", "QUIT", "ESC", "EOF", "CTRL_C"):
                        stop_event.set()
                        break
        except Exception:
            pass

    watcher = threading.Thread(target=_watch, daemon=True, name="PTT-StopWatcher")
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join(timeout=0.5)


def _interactive_arrow_select_posix(
    items: list[tuple[str, str]],
    title: str,
    input_stream: TextIO,
    output_stream: TextIO,
    compact: bool = False,
) -> str:
    """Run raw cbreak arrow-key selector, always restoring termios state & cursor in finally."""
    active_idx = 0
    lines = render_menu_lines(items, active_idx, title=title, ansi_highlight=True, compact=compact)

    output_stream.write("\n".join(lines) + "\n")
    output_stream.flush()

    def _redraw() -> None:
        nonlocal lines
        lines = render_menu_lines(items, active_idx, title=title, ansi_highlight=True, compact=compact)
        buf = [f"\033[{len(lines)}A"]
        for line in lines:
            buf.append(f"\r\033[2K{line}\n")
        output_stream.write("".join(buf))
        output_stream.flush()

    try:
        with _posix_raw_cbreak(input_stream, hide_cursor=True, output_stream=output_stream) as fd:
            def _read_byte() -> bytes:
                return os.read(fd, 1)

            def _has_pending(timeout_sec: float) -> bool:
                ready, _, _ = select.select([fd], [], [], timeout_sec)
                return bool(ready)

            while True:
                key = read_posix_menu_key(_read_byte, _has_pending)
                if key == "UP":
                    active_idx = (active_idx - 1) % len(items)
                    _redraw()
                elif key == "DOWN":
                    active_idx = (active_idx + 1) % len(items)
                    _redraw()
                elif key.startswith("DIGIT:"):
                    digit_idx = int(key.split(":", 1)[1])
                    if 0 <= digit_idx < len(items):
                        active_idx = digit_idx
                        _redraw()
                elif key == "ENTER":
                    return items[active_idx][1]
                elif key in ("CTRL_C", "EOF", "QUIT", "ESC"):
                    return LAUNCHER_ACTION_QUIT
    except KeyboardInterrupt:
        return LAUNCHER_ACTION_QUIT


def _fallback_numeric_menu(
    items: list[tuple[str, str]],
    title: str,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    compact: bool = False,
) -> str:
    """Non-TTY numeric selector with explicit choice validation (no blind default Enter)."""
    for line in render_menu_lines(items, active_index=-1, title=title, ansi_highlight=False, compact=compact):
        output_fn(line)

    n = len(items)
    while True:
        try:
            raw = input_fn(f"Select option [1-{n}] ('q' to quit): ")
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return LAUNCHER_ACTION_QUIT

        choice = raw.strip().lower()
        if not choice:
            output_fn(f"Please enter a number between 1 and {n} (or 'q' to quit).")
            continue
        if choice in ("q", "quit", "exit"):
            return LAUNCHER_ACTION_QUIT
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < n:
                return items[idx][1]
        output_fn(f"Invalid selection {raw!r}. Enter 1-{n} or 'q'.")


def interactive_menu_select(
    items: list[tuple[str, str]],
    title: str = "VoiceAgent Launcher",
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    compact: bool = False,
) -> str:
    """Select an option via raw arrow keys on POSIX TTYs, or validated numeric input otherwise."""
    in_s = input_stream if input_stream is not None else sys.stdin
    out_s = output_stream if output_stream is not None else sys.stdout

    if input_fn is None and output_fn is None and _can_use_posix_raw_menu(in_s, out_s):
        return _interactive_arrow_select_posix(items, title, in_s, out_s, compact)

    return _fallback_numeric_menu(
        items,
        title,
        compact=compact,
        input_fn=input_fn if input_fn is not None else input,
        output_fn=output_fn if output_fn is not None else print,
    )


def _create_coordinator_from_args(
    args: argparse.Namespace,
    *,
    active_kb_source: str | None = None,
) -> VoiceAgentCoordinator:
    """Instantiate Live VoiceAgentCoordinator from parsed CLI arguments."""
    kb_target = active_kb_source if active_kb_source is not None else getattr(args, "kb", None)
    use_last = False if kb_target is not None else bool(getattr(args, "use_last_transcript", False))
    return VoiceAgentCoordinator(
        piper_model_path=getattr(args, "piper_model", DEFAULT_PIPER_MODEL),
        silence_threshold_ms=args.silence_ms,
        pre_roll_ms=args.pre_roll_ms,
        max_history_turns=args.max_history_turns,
        inject_delay_ms=args.inject_delay_ms,
        stream_tts=args.stream_tts,
        stream_stt=args.stream_stt,
        phrase_tts=args.phrase_tts,
        dynamic_turn_prediction=args.dynamic_endpointing,
        listen_timeout_sec=args.listen_timeout_sec,
        enable_barge_in=args.barge_in,
        interruption_watermark_ms=args.interruption_watermark_ms,
        interruption_prob_threshold=args.interruption_threshold,
        enable_ducking=args.ducking,
        ducking_gain=args.ducking_gain,
        ducking_ramp_ms=args.ducking_ramp_ms,
        unducking_ramp_ms=args.unducking_ramp_ms,
        barge_in_watermark_ms=args.barge_in_watermark_ms,
        enable_lexical_backchannel=args.lexical_backchannel,
        anchor_word_count=args.anchor_word_count,
        disfluency_mode=args.disfluency_mode,
        force_webrtc=args.force_webrtc,
        warm_llm=not getattr(args, "no_warm_llm", False),
        persistent_audio=getattr(args, "persistent_audio", True),
        calibrate_ambient=getattr(args, "ambient_calibration", True),
        min_rms=getattr(args, "min_rms", None),
        wake_word=getattr(args, "wake_word", None),
        ptt=getattr(args, "ptt", False),
        enable_tools=getattr(args, "tools", True),
        kb_path=kb_target,
        use_last_transcript=use_last,
        verbose=args.verbose,
        compact=getattr(args, "compact", False),
    )


def run_launcher_loop(
    live_runner: Callable[[], None],
    transcribe_runner: Callable[[], bool],
    menu_selector: Callable[[list[tuple[str, str]]], str] | None = None,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Interactive mode launcher loop returning to menu after file transcription until Quit/Ctrl+C."""
    selector = (
        menu_selector
        if menu_selector is not None
        else (lambda items: interactive_menu_select(items, title="VoiceAgent Launcher"))
    )
    has_transcribed = False
    try:
        while True:
            items = get_launcher_items(has_transcribed=has_transcribed)
            action = selector(items)
            if action == LAUNCHER_ACTION_LIVE:
                live_runner()
                return 0
            if action == LAUNCHER_ACTION_TRANSCRIBE:
                try:
                    did_transcribe = transcribe_runner()
                except AudioIngestionError as err:
                    output_fn(f"Error: {err}")
                    did_transcribe = False
                if did_transcribe:
                    has_transcribed = True
                continue
            output_fn("VoiceAgent Launcher exited cleanly.")
            return 0
    except KeyboardInterrupt:
        output_fn("\nVoiceAgent Launcher exited cleanly.")
        return 0


def run_menu_self_tests() -> bool:
    """Automated Stage 23.6 verification: PTY arrow-key termios, non-TTY validation, loop & CLI flags."""
    if sys.platform == "win32":
        raise OSError("Menu self-tests require POSIX terminal support.")
    import pty
    import subprocess
    import tempfile
    import termios
    import threading
    from transcribe_file import _synth_piper_wav

    print("=" * 72)
    print(" Stage 23.6: Arrow-Key Launcher Menu & Loop-Back Verification")
    print("=" * 72)

    # Test 1: Highlight order & arrow-key state transitions
    init_items = get_launcher_items(has_transcribed=False)
    assert [x[0] for x in init_items] == [
        "Live Voice Agent",
        "Audio File Transcription",
        "Quit",
    ]
    init_render = render_menu_lines(init_items, active_index=0, ansi_highlight=True)
    assert "Live Voice Agent" in init_render[3] and "❯ 1." in init_render[3]
    print("  [Pass 1/13] Startup menu highlights Live Voice Agent first.")

    # Test 2: Non-TTY fallback rejects blind empty Enter and honors explicit choices
    fallback_inputs = iter(["", "9", "abc", "2"])
    chosen_fb = interactive_menu_select(
        init_items,
        input_fn=lambda _p: next(fallback_inputs),
        output_fn=lambda _s: None,
    )
    assert chosen_fb == LAUNCHER_ACTION_TRANSCRIBE
    assert interactive_menu_select(
        init_items,
        input_fn=lambda _p: "q",
        output_fn=lambda _s: None,
    ) == LAUNCHER_ACTION_QUIT
    print("  [Pass 2/13] Non-TTY fallback rejects blind Enter & validates choices cleanly.")

    # Test 3: Real POSIX PTY termios arrow-key escape sequences & state restoration
    def _run_pty_sequence(seq: bytes) -> tuple[str, str, Any, Any]:
        master_fd, slave_fd = pty.openpty()
        orig_attrs = termios.tcgetattr(slave_fd)
        captured_out: list[bytes] = []

        def _reader() -> None:
            while True:
                try:
                    data = os.read(master_fd, 4096)
                    if not data:
                        break
                    captured_out.append(data)
                except OSError:
                    break

        t_read = threading.Thread(target=_reader, daemon=True)
        t_read.start()

        def _writer() -> None:
            try:
                os.write(master_fd, seq)
            except OSError:
                pass

        t_write = threading.Timer(0.03, _writer)
        t_write.daemon = True
        t_write.start()
        try:
            with os.fdopen(slave_fd, "r", encoding="utf-8", closefd=False) as slave_in:
                with os.fdopen(slave_fd, "w", encoding="utf-8", closefd=False) as slave_out:
                    selected = interactive_menu_select(
                        init_items,
                        input_stream=slave_in,
                        output_stream=slave_out,
                    )
            restored_attrs = termios.tcgetattr(slave_fd)
        finally:
            t_write.cancel()
            try:
                os.close(slave_fd)
            except OSError:
                pass
            try:
                os.close(master_fd)
            except OSError:
                pass
            t_read.join(timeout=0.5)
        return selected, b"".join(captured_out).decode("utf-8", errors="replace"), orig_attrs, restored_attrs

    # Check POSIX flags we toggled cleanly (ignoring macOS kernel internal high bits such as PENDIN)
    lflag_mask = termios.ECHO | termios.ICANON | termios.ISIG | termios.IEXTEN

    # 1 Down + Enter -> Audio File Transcription
    sel_down1, out_down1, a_before, a_after = _run_pty_sequence(b"\x1b[B\r")
    assert sel_down1 == LAUNCHER_ACTION_TRANSCRIBE, f"Expected transcribe after 1 Down, got {sel_down1}"
    assert (a_before[3] & lflag_mask) == (a_after[3] & lflag_mask), (
        f"termios c_lflag was not restored cleanly: {a_before[3]:#x} vs {a_after[3]:#x}"
    )
    assert "\033[?25l" in out_down1 and "\033[?25h" in out_down1, "Missing cursor hide/restore sequences"

    # 2 Down + Enter -> Quit; also Ctrl+C -> Quit with termios restored
    sel_down2, _out2, _b2, _a2 = _run_pty_sequence(b"\x1b[B\x1b[B\r")
    assert sel_down2 == LAUNCHER_ACTION_QUIT, f"Expected quit after 2 Down, got {sel_down2}"

    sel_upwrap, _out3, _b3, _a3 = _run_pty_sequence(b"\x1b[B\x1b[A\r")
    assert sel_upwrap == LAUNCHER_ACTION_LIVE, f"Expected live after Down+Up, got {sel_upwrap}"

    sel_ctrlc, _out4, b_ctrlc, a_ctrlc = _run_pty_sequence(b"\x03")
    assert sel_ctrlc == LAUNCHER_ACTION_QUIT and (b_ctrlc[3] & lflag_mask) == (a_ctrlc[3] & lflag_mask)
    print("  [Pass 3/13] Real PTY termios ↑/↓ sequences, Ctrl+C & echo restoration verified.")

    # Test 4: Launcher loop transitions (Transcription -> 'Transcribe Another Audio File' -> Quit)
    seen_labels: list[list[str]] = []
    menu_script = iter([LAUNCHER_ACTION_TRANSCRIBE, LAUNCHER_ACTION_TRANSCRIBE, LAUNCHER_ACTION_QUIT])
    runs = {"transcribe": 0, "live": 0}

    def _fake_selector(items: list[tuple[str, str]]) -> str:
        seen_labels.append([lbl for lbl, _act in items])
        return next(menu_script)

    def _fake_transcribe() -> bool:
        runs["transcribe"] += 1
        return True

    def _fake_live() -> None:
        runs["live"] += 1

    rc = run_launcher_loop(
        live_runner=_fake_live,
        transcribe_runner=_fake_transcribe,
        menu_selector=_fake_selector,
        output_fn=lambda _s: None,
    )
    assert rc == 0 and runs["transcribe"] == 2 and runs["live"] == 0
    assert seen_labels[0][1] == "Audio File Transcription"
    assert seen_labels[1][1] == "Transcribe Another Audio File"
    assert seen_labels[2][1] == "Transcribe Another Audio File"
    print("  [Pass 4/13] Launcher loop-back transition (`Transcribe Another Audio File` -> Quit) verified.")

    # Test 5: Direct `run_agent.py --transcribe PATH` bypass CLI verification
    with tempfile.TemporaryDirectory(prefix="stage23_6_cli_") as td:
        wav_p = Path(td) / "agent_cli_bypass.wav"
        _synth_piper_wav(wav_p, [("Bypassing launcher menu straight into file transcription.", 0.3)])
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--transcribe",
                str(wav_p),
                "--no-save-prompt",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 0, f"run_agent.py --transcribe failed:\n{proc.stderr}\n{proc.stdout}"
        assert "file transcription" in proc.stdout.lower(), f"Missing transcript:\n{proc.stdout}"
        assert "VoiceAgent Launcher" not in proc.stdout
    print("  [Pass 5/13] `run_agent.py --transcribe PATH` bypass verified.")

    # Test 6: Conflict check for --live + --transcribe
    bad_proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--live", "--transcribe"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert bad_proc.returncode != 0
    print("  [Pass 6/13] Conflicting `--live --transcribe` cleanly rejected.")

    # Test 7: Startup Ollama [4/4] pre-warm fails soft without crashing Coordinator initialization
    coord_soft = VoiceAgentCoordinator(
        ollama_endpoint="http://127.0.0.1:19999/api/chat",
        warm_llm=True,
    )
    assert coord_soft is not None
    print("  [Pass 7/13] Ollama [4/4] warmup soft-fallback verified on unreachable endpoint.")

    # Test 8: Interruption markers are stripped cleanly before LLM history and Piper TTS
    assert strip_interruption_markers("I'll start dancing with— [interrupted]") == "I'll start dancing with"
    assert strip_interruption_markers("[interrupted before speaking]") == ""
    assert sanitize_text_for_tts("I can't explain that— [interrupted]") == "I can't explain that"
    print("  [Pass 8/13] Interruption tag sanitization for LLM history & TTS verified.")

    # Test 9: Stage 24.1 Session-persistent AudioBackend lifecycle across turns & Ctrl+C teardown
    class _SpyAudioBackend(AudioBackend):
        def __init__(self) -> None:
            self.running = False
            self.closed = False
            self.start_calls = 0
            self.stop_calls = 0
            self.close_calls = 0

        def start(self) -> None:
            self.running = True
            self.start_calls += 1

        def stop(self) -> None:
            self.running = False
            self.stop_calls += 1

        def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
            return len(audio)

        def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
            return np.zeros(num_samples, dtype=np.float32)

        def mic_available(self) -> int:
            return 0

        def clear_playback(self, fade_ms: float = 12.0) -> None:
            pass

        def clear_capture(self) -> None:
            pass

        def playback_queued(self) -> int:
            return 0

        def is_running(self) -> bool:
            return self.running

        def get_name(self) -> str:
            return "SpyAudioBackend"

        def close(self) -> None:
            self.closed = True
            self.close_calls += 1

    spy = _SpyAudioBackend()
    for _turn in range(3):
        with active_audio_session(spy, keep_open=True):
            assert spy.is_running()
        assert spy.close_calls == 0 and not spy.closed, "Persistent session must not close between turns!"
    assert spy.start_calls == 3 and spy.stop_calls == 3 and spy.close_calls == 0

    # Continuous running session keeps start_calls == 1 and stop_calls == 0 across turns
    spy_cont = _SpyAudioBackend()
    spy_cont.start()
    for _turn in range(3):
        with active_audio_session(spy_cont, keep_open=True):
            assert spy_cont.is_running()
        assert spy_cont.is_running()
    assert spy_cont.start_calls == 1 and spy_cont.stop_calls == 0 and spy_cont.close_calls == 0

    # Verify listen_and_endpoint reads directly from active shared AudioBackend without closing it
    class _SpyCaptureBackend(_SpyAudioBackend):
        def __init__(self, frames: list[np.ndarray], frame_delay: float = 0.0) -> None:
            super().__init__()
            self._frames = list(frames)
            self._idx = 0
            self._frame_delay = frame_delay

        def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
            if self._frame_delay > 0.0:
                time.sleep(self._frame_delay)
            if self._idx < len(self._frames):
                f = self._frames[self._idx]
                self._idx += 1
                return f
            return np.zeros(num_samples, dtype=np.float32)

    cap_voice = load_piper_voice(DEFAULT_PIPER_MODEL)
    cap_chunks = list(cap_voice.synthesize("Hello there."))
    cap_pcm = np.concatenate([c.audio_float_array for c in cap_chunks])
    cap_16k = resample_to_16k(cap_pcm, cap_voice.config.sample_rate)
    cap_frames = [cap_16k[i : i + FRAME_SIZE] for i in range(0, len(cap_16k) - FRAME_SIZE, FRAME_SIZE)]
    cap_frames.extend([np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(25)])
    spy_cap = _SpyCaptureBackend(cap_frames)
    spy_cap.start()
    cap_vad = SileroVAD(DEFAULT_VAD_MODEL)
    cap_res = listen_and_endpoint(
        vad=cap_vad,
        silence_threshold_ms=500.0,
        listen_timeout_sec=3.0,
        audio_backend=spy_cap,
        keep_backend_open=True,
    )
    assert cap_res is not None and len(cap_res[0]) > 0
    assert spy_cap.is_running() and spy_cap.start_calls == 1 and spy_cap.stop_calls == 0 and spy_cap.close_calls == 0

    coord_p = VoiceAgentCoordinator(persistent_audio=True, audio_backend=spy)
    assert coord_p.ensure_audio_backend() is spy
    coord_p.close()
    assert spy.close_calls == 1 and spy.closed
    coord_p.close()  # Idempotent second close must be safe
    assert spy.close_calls == 1

    # Verify Ctrl+C inside coordinator.loop() triggers close() cleanly
    class _InterruptCoordinator(VoiceAgentCoordinator):
        def run_turn(self) -> bool:
            raise KeyboardInterrupt

    spy_interrupt = _SpyAudioBackend()
    coord_int = _InterruptCoordinator(persistent_audio=True, audio_backend=spy_interrupt)
    coord_int.loop()
    assert coord_int.ambient_profile is not None and coord_int.min_rms is not None
    assert spy_interrupt.close_calls == 1 and spy_interrupt.closed, "Ctrl+C did not release session AudioBackend!"
    print("  [Pass 9/13] Session-persistent AudioBackend lifecycle & continuous capture routing verified.")

    # Test 10: Stage 24.4 Wake-Word Phrase Matching, Inline Extraction & Idle Dispatch
    assert parse_wake_word_utterance("Hey, agent!", "hey agent") == (True, "")
    assert parse_wake_word_utterance("Hey agent, tell me a joke.", "hey agent") == (True, "tell me a joke.")
    assert parse_wake_word_utterance("The secret agent arrived.", "hey agent") == (False, "")

    coord_ww = VoiceAgentCoordinator(wake_word="hey assistant", stream_stt=False)
    mock_transcripts = iter([
        ("talking about the weather", 12.0, "mock-stt"),
        ("Hey assistant, what time is it?", 15.0, "mock-stt"),
        ("hey assistant", 11.0, "mock-stt"),
    ])
    mock_wav = np.ones(FRAME_SIZE * 4, dtype=np.float32) * 0.05
    ww_inline = coord_ww.await_wake_word_or_command(
        listen_fn=lambda **_kw: (mock_wav, {"audio_duration_sec": 0.128, "endpoint_delay_ms": 0.0}),
        transcribe_fn=lambda _audio: next(mock_transcripts),
    )
    assert ww_inline is not None and ww_inline[0] == "INLINE" and ww_inline[1] == "what time is it?"
    ww_trig = coord_ww.await_wake_word_or_command(
        listen_fn=lambda **_kw: (mock_wav, {"audio_duration_sec": 0.128, "endpoint_delay_ms": 0.0}),
        transcribe_fn=lambda _audio: next(mock_transcripts),
    )
    assert ww_trig is not None and ww_trig[0] == "TRIGGERED" and ww_trig[1] is None

    bad_mode_proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--wake-word", "hey agent", "--ptt"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert bad_mode_proc.returncode != 0
    print("  [Pass 10/13] Wake-word detection, inline command extraction & --ptt conflict guard verified.")

    # Test 11: Stage 24.4 Push-to-Talk Space/Enter Trigger (Fallback & Real PTY) + stop_event
    fb_ptt = iter(["invalid", " ", "", "q"])
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb_ptt), output_fn=lambda _s: None) is True
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb_ptt), output_fn=lambda _s: None) is True
    assert wait_for_ptt_trigger(input_fn=lambda _p: next(fb_ptt), output_fn=lambda _s: None) is False

    def _run_pty_ptt(seq: bytes) -> bool:
        m_fd, s_fd = pty.openpty()
        orig_a = termios.tcgetattr(s_fd)
        s_in = os.fdopen(s_fd, "r", buffering=1, closefd=False)
        s_out = os.fdopen(s_fd, "w", buffering=1, closefd=False)

        def _send() -> None:
            try:
                os.write(m_fd, seq)
            except OSError:
                pass

        t_send = threading.Timer(0.03, _send)
        t_send.start()
        try:
            res = wait_for_ptt_trigger(input_stream=s_in, output_stream=s_out, output_fn=lambda _s: None)
            restored_a = termios.tcgetattr(s_fd)
            assert (orig_a[3] & lflag_mask) == (restored_a[3] & lflag_mask), "PTT did not restore termios state!"
            return res
        finally:
            t_send.cancel()
            s_in.close()
            s_out.close()
            os.close(m_fd)
            os.close(s_fd)

    assert _run_pty_ptt(b" ") is True
    assert _run_pty_ptt(b"\r") is True
    assert _run_pty_ptt(b"q") is False

    ptt_stop_evt = threading.Event()
    ptt_frames = list(cap_frames[:12])
    ptt_spy = _SpyCaptureBackend(ptt_frames, frame_delay=0.01)
    ptt_spy.start()
    threading.Timer(0.18, ptt_stop_evt.set).start()
    ptt_cap = listen_and_endpoint(
        vad=cap_vad,
        silence_threshold_ms=2000.0,
        listen_timeout_sec=3.0,
        audio_backend=ptt_spy,
        keep_backend_open=True,
        stop_event=ptt_stop_evt,
    )
    assert ptt_cap is not None and 0 < len(ptt_cap[0]) < 35 * FRAME_SIZE
    print("  [Pass 11/13] Push-to-Talk Space/Enter triggers, PTY termios restoration & early stop verified.")

    # Test 12: Negation-Safe Voice Session Exit & Reset Command Classification
    for cmd_phrase in (
        "Exit.",
        "Ok ok, done, exit.",
        "Alright, thank you, goodbye!",
        "No more questions, bye.",
        "Please shut down now.",
        "Stop listening.",
        "Okay I'm done, quit.",
    ):
        assert classify_session_control_command(cmd_phrase) == "exit", f"Expected exit for {cmd_phrase!r}"

    for reset_phrase in (
        "Reset conversation.",
        "Okay please clear history now.",
        "Reset.",
    ):
        assert classify_session_control_command(reset_phrase) == "reset", f"Expected reset for {reset_phrase!r}"

    for non_cmd in (
        "Don't exit yet.",
        "Do not quit now.",
        "Wait, never exit.",
        "What does exit code 1 mean?",
        "Explain the exit ramp sign.",
        "Write an exit interview email.",
        "How do I reset my router?",
        "Okay, we're done with Mars.",
    ):
        assert classify_session_control_command(non_cmd) == "none", f"False control hit on {non_cmd!r}"
    print("  [Pass 12/13] Negation-safe voice exit & reset command classifier verified.")

    # Test 13: Carryover Continuer Filter (late "Yeah." in carryover must not spawn an LLM turn)

    class _CarryoverSpyBackend(AudioBackend):
        def __init__(self) -> None:
            self.running = False
            self.closed = False
            self.mic_queue: list[np.ndarray] = []

        def start(self) -> None:
            self.running = True

        def stop(self) -> None:
            self.running = False

        def close(self) -> None:
            self.running = False
            self.closed = True

        def is_running(self) -> bool:
            return self.running

        def get_name(self) -> str:
            return "CarryoverSpyBackend"

        def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
            return len(audio)

        def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
            if blocking:
                time.sleep(0.002)
            if self.mic_queue:
                return self.mic_queue.pop(0)
            return np.zeros(num_samples, dtype=np.float32)

        def mic_available(self) -> int:
            return FRAME_SIZE if self.mic_queue else 0

        def playback_queued(self) -> int:
            return 0

        def clear_playback(self, fade_ms: float = 12.0) -> None:
            pass

        def clear_capture(self) -> None:
            self.mic_queue.clear()

    _pv = load_piper_voice(DEFAULT_PIPER_MODEL)
    _yeah_raw = np.concatenate([c.audio_float_array for c in _pv.synthesize("Yeah.")])
    _yeah_16k = resample_to_16k(_yeah_raw, _pv.config.sample_rate)
    _sil_pre = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(3)]
    _sil_tail = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(28)]
    _yeah_speech = [
        _yeah_16k[i : i + FRAME_SIZE]
        for i in range(0, len(_yeah_16k) - FRAME_SIZE + 1, FRAME_SIZE)
    ]
    _yeah_frames = _sil_pre + _yeah_speech + _sil_tail

    with tempfile.TemporaryDirectory(prefix="carryover_guard_") as _cg_td:
        _cg_log = Path(_cg_td) / "events.jsonl"
        _cg_backend = _CarryoverSpyBackend()
        _cg_coord = VoiceAgentCoordinator(
            stream_tts=True,
            stream_stt=False,
            persistent_audio=True,
            audio_backend=_cg_backend,
            calibrate_ambient=False,
            min_rms=0.002,
            warm_llm=False,
        )
        _cg_coord.logger = LatencyLogger(log_file=_cg_log)
        _pipeline_calls: list[str] = []
        _orig_exec = _cg_coord.streaming_pipeline.execute_turn

        def _spy_exec(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _pipeline_calls.append("called")
            t_now = time.perf_counter()
            return {
                "assistant_reply": "Sure, noted.",
                "spoken_reply": "Sure, noted.",
                "t_llm_start": t_now,
                "t_llm_first_token": t_now,
                "t_llm_stream_end": t_now,
                "t_tts_request_start": t_now,
                "t_tts_first_chunk": t_now,
                "t_tts_synth_end": t_now,
                "t_playback_onset": t_now,
                "t_playback_finished": t_now,
                "ttfa_ms": 10.0,
                "chunks_synthesized": 1,
                "chunks_played": 1,
                "audio_duration_sec": 0.5,
                "llm_meta": {},
            }

        assert _orig_exec is not None
        _cg_coord.streaming_pipeline.execute_turn = _spy_exec  # type: ignore[method-assign]
        try:
            _cg_coord.resumption_engine.capture_interruption(
                turn_id=1,
                full_reply="Space exploration began with Sputnik.",
                spoken_reply="Space exploration began",
                interruption_type="acoustic_sustained_barge_in",
            )
            # Case A: Carryover "Yeah." -> must NOT call LLM pipeline & must keep resumption envelope
            _cg_coord.carryover_audio_frames = list(_yeah_frames)
            assert _cg_coord.run_turn() is True
            assert len(_pipeline_calls) == 0, f"Carryover continuer hit LLM pipeline: {_pipeline_calls}"
            assert len(_cg_coord.history) == 0, "Carryover continuer must not pollute history"
            assert _cg_coord.resumption_engine.active_envelope is not None
            cg_records = [json.loads(line) for line in _cg_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert cg_records and cg_records[-1]["metadata"].get("carryover_continuer_filtered") is True

            # Case B: Fresh non-carryover "Yeah." (e.g. answering a question) -> still dispatches normally
            _cg_backend.mic_queue = list(_yeah_frames)
            assert _cg_coord.run_turn() is True
            assert len(_pipeline_calls) == 1, "Fresh non-carryover 'Yeah.' should still reach LLM pipeline"
        finally:
            _cg_coord.close()
    print("  [Pass 13/13] Carryover continuer guard (blocks carryover 'Yeah.', preserves fresh turns) verified.")

    print("=" * 72)
    print("  >>> ALL 13 STAGE 23.6 / 24 LAUNCHER & ACTIVATION TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local conversational VoiceAgent.")
    parser.add_argument(
        "--silence-ms",
        type=float,
        default=800.0,
        help="silence duration in milliseconds to declare turn completion (default: 800 ms)",
    )
    parser.add_argument(
        "--pre-roll-ms",
        type=float,
        default=300.0,
        help="audio pre-roll in milliseconds (default: 300 ms)",
    )
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=3,
        help="maximum dialogue turns retained in memory (default: 3)",
    )
    parser.add_argument(
        "--inject-delay-ms",
        type=float,
        default=0.0,
        help="inject artificial queue delay in milliseconds to validate timing instrumentation",
    )
    parser.add_argument(
        "--stream-tts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable overlapped streaming sentence-chunked TTS (default: True; pass --no-stream-tts for baseline sequential mode)",
    )
    parser.add_argument(
        "--stream-stt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable overlapped rolling chunked STT during speech capture (default: True; pass --no-stream-stt for batch mode)",
    )
    parser.add_argument(
        "--phrase-tts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable ultra-low latency phrase-level TTS streaming (3-5 words) (default: True; pass --no-phrase-tts for sentence chunking)",
    )
    parser.add_argument(
        "--dynamic-endpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable dynamic syntactic/prosodic turn prediction to reduce silence cutoff to 288 ms (default: True)",
    )
    parser.add_argument(
        "--listen-timeout-sec",
        type=float,
        default=20.0,
        help="inactivity timeout in seconds before ending session if no speech is detected (default: 20s)",
    )
    parser.add_argument(
        "--barge-in",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable full-duplex live barge-in / interruption detection during speech playback (default: True)",
    )
    parser.add_argument(
        "--interruption-watermark-ms",
        type=float,
        default=96.0,
        help="minimum contiguous speech duration in milliseconds to qualify an interruption and reject transient clicks (default: 96 ms)",
    )
    parser.add_argument(
        "--interruption-threshold",
        type=float,
        default=0.62,
        help="Silero VAD speech probability threshold for barge-in interruption (default: 0.62)",
    )
    parser.add_argument(
        "--ducking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable dynamic audio ducking during speech interruption evaluation (default: True)",
    )
    parser.add_argument(
        "--ducking-gain",
        type=float,
        default=0.25,
        help="playback gain multiplier while ducked for interruption evaluation (default: 0.25 = 25%% volume)",
    )
    parser.add_argument(
        "--ducking-ramp-ms",
        type=float,
        default=50.0,
        help="ducking ramp duration in milliseconds (default: 50.0 ms)",
    )
    parser.add_argument(
        "--unducking-ramp-ms",
        type=float,
        default=100.0,
        help="unducking ramp duration in milliseconds (default: 100.0 ms)",
    )
    parser.add_argument(
        "--barge-in-watermark-ms",
        type=float,
        default=650.0,
        help="maximum sustained speech ceiling (ms) before acoustic barge-in abort (default: 650 ms, paired with 320 ms progressive micro-STT peek)",
    )
    parser.add_argument(
        "--lexical-backchannel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable micro-STT burst classification for backchannels (uh-huh, yeah) vs abort commands (default: True)",
    )
    parser.add_argument(
        "--anchor-word-count",
        type=int,
        default=5,
        help="fallback rewind when no nearby sentence or clause is available (1–6 words, default: 5)",
    )
    parser.add_argument(
        "--disfluency-mode",
        type=str,
        choices=["normalize", "steering", "hybrid", "off"],
        default="normalize",
        help="conversational self-correction & disfluency resolution mode (default: normalize)",
    )
    parser.add_argument(
        "--force-webrtc",
        action="store_true",
        default=False,
        help="force cross-platform WebRTC AEC3 software echo cancellation backend instead of macOS CoreAudio VPIO",
    )
    parser.add_argument(
        "--persistent-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep a single initialized AudioBackend session open across turns (default: True)",
    )
    parser.add_argument(
        "--ambient-calibration",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="calibrate ~300 ms ambient room noise at startup for adaptive RMS gating (default: True)",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=None,
        help="explicit minimum RMS speech gate (skips startup calibration when specified)",
    )
    parser.add_argument(
        "--wake-word",
        type=str,
        default=None,
        help="optional wake phrase (e.g. 'hey agent') gating idle listening before LLM turns",
    )
    parser.add_argument(
        "--ptt",
        action="store_true",
        default=False,
        help="enable Push-to-Talk mode activated via Space or Enter instead of continuous idle listening",
    )
    parser.add_argument(
        "--tools",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable built-in allowlisted local utility tools & spoken-confirmed macOS actions (default: True)",
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--compact", action="store_true",
        help="show concise conversation and transcription output without timing scorecards",
    )
    display.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="display granular model token counts, Ollama server stream timings, and debug frames",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="bypass interactive launcher menu and start Live Voice Agent directly",
    )
    parser.add_argument(
        "--no-warm-llm",
        action="store_true",
        default=False,
        help="skip [4/4] Ollama startup auto-start & KV cache pre-warm in Live Voice Agent",
    )
    parser.add_argument(
        "--transcribe",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="bypass interactive launcher menu and transcribe an audio file (opens file picker when PATH is omitted)",
    )
    parser.add_argument(
        "--no-save-prompt",
        action="store_true",
        default=False,
        help="when using --transcribe, skip the [y/N] save and Voice Q&A indexing prompts",
    )
    parser.add_argument(
        "--format",
        choices=["txt", "srt", "vtt"],
        default="txt",
        help="transcript display/export format when using --transcribe (default: txt)",
    )
    parser.add_argument(
        "--clean-disfluencies",
        action="store_true",
        default=False,
        help="apply deterministic speech disfluency repair to transcribed file chunks",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        default=False,
        help="generate an opt-in local Qwen summary alongside the file transcript",
    )
    parser.add_argument(
        "--kb",
        type=str,
        default=None,
        metavar="PATH",
        help="ground Live Voice Agent in an indexed recording, transcript .txt, or SQLite .index.db",
    )
    parser.add_argument(
        "--use-last-transcript",
        action="store_true",
        default=False,
        help="ground Live Voice Agent in the most recently indexed transcript from transcripts/.index.db",
    )
    parser.add_argument(
        "--test-menu",
        action="store_true",
        default=False,
        help="run automated Stage 23.6 launcher menu & CLI bypass verification tests",
    )
    parser.add_argument("--piper-model", type=Path, default=DEFAULT_PIPER_MODEL, help="Piper ONNX voice for agent replies")
    args = parser.parse_args()

    if args.test_menu:
        if sys.platform == "win32":
            parser.error("--test-menu requires a POSIX terminal. Use the numbered menu on Windows.")
        sys.exit(0 if run_menu_self_tests() else 1)

    if args.live and args.transcribe is not None:
        parser.error("Cannot combine --live and --transcribe.")
    if args.wake_word is not None and not normalize_wake_phrase(args.wake_word):
        parser.error("--wake-word must be a non-empty phrase.")
    if args.wake_word is not None and args.ptt:
        parser.error("Cannot combine --wake-word and --ptt.")
    if args.kb is not None and args.use_last_transcript:
        parser.error("Cannot combine --kb and --use-last-transcript.")

    session_kb_source: str | None = None

    def _run_live() -> None:
        try:
            agent = _create_coordinator_from_args(args, active_kb_source=session_kb_source)
        except PiperModelError as err:
            raise SystemExit(str(err)) from None
        except (FileNotFoundError, ValueError) as err:
            print(f"Voice RAG Error: {err}", file=sys.stderr)
            sys.exit(1)
        try:
            agent.loop()
        finally:
            agent.close()

    def _run_transcribe_once(
        explicit_path: str | None = None,
        skip_save: bool = False,
        offer_rag_index: bool = True,
    ) -> bool:
        nonlocal session_kb_source
        result, _ = run_file_transcription_session(
            audio_path=explicit_path,
            chunk_timeout_sec=DEFAULT_CHUNK_TIMEOUT_SEC,
            no_speech_threshold=DEFAULT_LONG_NO_SPEECH_THRESHOLD,
            no_save_prompt=skip_save,
            compact=args.compact,
            output_format=getattr(args, "format", "txt"),
            clean_disfluencies=getattr(args, "clean_disfluencies", False),
            summarize=getattr(args, "summarize", False),
        )
        if result is not None and offer_rag_index and not skip_save:
            indexed = prompt_and_index_transcript(result, endpoint=DEFAULT_OLLAMA_ENDPOINT)
            if indexed is not None:
                session_kb_source = indexed.source_file
        return result is not None

    if args.live:
        _run_live()
        return

    if args.transcribe is not None:
        try:
            _run_transcribe_once(
                explicit_path=args.transcribe if args.transcribe.strip() else None,
                skip_save=args.no_save_prompt,
            )
        except AudioIngestionError as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nTranscription exited cleanly.")
        return

    exit_code = run_launcher_loop(
        live_runner=_run_live,
        menu_selector=(lambda items: interactive_menu_select(items, title="VoiceAgent", compact=True))
        if args.compact else None,
        transcribe_runner=lambda: _run_transcribe_once(explicit_path=None, skip_save=args.no_save_prompt),
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
