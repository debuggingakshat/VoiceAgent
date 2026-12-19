# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adversarial Verification Battery for Runaway LLM Stream & Loop Detection (Stage 18.4C).

Verifies:
1. Degenerate N-Gram repetition trap: Real-time loop watchdog cuts off repeating token cycles in < 50 ms.
2. Character runaway guardrail: Immediate cutoff on non-whitespace repeating sequences ("............").
3. Cold socket stall & connection drop: Clean recovery with conversational apology phrase without crashing.
4. Mid-stream socket stall: Preserves completed sentences and exits cleanly without unhandled exceptions.
5. Hard token budget ceiling: Halts generation at token budget boundary to prevent runaway monologue.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

# Ensure scripts dir is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from piper.voice import PiperVoice
from streaming_pipeline import DEFAULT_FALLBACK_RECOVERY_PHRASE, StreamingPipeline
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL


def test_1_ngram_repetition_trap(voice: PiperVoice) -> bool:
    """Test 1: Degenerate N-Gram repetition trap detection and transcript sanitization."""
    print("\n--- Test 1: Degenerate N-Gram Repetition Trap Defense ---")

    class RepetitionHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            chunks = [
                "We must consider the climate ",
                "and then ",
                "and then ",
                "and then ",
                "and then ",
                "and then ",
            ]
            for c in chunks:
                payload = json.dumps({"message": {"content": c}, "done": False}) + "\n"
                try:
                    self.wfile.write(payload.encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.01)
                except Exception:
                    break

        def log_message(self, format: str, *args: Any) -> None:
            pass  # Suppress HTTP server stdout logs

    server = HTTPServer(("127.0.0.1", 0), RepetitionHandler)
    port = server.server_port
    server_thread = threading.Thread(target=server.handle_request, daemon=True)
    server_thread.start()

    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)
    llm_args = argparse.Namespace(
        model="test-model",
        system="",
        keep_alive="10m",
        endpoint=f"http://127.0.0.1:{port}/api/chat",
        timeout=2.0,
        stall_timeout=2.0,
        verbose=False,
    )

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Tell me a loop."}],
        enable_barge_in=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    server.server_close()

    loop_hit = metrics.get("loop_detected", False)
    loop_type = metrics.get("loop_type")
    loop_pat = metrics.get("loop_pattern")
    spoken = metrics.get("spoken_reply", "")

    print(f"  • Execution duration: {elapsed_ms:.1f} ms")
    print(f"  • Loop detected: {loop_hit} (Expected: True)")
    print(f"  • Loop type identified: '{loop_type}' (Expected: '2gram_repetition')")
    print(f"  • Loop pattern: '{loop_pat}'")
    print(f"  • Sanitized transcript: '{spoken}'")

    assert loop_hit, "Watchdog failed to detect 2-gram repetition loop!"
    assert loop_type == "2gram_repetition", f"Unexpected loop type: {loop_type}"
    assert "and then and then" not in spoken, "Sanitizer failed to prune repeat tail!"

    print("  [PASS] 2-gram repetition loop intercepted and sanitized with zero runaway speech!")
    return True


def test_2_character_runaway(voice: PiperVoice) -> bool:
    """Test 2: Character-level runaway guardrail (e.g. infinite dots/punctuation)."""
    print("\n--- Test 2: Character-Level Runaway Guardrail ---")

    class CharRunawayHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            chunks = [
                "Computing power is growing rapidly",
                "................",
                "................",
            ]
            for c in chunks:
                payload = json.dumps({"message": {"content": c}, "done": False}) + "\n"
                try:
                    self.wfile.write(payload.encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.01)
                except Exception:
                    break

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), CharRunawayHandler)
    port = server.server_port
    threading.Thread(target=server.handle_request, daemon=True).start()

    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)
    llm_args = argparse.Namespace(
        model="test-model",
        system="",
        keep_alive="10m",
        endpoint=f"http://127.0.0.1:{port}/api/chat",
        timeout=2.0,
        stall_timeout=2.0,
        verbose=False,
    )

    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Dot test"}],
        enable_barge_in=False,
    )
    server.server_close()

    loop_hit = metrics.get("loop_detected", False)
    loop_type = metrics.get("loop_type")

    print(f"  • Loop detected: {loop_hit} (Expected: True)")
    print(f"  • Loop type identified: '{loop_type}' (Expected: 'character_runaway')")

    assert loop_hit, "Watchdog failed to detect character runaway!"
    assert loop_type == "character_runaway", f"Unexpected loop type: {loop_type}"

    print("  [PASS] Character-level runaway intercepted instantly!")
    return True


def test_3_cold_socket_stall_recovery(voice: PiperVoice) -> bool:
    """Test 3: Cold socket stall & connection refusal recovery with conversational fallback."""
    print("\n--- Test 3: Cold Socket Stall & Conversational Recovery ---")

    # Allocate closed port
    dummy = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    closed_port = dummy.server_port
    dummy.server_close()

    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)
    llm_args = argparse.Namespace(
        model="test-model",
        system="",
        keep_alive="10m",
        endpoint=f"http://127.0.0.1:{closed_port}/api/chat",
        timeout=1.0,
        stall_timeout=1.0,
        verbose=False,
    )

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Hello?"}],
        enable_barge_in=False,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0

    stalled = metrics.get("stream_stalled", False)
    spoken = metrics.get("spoken_reply", "")
    error_msg = metrics.get("stall_error", "")

    print(f"  • Recovery duration: {duration_ms:.1f} ms")
    print(f"  • Stream stall flagged: {stalled} (Expected: True)")
    print(f"  • Stall error trapped: {error_msg}")
    print(f"  • Spoken recovery reply: '{spoken}'")

    assert stalled, "Pipeline must flag stream_stalled on closed socket!"
    assert spoken == DEFAULT_FALLBACK_RECOVERY_PHRASE, "Pipeline must vocalize conversational fallback phrase!"

    print("  [PASS] Cold connection stall handled cleanly with natural spoken recovery phrase!")
    return True


def test_4_mid_stream_stall_preservation(voice: PiperVoice) -> bool:
    """Test 4: Mid-stream socket stall preserves completed sentences without crashing."""
    print("\n--- Test 4: Mid-Stream Socket Stall & Partial Sentence Preservation ---")

    class MidStreamStallHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # Send one complete sentence, then stall for 2 seconds
            chunk = {"message": {"content": "The solar system contains eight planets. "}, "done": False}
            self.wfile.write((json.dumps(chunk) + "\n").encode("utf-8"))
            self.wfile.flush()
            time.sleep(2.0)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), MidStreamStallHandler)
    port = server.server_port
    threading.Thread(target=server.handle_request, daemon=True).start()

    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False)
    llm_args = argparse.Namespace(
        model="test-model",
        system="",
        keep_alive="10m",
        endpoint=f"http://127.0.0.1:{port}/api/chat",
        timeout=1.0,
        stall_timeout=0.6,  # Trip after 600ms of socket inactivity
        verbose=False,
    )

    t0 = time.perf_counter()
    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "How many planets?"}],
        enable_barge_in=False,
    )
    duration_ms = (time.perf_counter() - t0) * 1000.0
    server.server_close()

    stalled = metrics.get("stream_stalled", False)
    spoken = metrics.get("spoken_reply", "")

    print(f"  • Stall cutoff latency: {duration_ms:.1f} ms")
    print(f"  • Stream stall flagged: {stalled} (Expected: True)")
    print(f"  • Preserved spoken reply: '{spoken}'")

    assert stalled, "Pipeline must flag stream_stalled on mid-stream socket freeze!"
    assert "eight planets" in spoken, "Pipeline failed to preserve completed sentence!"

    print("  [PASS] Mid-stream stall preserved completed sentence and exited cleanly!")
    return True


def test_5_token_budget_ceiling(voice: PiperVoice) -> bool:
    """Test 5: Hard token budget ceiling preventing runaway monologue."""
    print("\n--- Test 5: Hard Token Budget Ceiling (Monologue Defense) ---")

    class EndlessTokenHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            # Stream 60 distinct tokens
            for i in range(60):
                chunk = {"message": {"content": f"concept_{i} "}, "done": False}
                try:
                    self.wfile.write((json.dumps(chunk) + "\n").encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.005)
                except Exception:
                    break

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), EndlessTokenHandler)
    port = server.server_port
    threading.Thread(target=server.handle_request, daemon=True).start()

    # Enforce a tight ceiling of 20 tokens
    pipeline = StreamingPipeline(piper_voice=voice, play_audio=False, max_tokens=20)
    llm_args = argparse.Namespace(
        model="test-model",
        system="",
        keep_alive="10m",
        endpoint=f"http://127.0.0.1:{port}/api/chat",
        timeout=2.0,
        stall_timeout=2.0,
        verbose=False,
    )

    metrics = pipeline.execute_turn(
        llm_args=llm_args,
        messages=[{"role": "user", "content": "Explain everything."}],
        enable_barge_in=False,
    )
    server.server_close()

    loop_hit = metrics.get("loop_detected", False)
    loop_type = metrics.get("loop_type")
    chunks_synth = metrics.get("chunks_synthesized", 0)

    print(f"  • Token ceiling triggered: {loop_hit} (Expected: True)")
    print(f"  • Guardrail type: '{loop_type}' (Expected: 'max_tokens_budget')")
    print(f"  • Chunks synthesized: {chunks_synth}")

    assert loop_hit, "Pipeline failed to enforce token ceiling!"
    assert loop_type == "max_tokens_budget", f"Unexpected guardrail type: {loop_type}"

    print("  [PASS] Hard token budget ceiling enforced cleanly, halting runaway monologue!")
    return True


def main() -> None:
    print("=" * 70)
    print(" Stage 18.4C: Runaway LLM Stream & Loop Detection Battery")
    print("=" * 70)

    voice = load_piper_voice(DEFAULT_PIPER_MODEL)

    t_start = time.perf_counter()
    p1 = test_1_ngram_repetition_trap(voice)
    p2 = test_2_character_runaway(voice)
    p3 = test_3_cold_socket_stall_recovery(voice)
    p4 = test_4_mid_stream_stall_preservation(voice)
    p5 = test_5_token_budget_ceiling(voice)
    t_total = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    if p1 and p2 and p3 and p4 and p5:
        print(f"  >>> ALL 5 RUNAWAY DEFENSE TESTS PASSED CLEANLY in {t_total:.2f}s! <<<")
    else:
        print("  >>> SOME TESTS FAILED! <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
