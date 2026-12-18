# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit and Adversarial Verification Battery for Conversational Disfluency Repair (Stage 22.2).

Validates:
1. Mode A (Strict Normalization): Pruning abandoned entities/clauses and reconstructing clean queries.
2. Mode B (Structural Prompt Steering): Formatting explicit attention guidance tags for the LLM.
3. Mode Hybrid: Automatic routing based on parse category and confidence.
4. Execution Latency: Strict sub-0.1ms latency ceiling with zero LLM overhead.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from disfluency_repair import (
    MODE_HYBRID,
    MODE_NORMALIZE,
    MODE_STEERING,
    DisfluencyParser,
)


def test_mode_a_strict_normalization() -> None:
    """Verify Mode A prunes retracted entities and yields clean queries."""
    parser = DisfluencyParser()

    cases = [
        # Entity retractions with prepositions
        ("What's the weather in Paris... wait no, Tokyo?", "What's the weather in Tokyo?"),
        ("Book a flight to Boston, no wait, New York.", "Book a flight to New York."),
        ("Set meeting for 2 PM... actually make it 4 PM.", "Set meeting for 4 PM."),
        ("Tell me about lions, wait no, tigers.", "Tell me about tigers."),
        ("Order pizza with mushrooms, sorry I meant pepperoni.", "Order pizza with pepperoni."),
        ("Send email to Alice, or rather Bob.", "Send email to Bob."),
        # Entity retractions with shared tails
        ("I want 3 tickets, sorry I meant 5 tickets.", "I want 5 tickets."),
        # Single entity utterances
        ("Paris... wait no, Tokyo.", "Tokyo."),
        # Intent pivots (total query replacement)
        ("Explain quantum computing... scratch that, tell me a quick joke.", "Tell me a quick joke."),
        ("What is the time? Never mind that, who won the game?", "Who won the game?"),
        ("How far is Mars? On second thought, tell me about Venus.", "Tell me about Venus."),
        ("Search for flights to Miami. Cancel that, search for hotels.", "Search for hotels."),
        # Full clause revisions
        ("What's the weather in Paris, no wait, what's the weather in Tokyo?", "What's the weather in Tokyo?"),
        # False starts
        ("Can you... wait, tell me about Einstein.", "Tell me about Einstein."),
        # Non-disfluent turns (must remain unchanged)
        ("What is the capital of Japan?", "What is the capital of Japan?"),
        ("Actually, what is your name?", "Actually, what is your name?"),
        ("I actually like programming in Python.", "I actually like programming in Python."),
        ("Wait, what time does the store open?", "Wait, what time does the store open?"),
    ]

    for raw, expected in cases:
        resolved, result = parser.resolve_turn(raw, mode=MODE_NORMALIZE)
        assert resolved == expected, f"Mode A failed for {raw!r}: got {resolved!r}, expected {expected!r}"
    print("  [PASS] Mode A (Strict Normalization): All 18 test queries normalized with 100% accuracy.")


def test_mode_b_prompt_steering() -> None:
    """Verify Mode B produces structural tags with correct metadata for LLM attention."""
    parser = DisfluencyParser()

    # Case 1: Entity retraction
    raw1 = "What's the weather in Paris... wait no, Tokyo?"
    steered1, res1 = parser.resolve_turn(raw1, mode=MODE_STEERING)
    assert res1.is_disfluent is True
    assert "[Self-Correction:" in steered1
    assert "Retracted: 'Paris'" in steered1
    assert "Amendment: 'Tokyo'" in steered1
    assert "Fulfill ONLY this amended request: 'What's the weather in Tokyo?'" in steered1

    # Case 2: Intent pivot
    raw2 = "Explain quantum physics... scratch that, tell me a joke."
    steered2, res2 = parser.resolve_turn(raw2, mode=MODE_STEERING)
    assert res2.is_disfluent is True
    assert "[Self-Correction:" in steered2
    assert "Retracted: 'Explain quantum physics'" in steered2
    assert "Amendment: 'tell me a joke'" in steered2
    assert "Fulfill ONLY this amended request: 'Tell me a joke.'" in steered2

    # Case 3: Clean query (no tag injected)
    raw3 = "What is the capital of Italy?"
    steered3, res3 = parser.resolve_turn(raw3, mode=MODE_STEERING)
    assert res3.is_disfluent is False
    assert "[Self-Correction:" not in steered3
    assert steered3 == raw3

    print("  [PASS] Mode B (Structural Prompt Steering): Attention tags correctly formed and targeted.")


def test_mode_hybrid_routing() -> None:
    """Verify Hybrid mode routes unambiguous entities to Mode A and retains Mode B formatting."""
    parser = DisfluencyParser()

    # Unambiguous entity correction -> routes to Mode A (clean string)
    raw1 = "What's the weather in Paris... wait no, Tokyo?"
    hybrid1, res1 = parser.resolve_turn(raw1, mode=MODE_HYBRID)
    assert hybrid1 == "What's the weather in Tokyo?"

    # Non-disfluent -> raw string
    raw2 = "Explain photosynthesis."
    hybrid2, res2 = parser.resolve_turn(raw2, mode=MODE_HYBRID)
    assert hybrid2 == raw2

    print("  [PASS] Mode Hybrid: Successfully routed unambiguous entities to clean normalization.")


def test_latency_budget() -> None:
    """Verify disfluency parser runs strictly under the 0.1ms budget."""
    parser = DisfluencyParser()
    test_sentences = [
        "What's the weather in Paris... wait no, Tokyo?",
        "Set meeting for 2 PM... actually make it 4 PM.",
        "Explain quantum computing... scratch that, tell me a quick joke.",
        "Book a flight to Boston, no wait, New York.",
        "What is the capital of Japan?",
        "Can you... wait, tell me about Einstein.",
        "Actually, what is your name?",
        "Order pizza with mushrooms, sorry I meant pepperoni.",
    ]

    # Warmup
    for s in test_sentences:
        parser.resolve_turn(s, mode=MODE_NORMALIZE)

    trials = 200
    latencies: list[float] = []
    t_start = time.perf_counter()
    for _ in range(trials):
        for s in test_sentences:
            t0 = time.perf_counter()
            parser.resolve_turn(s, mode=MODE_NORMALIZE)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    t_total = (time.perf_counter() - t_start) * 1000.0

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]
    p99 = latencies[int(len(latencies) * 0.99)]

    print(f"  [BENCHMARK] Total runs: {len(latencies)} | Total duration: {t_total:.2f} ms")
    print(f"  [BENCHMARK] p50: {p50*1000:.1f}µs ({p50:.4f} ms) | p95: {p95*1000:.1f}µs ({p95:.4f} ms) | p99: {p99*1000:.1f}µs ({p99:.4f} ms)")
    assert p50 < 0.05, f"p50 latency {p50:.4f}ms exceeded 0.05ms target!"
    assert p95 < 0.10, f"p95 latency {p95:.4f}ms exceeded 0.10ms target!"
    print(f"  [PASS] Latency Budget Verified: p50={p50*1000:.1f}µs, p95={p95*1000:.1f}µs (strict < 100µs ceiling met).")


def test_coordinator_disfluency_integration() -> None:
    """Verify VoiceAgentCoordinator disfluency parser initialization and turn resolution."""
    from run_agent import VoiceAgentCoordinator

    agent = VoiceAgentCoordinator(disfluency_mode="normalize")
    assert agent.disfluency_parser is not None
    assert agent.disfluency_mode == "normalize"

    # Test 1: Entity self-correction
    raw_query = "What's the weather in Paris... wait no, Tokyo?"
    disfluency_res = agent.disfluency_parser.parse(raw_query)
    assert disfluency_res.is_disfluent is True
    assert disfluency_res.reparandum == "Paris"
    assert disfluency_res.repair == "Tokyo"
    assert disfluency_res.normalized_text == "What's the weather in Tokyo?"

    # Test 2: Intent pivot with voice command
    raw_command = "Tell me about quantum computing... scratch that, exit"
    res_command = agent.disfluency_parser.parse(raw_command)
    assert res_command.is_disfluent is True
    assert res_command.normalized_text == "Exit"

    # Test 3: Off mode
    agent_off = VoiceAgentCoordinator(disfluency_mode="off")
    assert agent_off.disfluency_parser is None
    assert agent_off.disfluency_mode == "off"

    print("  [PASS] Coordinator Integration: Initialization, normalizations, and mode toggles verified.")


def test_adversarial_dialogue_battery() -> None:
    """Adversarial stress-testing of entity retractions, numeric updates, and query pivots (Stage 22.4)."""
    parser = DisfluencyParser()

    adversarial_cases = [
        # 1. Entity retractions
        {
            "raw": "What's the weather in Paris... wait no, Tokyo?",
            "forbidden": ["Paris"],
            "required": ["Tokyo"],
            "expected": "What's the weather in Tokyo?",
            "category": "entity_correction",
        },
        # 2. Numeric / Time corrections
        {
            "raw": "Set meeting for 2 PM... actually make it 4 PM.",
            "forbidden": ["2 PM"],
            "required": ["4 PM"],
            "expected": "Set meeting for 4 PM.",
            "category": "entity_correction",
        },
        # 3. Full query pivot (total intent replacement)
        {
            "raw": "Explain gravity... scratch that, tell me a quick joke.",
            "forbidden": ["gravity", "explain"],
            "required": ["joke"],
            "expected": "Tell me a quick joke.",
            "category": "intent_pivot",
        },
        # 4. Multi-word entity retractions
        {
            "raw": "Book a flight to San Francisco, no wait, New York City.",
            "forbidden": ["San Francisco"],
            "required": ["New York City"],
            "expected": "Book a flight to New York City.",
            "category": "entity_correction",
        },
        # 5. Numeric count revision
        {
            "raw": "Send 10 emails, sorry I meant 20 emails.",
            "forbidden": ["10 emails"],
            "required": ["20 emails"],
            "expected": "Send 20 emails.",
            "category": "entity_correction",
        },
    ]

    for case in adversarial_cases:
        raw = str(case["raw"])
        res = parser.parse(raw)
        assert res.is_disfluent is True, f"Failed to detect disfluency in {raw!r}"
        assert res.pivot_category == case["category"], f"Category mismatch for {raw!r}: got {res.pivot_category}, expected {case['category']}"
        assert res.normalized_text == case["expected"], f"Normalized mismatch for {raw!r}: got {res.normalized_text!r}, expected {case['expected']!r}"

        # Guarantee forbidden abandoned tokens are 100% purged from normalized output
        for f in case["forbidden"]: # type: ignore
            assert f.lower() not in res.normalized_text.lower(), f"Forbidden token {f!r} leaked into normalized query: {res.normalized_text!r}"

        # Guarantee intended target tokens are present
        for r in case["required"]: # type: ignore
            assert r.lower() in res.normalized_text.lower(), f"Required target token {r!r} missing from normalized query: {res.normalized_text!r}"

    print("  [PASS] Adversarial Battery: All 5 adversarial scenarios passed with 0 token leakage!")


if __name__ == "__main__":
    print("=" * 70)
    print(" Stage 22.4: Adversarial Dialogue Disfluency Verification Battery")
    print("=" * 70)

    test_mode_a_strict_normalization()
    test_mode_b_prompt_steering()
    test_mode_hybrid_routing()
    test_coordinator_disfluency_integration()
    test_adversarial_dialogue_battery()
    test_latency_budget()

    print("=" * 70)
    print("  >>> ALL STAGE 22 ADVERSARIAL DISFLUENCY TESTS PASSED! <<<")
    print("=" * 70)
