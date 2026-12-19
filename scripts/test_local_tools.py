# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 25.5: Disfluency-Aware Tool Dispatch & Security Verification Battery.

Verifies end-to-end:
1. Repaired disfluency parameters through VoiceAgentCoordinator (`Set a timer for 10 minutes,
   wait no, 15 minutes.` -> creates a 15-minute TimerManager entry, not 10 minutes).
2. Disfluency correction before confirmation-gated `SIDE_EFFECT` execution (`Open Notes, wait no,
   open Safari.` -> spoken `"Yes, go ahead."` launches ONLY `Safari`).
3. Spoken emergency cancel (`No, cancel it.`), fail-closed timeout/unclear replies, and
   cancel-first confirmation intent rules (`Yes, wait no` -> `cancel`).
4. Schema security rejections (non-allowlisted tools, unexpected keys, bool-as-int, NaN,
   out-of-bounds numbers, control characters, disallowed apps/URLs, symlink traversal).
5. Timeout isolation, `--tools` / `--no-tools` CLI toggle, and AST zero-arbitrary-shell audit
   across all tool & coordinator modules.
6. Static type verification (`pyrefly check scripts/` -> 0 errors).
"""

from __future__ import annotations

import ast
from contextlib import chdir
from functools import wraps
from unittest.mock import patch
from piper.config import SynthesisConfig
from glob import glob
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.voice import PiperVoice
from audio_dsp import resample_to_16k

from audio_backend import AudioBackend
from builtin_tools import (
    ADD_REMINDER_APPLESCRIPT,
    create_builtin_tool_registry,
)
from chat_with_ollama import GENERATION_OPTIONS, DEFAULT_ENDPOINT, DEFAULT_MODEL, warm_ollama_model
from detect_speech import FRAME_SIZE
from local_tools import RiskTier, ToolParamSpec, ToolRegistry, ToolSpec
from run_agent import (
    VoiceAgentCoordinator,
    format_confirmation_prompt,
    parse_confirmation_intent,
)


class ScriptedTurnBackend(AudioBackend):
    """Deterministic duplex mock backend feeding 16 kHz PCM utterances per conversational phase."""

    def __init__(self) -> None:
        self.running = False
        self.speaker_samples = 0
        self.speaker_chunks = 0
        self.active_frames: list[np.ndarray] = []
        self._armed_after_speaker: list[np.ndarray] = []
        self._saw_speaker_since_arm = False

    def load_utterance_16k(self, pcm_16k: np.ndarray) -> None:
        """Load speech immediately into capture queue (for next user turn)."""
        self.active_frames = self._frame_with_silence(pcm_16k, pre_silence_frames=3, post_silence_frames=30)

    def arm_confirmation_reply_16k(self, pcm_16k: np.ndarray) -> None:
        """Arm reply audio released cleanly after the confirmation question plays."""
        self._armed_after_speaker = self._frame_with_silence(pcm_16k, pre_silence_frames=2, post_silence_frames=28)
        self._saw_speaker_since_arm = False

    @staticmethod
    def _frame_with_silence(
        pcm_16k: np.ndarray,
        *,
        pre_silence_frames: int,
        post_silence_frames: int,
    ) -> list[np.ndarray]:
        sil_pre = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(pre_silence_frames)]
        pcm_16k = np.pad(pcm_16k, (0, -len(pcm_16k) % FRAME_SIZE))
        speech = [
            pcm_16k[i : i + FRAME_SIZE].astype(np.float32)
            for i in range(0, len(pcm_16k) - FRAME_SIZE + 1, FRAME_SIZE)
        ]
        sil_post = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(post_silence_frames)]
        return sil_pre + speech + sil_post

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running = False

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "ScriptedTurnBackend"

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        self.speaker_samples += len(audio)
        self.speaker_chunks += 1
        self._saw_speaker_since_arm = True
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if blocking:
            time.sleep(0.002)
        if self.active_frames:
            return self.active_frames.pop(0)
        if blocking:
            time.sleep(num_samples / 16000.0)
        return np.zeros(num_samples, dtype=np.float32)

    def playback_queued(self) -> int:
        return 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        pass

    def clear_capture(self) -> None:
        if self._saw_speaker_since_arm and self._armed_after_speaker:
            self.active_frames = list(self._armed_after_speaker)
            self._armed_after_speaker = []
            self._saw_speaker_since_arm = False

    def mic_available(self) -> int:
        return FRAME_SIZE if self.active_frames else 0


def _synthesize_16k(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize spoken phrase with Piper and resample native rate -> 16,000 Hz float32."""
    # Keep the simulated user consistent across runs. Replies use normal Cori settings.
    config = SynthesisConfig(noise_scale=0.0, noise_w_scale=0.0)
    raw = np.concatenate([c.audio_float_array for c in voice.synthesize(text, syn_config=config)])
    return resample_to_16k(raw, voice.config.sample_rate)


def isolated_turns(test):
    """Keep simulated turns away from user recordings and session logs."""
    @wraps(test)
    def run():
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("models", "external"):
                (Path(tmp) / name).symlink_to(SCRIPTS_DIR.parent / name, target_is_directory=True)
            with chdir(tmp), patch.dict(GENERATION_OPTIONS, temperature=0.0, seed=42):
                return test()
    return run


@isolated_turns
def test_1_disfluency_repaired_timer_dispatch() -> bool:
    """Test 1: Spoken self-correction creates 15-min timer (pruning retracted 10-min parameter)."""
    print("\n--- Test 1: End-to-End Disfluency-Aware Spoken Timer Dispatch ---")
    recorded_cmds: list[list[str]] = []
    reg, tm = create_builtin_tool_registry(
        command_runner=lambda argv: (recorded_cmds.append(list(argv)) or (0, "", ""))
    )
    backend = ScriptedTurnBackend()
    coord = VoiceAgentCoordinator(
        silence_threshold_ms=800.0,
        stream_tts=True,
        stream_stt=False,
        dynamic_turn_prediction=True,
        enable_barge_in=False,
        disfluency_mode="normalize",
        persistent_audio=True,
        audio_backend=backend,
        tool_registry=reg,
        timer_manager=tm,
        calibrate_ambient=False,
        min_rms=0.005,
        warm_llm=False,
    )
    try:
        spoken_query = _synthesize_16k(
            coord.piper_voice,
            # Cori/base.en can render "Set a timer" as "Set a time".
            # Keep the correction test explicit about the intended tool.
            "Start a timer for ten minutes. Wait, no, fifteen minutes.",
        )
        backend.load_utterance_16k(spoken_query)
        cont = coord.run_turn()
        assert cont is True
        active = tm.list_active()
        print(f"  • Active timers after turn: {active}")
        assert len(active) == 1, f"Expected 1 active timer, got: {active}"
        rem_sec = float(active[0]["remaining_sec"])
        assert 885.0 <= rem_sec <= 905.0, f"Expected ~15 min (900s) timer, got {rem_sec}s"
        assert coord.history[-1]["role"] == "assistant"
        assert "15" in coord.history[-1]["content"] or "fifteen" in coord.history[-1]["content"].lower()
        assert recorded_cmds == []
        print("  [PASS] Disfluent 10 -> 15 min request pruned cleanly and scheduled 900s timer!")
    finally:
        coord.close()
    return True


@isolated_turns
def test_2_disfluency_side_effect_confirm_and_abort() -> bool:
    """Test 2: Disfluent side-effect confirmation (`Yes` launches repaired app; `No` aborts cleanly)."""
    print("\n--- Test 2: Disfluency Side-Effect Dispatch, Spoken Yes Confirm & Emergency Cancel ---")
    recorded_cmds: list[list[str]] = []
    reg, tm = create_builtin_tool_registry(
        command_runner=lambda argv: (recorded_cmds.append(list(argv)) or (0, "", ""))
    )
    backend = ScriptedTurnBackend()
    coord = VoiceAgentCoordinator(
        silence_threshold_ms=800.0,
        stream_tts=True,
        stream_stt=False,
        dynamic_turn_prediction=True,
        enable_barge_in=True,
        disfluency_mode="normalize",
        persistent_audio=True,
        audio_backend=backend,
        tool_registry=reg,
        timer_manager=tm,
        calibrate_ambient=False,
        min_rms=0.005,
        warm_llm=False,
    )
    try:
        # Part A: Open Notes, wait no, Safari -> confirm with "Yes, go ahead."
        q_open = _synthesize_16k(coord.piper_voice, "Open Notes, wait, no, open Safari.")
        r_yes = _synthesize_16k(coord.piper_voice, "Yes, go ahead.")
        backend.load_utterance_16k(q_open)
        backend.arm_confirmation_reply_16k(r_yes)
        assert coord.run_turn() is True
        print(f"  • Confirmed launch commands executed: {recorded_cmds}")
        assert recorded_cmds == [["/usr/bin/open", "-a", "Safari"]], (
            f"Expected ONLY repaired Safari launch, got {recorded_cmds}"
        )

        # Part B: Add reminder -> emergency cancel "No, cancel it." -> 0 commands run
        recorded_cmds.clear()
        q_rem = _synthesize_16k(coord.piper_voice, "Add a reminder to buy milk.")
        r_no = _synthesize_16k(coord.piper_voice, "No, cancel it.")
        backend.load_utterance_16k(q_rem)
        backend.arm_confirmation_reply_16k(r_no)
        assert coord.run_turn() is True
        turn2_meta = json.loads(
            coord.logger.log_file.read_text(encoding="utf-8").strip().splitlines()[-1]
        ).get("metadata", {})
        turn2_tools = turn2_meta.get("tool_calls_executed", [])
        print(f"  • Cancelled reminder commands={recorded_cmds}, tools={turn2_tools}")
        assert len(turn2_tools) >= 1 and turn2_tools[0]["tool"] == "add_macos_reminder", (
            f"Expected add_macos_reminder confirmation attempt, got: {turn2_tools}"
        )
        assert turn2_tools[0]["confirmation_required"] is True
        assert turn2_tools[0]["confirmed"] is False
        assert recorded_cmds == [], f"Aborted reminder must execute 0 commands, got {recorded_cmds}"

        # Part C: Fail-closed confirmation timeout + intent parser edge cases
        timed_out = coord.request_side_effect_confirmation(
            "open_macos_app",
            {"app_name": "Safari"},
            active_backend=backend,
            listen_fn=lambda **_kw: None,
        )
        assert timed_out is False, "Silent confirmation timeout must fail closed (False)"
        assert parse_confirmation_intent("Yes, wait no") == "cancel"
        assert parse_confirmation_intent("Never mind") == "cancel"
        assert parse_confirmation_intent("Abort") == "cancel"
        assert parse_confirmation_intent("maybe later") == "unclear"
        assert "Safari" in format_confirmation_prompt("open_macos_app", {"app_name": "Safari"})
        print("  [PASS] Side-effect approval, emergency cancel & fail-closed guards verified!")
    finally:
        coord.close()
    return True


def test_3_schema_injection_and_path_security() -> bool:
    """Test 3: Schema rejection of malformed, injected, oversized & traversal arguments."""
    print("\n--- Test 3: Schema Rejection, Injection Defense & Symlink Containment ---")
    with tempfile.TemporaryDirectory(prefix="va_stage25_5_sec_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / "notes.md").write_text("Meeting note: check microphones\n", encoding="utf-8")
        secret_outside = tmp_path / "private_key.md"
        secret_outside.write_text("PRIVATE_KEY_LEAK_GUARD\n", encoding="utf-8")
        try:
            (ws / "symlink_leak.md").symlink_to(secret_outside)
        except OSError:
            pass

        executed: list[list[str]] = []
        reg, tm = create_builtin_tool_registry(
            workspace_root=ws,
            command_runner=lambda argv: (executed.append(list(argv)) or (0, "", "")),
        )
        try:
            # 1. Unknown/injected tool names blocked
            res_unknown = reg.execute("execute_bash", {"cmd": "id"}, confirmed=True)
            assert not res_unknown.ok and "not allowlisted" in res_unknown.error

            # 2. Unexpected keys rejected
            res_extra = reg.execute("set_timer", {"duration": 5, "shell_cmd": "whoami"})
            assert not res_extra.ok and "Unexpected argument" in res_extra.error

            # 3. Bool-as-number/int, NaN, out-of-range, invalid regex & NUL/control bytes
            assert not reg.execute("set_timer", {"duration": True}).ok
            assert not reg.execute("set_timer", {"duration": float("nan")}).ok
            assert not reg.execute("set_timer", {"duration": -5}).ok
            assert not reg.execute("set_timer", {"duration": 5, "label": "tea; rm -rf"}).ok
            assert not reg.execute("set_timer", {"duration": 5, "label": "tea\x00"}).ok
            assert not reg.execute("set_timer", "not valid json").ok

            # 4. Disallowed apps, schemes & AppleScript injection containment
            assert not reg.execute("open_macos_app", {"app_name": "Terminal"}, confirmed=True).ok
            assert not reg.execute("open_macos_app", {"app_name": "Safari; id"}, confirmed=True).ok
            for bad_url in (
                "file:///etc/passwd",
                "javascript:alert(1)",
                "https://evil.test/a b",
                "ftp://example.com/file",
            ):
                assert not reg.execute("open_web_url", {"url": bad_url}, confirmed=True).ok

            # Injection-looking title reaches osascript ONLY after `--` as literal argv data
            rem = reg.execute(
                "add_macos_reminder",
                {"title": 'Milk"; do shell script "id'},
                confirmed=True,
            )
            assert rem.ok
            assert executed[-1][:3] == ["/usr/bin/osascript", "-e", ADD_REMINDER_APPLESCRIPT]
            assert executed[-1][3:] == ["--", 'Milk"; do shell script "id', ""]

            # 5. Symlink outside workspace root never leaked
            leak_res = reg.execute("search_workspace_notes", {"query": "PRIVATE_KEY_LEAK_GUARD"})
            assert leak_res.ok and leak_res.output["total_matches"] == 0
            print("  [PASS] All malformed, prompt-injected, traversal & scheme-abuse calls blocked!")
        finally:
            tm.shutdown()
    return True


def test_4_ast_safety_timeout_and_cli_toggle() -> bool:
    """Test 4: AST audit for zero eval/exec/shell=True, timeout isolation & --tools toggle."""
    print("\n--- Test 4: AST Security Audit, Timeout Isolation & CLI Toggle ---")
    inspected_files = [
        SCRIPTS_DIR / "local_tools.py",
        SCRIPTS_DIR / "builtin_tools.py",
        SCRIPTS_DIR / "chat_with_ollama.py",
        SCRIPTS_DIR / "streaming_pipeline.py",
        SCRIPTS_DIR / "run_agent.py",
    ]
    for path in inspected_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                    raise AssertionError(f"Disallowed {node.func.id}() in {path.name}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "system":
                    raise AssertionError(f"Disallowed .system() in {path.name}:{node.lineno}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        raise AssertionError(f"Disallowed shell=True in {path.name}:{node.lineno}")

    # Timeout isolation
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="hang_probe",
            description="Simulates hung local action.",
            risk_tier=RiskTier.READ_ONLY,
            handler=lambda: (time.sleep(0.35), {"summary": "done"})[1],
            timeout_sec=0.05,
        )
    )
    t0 = time.perf_counter()
    slow = reg.execute("hang_probe")
    dt = time.perf_counter() - t0
    assert not slow.ok and slow.timed_out and dt < 0.25

    # CLI --tools / --no-tools & coordinator construction
    help_text = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "run_agent.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout
    assert "--tools" in help_text and "--no-tools" in help_text

    c_on = VoiceAgentCoordinator(enable_tools=True, stream_stt=False, warm_llm=False)
    assert c_on.tool_registry is not None and len(c_on.tool_registry.names()) == 13
    c_on.close()

    c_off = VoiceAgentCoordinator(enable_tools=False, stream_stt=False, warm_llm=False)
    assert c_off.tool_registry is None and c_off.timer_manager is None
    c_off.close()
    print(f"  [PASS] AST zero-shell verified across {len(inspected_files)} files, timeout={slow.elapsed_ms:.1f}ms, CLI toggle OK.")
    return True


def test_5_pyrefly_static_type_check() -> bool:
    """Test 5: Verify Pyrefly reports 0 errors across `scripts/`."""
    print("\n--- Test 5: Pyrefly Static Type Check Across scripts/ ---")
    pyrefly_bin = shutil.which("pyrefly")
    if not pyrefly_bin:
        candidates = sorted(
            glob("/Users/*/.antigravity-ide/extensions/meta.pyrefly-*-darwin-*/bin/pyrefly")
        )
        pyrefly_bin = candidates[0] if candidates else None

    if not pyrefly_bin:
        print("  [SKIP] Pyrefly binary not found in PATH or IDE extensions.")
        return True

    proc = subprocess.run(
        [pyrefly_bin, "check", str(SCRIPTS_DIR)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    print(f"  • {output.strip().splitlines()[-1] if output.strip() else 'exit 0'}")
    assert proc.returncode == 0, f"Pyrefly reported errors:\n{output}"
    print("  [PASS] Pyrefly static check reported 0 errors across scripts/!")
    return True


def main() -> None:
    print("=" * 72)
    print(" Stage 25.5: Disfluency-Aware Tool Dispatch & Security Verification")
    print("=" * 72)

    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    assert test_1_disfluency_repaired_timer_dispatch()
    assert test_2_disfluency_side_effect_confirm_and_abort()
    assert test_3_schema_injection_and_path_security()
    assert test_4_ast_safety_timeout_and_cli_toggle()
    assert test_5_pyrefly_static_type_check()

    print("\n" + "=" * 72)
    print("  >>> ALL 5 STAGE 25.5 DISFLUENCY & SECURITY TESTS PASSED! <<<")
    print("=" * 72)


if __name__ == "__main__":
    main()
