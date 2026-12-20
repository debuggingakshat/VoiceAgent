# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""PortAudio microbenchmark with injected VAD frames, separate from live VPIO.

Time from first qualifying VAD decision to abort return is a software interval.
It excludes initial detection delay and does not measure acoustic silence.
"""
from __future__ import annotations

import argparse
import json
import math
from math import gcd
from pathlib import Path
import sys
import threading
import time
from typing import Any

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.config import SynthesisConfig
from scipy.signal import resample_poly
import sounddevice as sd

from detect_speech import DEFAULT_VAD_MODEL, FRAME_SIZE, SAMPLE_RATE as VAD_SAMPLE_RATE, SileroVAD
from piper_loader import PiperModelError, load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL, PiperVoice
from text_chunker import truncate_sentence_to_duration

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_LOG_FILE = LOGS_DIR / "benchmark_interruption.jsonl"


def resample_array(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample audio array using polyphase filtering."""
    if source_rate == target_rate:
        return samples.copy()
    common = gcd(source_rate, target_rate)
    return resample_poly(samples, up=target_rate // common, down=source_rate // common).astype(np.float32)


def synthesize_to_array(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize text to native-rate float32 NumPy array."""
    chunks = [c.audio_float_array for c in voice.synthesize(text, syn_config=SynthesisConfig(noise_scale=0, noise_w_scale=0))]
    if not chunks:
        raise ValueError("Missing synthesized benchmark stimulus")
    return np.concatenate(chunks)


def prepare_stimuli(voice: PiperVoice) -> dict[str, Any]:
    """Generate standardized spoken passages and interruption stimuli."""
    print("Preparing synthetic passages and interruption stimuli...")

    # Passages representing varied lengths and complexities
    passages = {
        "short_car": (
            "Cars cannot fly because they lack aerodynamic wings to generate lift.",
            synthesize_to_array(voice, "Cars cannot fly because they lack aerodynamic wings to generate lift."),
        ),
        "short_appointment": (
            "Your appointment is currently scheduled for Friday at three PM.",
            synthesize_to_array(voice, "Your appointment is currently scheduled for Friday at three PM."),
        ),
        "medium_plane": (
            "Planes fly using wings that generate lift from airflow, while jet engines provide forward thrust.",
            synthesize_to_array(voice, "Planes fly using wings that generate lift from airflow, while jet engines provide forward thrust."),
        ),
        "medium_physics": (
            "Classical mechanics describes macroscopic objects under forces, but quantum mechanics governs particles.",
            synthesize_to_array(voice, "Classical mechanics describes macroscopic objects under forces, but quantum mechanics governs particles."),
        ),
        "long_jupiter": (
            "Jupiter is the largest planet in our solar system, with a Great Red Spot storm larger than Earth, a powerful magnetic field, and at least ninety-five known moons.",
            synthesize_to_array(voice, "Jupiter is the largest planet in our solar system, with a Great Red Spot storm larger than Earth, a powerful magnetic field, and at least ninety-five known moons."),
        ),
    }

    # Interruption speech stimuli (synthesized at the native voice rate and resampled to 16 kHz for Silero VAD)
    raw_wait = synthesize_to_array(voice, "Wait, stop!")
    stimulus_wait_16k = resample_array(raw_wait, voice.config.sample_rate, VAD_SAMPLE_RATE)

    raw_monday = synthesize_to_array(voice, "Wait, can we move it to Monday?")
    stimulus_monday_16k = resample_array(raw_monday, voice.config.sample_rate, VAD_SAMPLE_RATE)

    # Transient noise stimulus: 64 ms (2 frames) burst of uniform white noise, followed by silence
    noise_frames = 2 * FRAME_SIZE
    noise = np.random.default_rng(42).uniform(-0.15, 0.15, noise_frames).astype(np.float32)
    silence_tail = np.zeros(10 * FRAME_SIZE, dtype=np.float32)
    transient_click_16k = np.concatenate([noise, silence_tail])

    return {
        "passages": passages,
        "stimulus_wait": stimulus_wait_16k,
        "stimulus_monday": stimulus_monday_16k,
        "transient_click": transient_click_16k,
    }


def run_interruption_trial(
    trial_id: str,
    agent_text: str,
    agent_audio: np.ndarray,
    stimulus_audio_16k: np.ndarray,
    inject_delay_sec: float,
    vad: SileroVAD,
    sample_rate: int,
    watermark_ms: float = 160.0,
    prob_threshold: float = 0.80,
    volume: float = 0.05,
    expect_abort: bool = True,
) -> dict[str, Any]:
    """Execute a single measured interruption trial against live PortAudio hardware output."""
    vad.reset()

    # Scale playback volume so tests run quietly
    test_audio = (agent_audio * volume).astype(np.float32)
    audio_dur_sec = len(test_audio) / sample_rate

    finished = threading.Event()
    started = threading.Event()
    samples_written = 0
    t_speech_onset: float | None = None
    t_qualified: float | None = None
    t_abort_call: float | None = None
    t_abort_return: float | None = None
    failed = threading.Event()

    def render(out: np.ndarray, frames: int, timing: Any, status: Any) -> None:
        nonlocal samples_written
        out.fill(0)
        if status.output_underflow:
            failed.set()
        count = min(frames, len(test_audio) - samples_written)
        out[:count, 0] = test_audio[samples_written:samples_written + count]
        samples_written += count
        started.set()
        if samples_written == len(test_audio):
            raise sd.CallbackStop

    stream = sd.OutputStream(
        samplerate=sample_rate, channels=1, dtype="float32", blocksize=1024,
        callback=render, finished_callback=finished.set,
    )
    evaluated = 0
    try:
        stream.start()
        if not started.wait(timeout=2):
            raise TimeoutError("No output callback received")

        # Wait until scheduled injection delay
        time.sleep(inject_delay_sec)

        # Stream interruption frames into Silero VAD in real-time (32 ms per frame)
        chunk_count = math.ceil(len(stimulus_audio_16k) / FRAME_SIZE)
        required_frames = max(1, math.ceil(watermark_ms / 32.0))
        sustained_frames = 0
        interrupted = False

        for i in range(chunk_count):
            if finished.is_set() or not stream.active or samples_written >= len(test_audio):
                break

            frame_start = time.perf_counter()
            frame = stimulus_audio_16k[i * FRAME_SIZE : (i + 1) * FRAME_SIZE]
            prob = vad.step(np.pad(frame, (0, FRAME_SIZE - len(frame))))
            evaluated += 1

            if prob >= prob_threshold:
                if sustained_frames == 0:
                    t_speech_onset = time.perf_counter()
                sustained_frames += 1

                if sustained_frames >= required_frames:
                    # Interruption qualified -> immediate hardware abort!
                    interrupted = True
                    t_qualified = time.perf_counter()
                    t_abort_call = time.perf_counter()
                    stream.abort()
                    t_abort_return = time.perf_counter()
                    break
            else:
                # Transient noise filter: reset contiguous counter on energy drop
                sustained_frames = 0

            # Maintain 32 ms real-time frame pacing
            elapsed = time.perf_counter() - frame_start
            sleep_rem = (FRAME_SIZE / VAD_SAMPLE_RATE) - elapsed
            if sleep_rem > 0:
                time.sleep(sleep_rem)

        if not interrupted:
            finished.wait(timeout=audio_dur_sec + 1)
        completed = finished.is_set()
    finally:
        try:
            if stream.active:
                stream.abort()
        finally:
            stream.close()

    valid = (not failed.is_set() and samples_written > 0 and evaluated > 0 and
             (interrupted or (completed and evaluated == chunk_count and samples_written == len(test_audio))))
    # Calculate metrics
    played_sec = samples_written / sample_rate
    discarded_sec = max(0.0, audio_dur_sec - played_sec)

    if (interrupted and t_speech_onset is not None and t_abort_return is not None
            and t_qualified is not None and t_abort_call is not None):
        vad_to_abort_return_ms = (t_abort_return - t_speech_onset) * 1000.0
        qualification_latency_ms = (t_qualified - t_speech_onset) * 1000.0
        hardware_abort_latency_ms = (t_abort_return - t_abort_call) * 1000.0
    else:
        vad_to_abort_return_ms = None
        qualification_latency_ms = None
        hardware_abort_latency_ms = None

    truncated_text = truncate_sentence_to_duration(agent_text, samples_written, len(test_audio))

    return {
        "trial_id": trial_id,
        "interrupted": interrupted,
        "expected_abort": expect_abort,
        "passed": valid and interrupted == expect_abort,
        "valid": valid,
        "output_underflow": failed.is_set(),
        "output_mode": "portaudio_callback",
        "frames_evaluated": evaluated,
        "timing_basis": "first_qualifying_vad_decision_to_abort_return",
        "inject_delay_sec": inject_delay_sec,
        "total_audio_sec": audio_dur_sec,
        "submitted_audio_sec": played_sec,
        "unsubmitted_audio_sec": discarded_sec,
        "watermark_qualification_ms": qualification_latency_ms,
        "abort_call_ms": hardware_abort_latency_ms,
        "vad_to_abort_return_ms": vad_to_abort_return_ms,
        "submitted_text_estimate": truncated_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Interruption (Barge-In) Latency.")
    parser.add_argument("--trials", type=int, default=10, help="number of interruption trials to run (default: 10)")
    parser.add_argument("--voice-model", type=Path, default=DEFAULT_PIPER_MODEL)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--volume", type=float, default=0.04, help="playback volume (default: 0.04 quiet)")
    args = parser.parse_args()
    if args.trials < 1 or not 0 <= args.volume <= 1:
        parser.error("Use positive --trials and --volume between 0 and 1.")
    if args.log_file.exists():
        parser.error("Log already exists. Choose a new --log-file.")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)

    print("=====================================================================")
    print("        STAGE 15: INTERRUPTION (BARGE-IN) LATENCY BENCHMARK          ")
    print("=====================================================================")
    print(f"Log destination: {args.log_file}")
    print(f"Piper voice:     {args.voice_model.name}")
    print(f"VAD model:       {args.vad_model.name}")
    print(f"Volume level:    {args.volume:.2f} (quiet bench mode)")

    voice = load_piper_voice(args.voice_model)
    vad = SileroVAD(args.vad_model)

    stimuli = prepare_stimuli(voice)
    passages = stimuli["passages"]

    # Manifest of 10 diverse interruption scenarios + 2 transient noise trials
    manifest = [
        # 1. Short passage, early interruption
        ("Trial-01", "short_car", "stimulus_wait", 0.40, True),
        # 2. Short passage, mid-sentence interruption
        ("Trial-02", "short_appointment", "stimulus_monday", 0.80, True),
        # 3. Medium passage, early interruption
        ("Trial-03", "medium_plane", "stimulus_wait", 0.50, True),
        # 4. Medium passage, mid-sentence interruption
        ("Trial-04", "medium_plane", "stimulus_monday", 1.20, True),
        # 5. Medium passage, late interruption
        ("Trial-05", "medium_physics", "stimulus_wait", 2.00, True),
        # 6. Long passage, early interruption
        ("Trial-06", "long_jupiter", "stimulus_wait", 0.60, True),
        # 7. Long passage, mid-sentence interruption
        ("Trial-07", "long_jupiter", "stimulus_monday", 1.50, True),
        # 8. Long passage, late interruption
        ("Trial-08", "long_jupiter", "stimulus_wait", 3.00, True),
        # 9. Appointment rescheduling (Task 2 canonical prompt: "Wait, can we move it to Monday?")
        ("Trial-09", "short_appointment", "stimulus_monday", 1.00, True),
        # 10. Multi-sentence complex interruption
        ("Trial-10", "medium_physics", "stimulus_monday", 1.80, True),
        # 11. False-alarm stress test: 64 ms white noise (MUST NOT abort)
        ("Trial-11-Click", "medium_plane", "transient_click", 0.60, False),
        # 12. False-alarm stress test: same noise at another offset (MUST NOT abort)
        ("Trial-12-Click", "long_jupiter", "transient_click", 1.00, False),
    ]

    speech = manifest[:-2]
    manifest = [(f"Trial-{i+1:02d}", *speech[i % len(speech)][1:])
                for i in range(args.trials)] + manifest[-2:]
    results: list[dict[str, Any]] = []

    print("\nExecuting interruption trials across PortAudio hardware engine...")
    print(f"{'ID':<15} | {'Type':<12} | {'Inject':<7} | {'Sustained':<10} | {'Abort API':<9} | {'VAD to return':<12} | {'Outcome':<8}")
    print("-" * 88)

    for trial_id, passage_key, stim_key, inject_delay, expect_abort in manifest:
        text, audio = passages[passage_key]
        stim_audio = stimuli[stim_key]

        trial_type = "Barge-In" if expect_abort else "Noise Stress"
        record = run_interruption_trial(
            trial_id=trial_id,
            agent_text=text,
            agent_audio=audio,
            sample_rate=voice.config.sample_rate,
            stimulus_audio_16k=stim_audio,
            inject_delay_sec=inject_delay,
            vad=vad,
            volume=args.volume,
            expect_abort=expect_abort,
        )
        record.update(voice=args.voice_model.name, passage=passage_key, stimulus=stim_key,
                      volume=args.volume, watermark_ms=160, probability_threshold=0.80)
        results.append(record)

        if record["interrupted"]:
            t_int = f"{record['vad_to_abort_return_ms']:.1f} ms"
            t_qual = f"{record['watermark_qualification_ms']:.1f} ms"
            t_hw = f"{record['abort_call_ms']:.1f} ms"
            outcome = "ABORT OK"
        else:
            t_int = "N/A (Ignored)"
            t_qual = "N/A"
            t_hw = "N/A"
            outcome = "IGNORED OK" if not expect_abort else "FAILED"

        if not record["passed"]:
            outcome = "INVALID" if not record["valid"] else "FAILED"
        print(
            f"{trial_id:<15} | {trial_type:<12} | {inject_delay:>5.2f}s | {t_qual:>10} | {t_hw:>9} | {t_int:>12} | {outcome:<8}"
        )
        time.sleep(0.05)

    # Save structured JSONL log
    with open(args.log_file, "x", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved structured benchmark records to: {args.log_file}")

    positives = [r for r in results if r["expected_abort"]]
    negatives = [r for r in results if not r["expected_abort"]]
    durations = sorted(r["vad_to_abort_return_ms"] for r in positives if r["passed"])
    print(f"Successful interruptions: {len(durations)}/{len(positives)}")
    print(f"Noise rejected: {sum(r['passed'] for r in negatives)}/{len(negatives)}")
    if durations:
        print("First qualifying VAD decision to abort return (ms), successful trials only")
        print(f"median={np.median(durations):.2f} p95={durations[math.ceil(.95*len(durations))-1]:.2f} "
              f"min={min(durations):.2f} max={max(durations):.2f}")
    if not all(r["passed"] for r in results):
        raise SystemExit("Benchmark failures recorded. Inspect the JSONL log.")


if __name__ == "__main__":
    try:
        main()
    except PiperModelError as exc:
        raise SystemExit(str(exc)) from None
