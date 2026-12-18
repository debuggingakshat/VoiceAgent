# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Prepare reproducible 16 kHz WAV audio files for the 20-interaction benchmark suite.

Generates reference audio with controlled intra-sentence pauses for Category D stress tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np
from piper.voice import PiperVoice
from scipy.signal import resample_poly

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from synthesize_speech import DEFAULT_MODEL_PATH as DEFAULT_PIPER_MODEL, sanitize_text_for_tts


BENCHMARK_PROMPTS_PATH = Path("benchmark/prompts.json")
OUTPUT_DIR = Path("recordings/benchmark")
TARGET_SAMPLE_RATE = 16_000


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample float32 audio from original sample rate to 16000 Hz."""
    if orig_sr == TARGET_SAMPLE_RATE:
        return audio
    # Reduce ratio: 22050 -> 16000: GCD(16000, 22050) = 50 -> 320 / 441
    from math import gcd
    g = gcd(TARGET_SAMPLE_RATE, orig_sr)
    up = TARGET_SAMPLE_RATE // g
    down = orig_sr // g
    resampled = resample_poly(audio, up, down).astype(np.float32)
    return resampled


def synthesize_text_segment(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize a text segment into a normalized float32 array at 16 kHz."""
    clean = sanitize_text_for_tts(text)
    chunks = list(voice.synthesize(clean))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    combined = np.concatenate([c.audio_float_array for c in chunks])
    return resample_to_16k(combined, voice.config.sample_rate)


def save_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """Save float32 samples to a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (samples * 32767.0).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def generate_benchmark_audio(
    manifest_path: Path = BENCHMARK_PROMPTS_PATH,
    output_dir: Path = OUTPUT_DIR,
    model_path: Path = DEFAULT_PIPER_MODEL,
) -> None:
    """Generate all 20 benchmark WAV audio files according to the manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        prompts = json.load(f)

    print(f"Loading Piper voice from {model_path}...")
    t0 = time.perf_counter()
    voice = PiperVoice.load(str(model_path))
    print(f"Voice loaded in {(time.perf_counter() - t0)*1000:.1f} ms.")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating {len(prompts)} benchmark audio files in: {output_dir}/")

    # Standard pre-roll (200 ms) and post-roll silence (1200 ms) to allow VAD to detect start and end
    pre_roll_silence = np.zeros(int(0.200 * TARGET_SAMPLE_RATE), dtype=np.float32)
    post_roll_silence = np.zeros(int(1.200 * TARGET_SAMPLE_RATE), dtype=np.float32)

    for item in prompts:
        item_id = item["id"]
        name = item["name"]
        filename = f"prompt_{item_id:02d}_{name}.wav"
        target_path = output_dir / filename

        t_gen_start = time.perf_counter()
        if "pause_parts" in item and "pause_ms" in item:
            # Category D: Synthesize segments with explicit inserted silence pause
            part1 = synthesize_text_segment(voice, item["pause_parts"][0])
            pause_samples = np.zeros(int((item["pause_ms"] / 1000.0) * TARGET_SAMPLE_RATE), dtype=np.float32)
            part2 = synthesize_text_segment(voice, item["pause_parts"][1])
            audio = np.concatenate([pre_roll_silence, part1, pause_samples, part2, post_roll_silence])
            pause_info = f" (injected pause: {item['pause_ms']} ms)"
        else:
            speech = synthesize_text_segment(voice, item["prompt_text"])
            audio = np.concatenate([pre_roll_silence, speech, post_roll_silence])
            pause_info = ""

        save_pcm16_wav(target_path, audio, TARGET_SAMPLE_RATE)
        dur = len(audio) / TARGET_SAMPLE_RATE
        gen_time = (time.perf_counter() - t_gen_start) * 1000.0
        print(f"  [{item_id:02d}/20] {filename:35s} | {dur:5.2f}s audio | generated in {gen_time:5.1f} ms{pause_info}")

    print(f"\nAll 20 benchmark audio files generated successfully in {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate benchmark audio files.")
    parser.add_argument("--manifest", type=Path, default=BENCHMARK_PROMPTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_PIPER_MODEL)
    args = parser.parse_args()

    generate_benchmark_audio(args.manifest, args.output_dir, args.model)
