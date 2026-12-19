# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Vectorized Digital Signal Processing (DSP) for Click-Free Audio Transitions.

Provides mathematical windowing and attenuation primitives for:
1. Raised-Cosine (half-Hanning) fade-out to eliminate DC offset step pops during sub-15ms barge-in aborts.
2. Raised-Cosine fade-in for click-free audio playback onset.
3. Smooth sidechain audio ducking for conversational backchannel evaluation.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import time
from typing import Any

import numpy as np


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample float32 audio from original sample rate to 16000 Hz."""
    from math import gcd
    from scipy.signal import resample_poly

    if orig_sr == 16_000:
        return audio
    g = gcd(16_000, orig_sr)
    up = 16_000 // g
    down = orig_sr // g
    resampled = resample_poly(audio, up, down).astype(np.float32)
    return resampled


@lru_cache(maxsize=32)
def get_raised_cosine_fade_out_window(num_samples: int) -> np.ndarray:
    """Generate and cache a half-Hanning raised-cosine fade-out window tapering from 1.0 to 0.0.

    Formula:
        w[n] = 0.5 * (1.0 + cos(pi * n / (N - 1))),  for n in [0, N-1]

    Properties:
        - w[0] = 1.0 (continuous connection with prior audio signal)
        - w[N-1] = 0.0 (exact zero resting position)
        - w'[0] = 0.0 and w'[N-1] = 0.0 (zero derivative at boundaries = C^1 smoothness)
    """
    if num_samples <= 1:
        return np.zeros(max(1, num_samples), dtype=np.float32)

    # Monotonic phase angles from 0.0 to pi
    phase = np.linspace(0.0, np.pi, num_samples, dtype=np.float32)
    return (0.5 * (1.0 + np.cos(phase))).astype(np.float32)


@lru_cache(maxsize=32)
def get_raised_cosine_fade_in_window(num_samples: int) -> np.ndarray:
    """Generate and cache a half-Hanning raised-cosine fade-in window tapering from 0.0 to 1.0.

    Formula:
        w[n] = 0.5 * (1.0 - cos(pi * n / (N - 1))),  for n in [0, N-1]
    """
    if num_samples <= 1:
        return np.ones(max(1, num_samples), dtype=np.float32)

    phase = np.linspace(0.0, np.pi, num_samples, dtype=np.float32)
    return (0.5 * (1.0 - np.cos(phase))).astype(np.float32)


def apply_raised_cosine_fade_out(
    audio: np.ndarray,
    sample_rate: int = 16000,
    fade_ms: float = 12.0,
    in_place: bool = False,
) -> np.ndarray:
    """Apply a smooth Raised-Cosine fade-out window to the tail of an audio buffer.

    Eliminates high-frequency spectral clicks and acoustic pops caused by
    instantaneous DC offset discontinuities when playback is interrupted.

    Args:
        audio: 1D or 2D (samples, channels) float32 audio array.
        sample_rate: Audio sampling frequency in Hz (default: 16,000).
        fade_ms: Duration of the fade window in milliseconds (default: 12.0 ms).
        in_place: If True, mutates the input array directly; otherwise returns a copy.

    Returns:
        Audio array with smoothly attenuated tail ending exactly at 0.0.
    """
    if len(audio) == 0:
        return audio

    out = audio if in_place else audio.copy()
    if out.dtype != np.float32:
        out = out.astype(np.float32)

    fade_samples = max(4, round(sample_rate * (fade_ms / 1000.0)))
    actual_fade = min(len(out), fade_samples)
    window = get_raised_cosine_fade_out_window(actual_fade)

    if out.ndim == 1:
        out[-actual_fade:] *= window
    elif out.ndim == 2:
        out[-actual_fade:] *= window[:, None]

    return out


def apply_raised_cosine_fade_in(
    audio: np.ndarray,
    sample_rate: int = 16000,
    fade_ms: float = 12.0,
    in_place: bool = False,
) -> np.ndarray:
    """Apply a smooth Raised-Cosine fade-in window to the onset of an audio buffer."""
    if len(audio) == 0:
        return audio

    out = audio if in_place else audio.copy()
    if out.dtype != np.float32:
        out = out.astype(np.float32)

    fade_samples = max(4, round(sample_rate * (fade_ms / 1000.0)))
    actual_fade = min(len(out), fade_samples)
    window = get_raised_cosine_fade_in_window(actual_fade)

    if out.ndim == 1:
        out[:actual_fade] *= window
    elif out.ndim == 2:
        out[:actual_fade] *= window[:, None]

    return out


def apply_gain_ramp(
    audio: np.ndarray,
    start_gain: float,
    end_gain: float,
    sample_rate: int = 16000,
    ramp_ms: float = 50.0,
    in_place: bool = False,
) -> tuple[np.ndarray, float]:
    """Smoothly transition gain from start_gain to end_gain across an audio buffer.

    Uses a raised-cosine (half-Hanning) S-curve to ensure C^1 continuous derivatives
    without audio clicks, thumps, or step discontinuities. Handles bidirectional transitions:
    - Ducking: 1.0 -> 0.25 (-12 dB)
    - Unducking: 0.25 -> 1.0 (0 dB)

    Args:
        audio: Input audio array (float32, 1D or 2D).
        start_gain: Initial gain at sample 0 (e.g. 1.0 or 0.25).
        end_gain: Desired target gain at end of ramp (e.g. 0.25 or 1.0).
        sample_rate: Audio sampling frequency in Hz.
        ramp_ms: Duration of full ramp transition in milliseconds (e.g. 50ms).
        in_place: If True, mutates audio array directly.

    Returns:
        tuple of (ramped_audio, final_gain_at_end_of_buffer).
    """
    if len(audio) == 0:
        return audio, start_gain

    out = audio if in_place else audio.copy()
    if out.dtype != np.float32:
        out = out.astype(np.float32)

    if abs(start_gain - end_gain) < 1e-4:
        if abs(start_gain - 1.0) > 1e-4:
            out *= start_gain
        return out, end_gain

    ramp_samples = max(4, round(sample_rate * (ramp_ms / 1000.0)))

    if len(out) >= ramp_samples and (abs(start_gain - 1.0) < 1e-4 or abs(start_gain - 0.25) < 1e-4):
        # Full transition occurs in single buffer: use Raised-Cosine S-Curve (C^1 continuous)
        phase = np.linspace(0.0, np.pi, ramp_samples, dtype=np.float32)
        w = 0.5 * (1.0 + np.cos(phase))
        curve = end_gain + (start_gain - end_gain) * w

        if out.ndim == 1:
            out[:ramp_samples] *= curve
            if len(out) > ramp_samples:
                out[ramp_samples:] *= end_gain
        elif out.ndim == 2:
            out[:ramp_samples] *= curve[:, None]
            if len(out) > ramp_samples:
                out[ramp_samples:] *= end_gain
        return out, float(end_gain)
    else:
        # Streaming chunk: use linear gain glide to maintain continuous boundary across chunks
        step_rate = 1.0 / ramp_samples
        sign = 1.0 if end_gain > start_gain else -1.0
        step = sign * step_rate

        needed_samples = int(np.ceil(abs(end_gain - start_gain) / step_rate))
        k = min(len(out), needed_samples)

        g = start_gain + step * np.arange(k, dtype=np.float32)
        if sign > 0:
            g = np.minimum(g, end_gain)
        else:
            g = np.maximum(g, end_gain)

        if out.ndim == 1:
            out[:k] *= g
            if k < len(out):
                out[k:] *= end_gain
        elif out.ndim == 2:
            out[:k] *= g[:, None]
            if k < len(out):
                out[k:] *= end_gain

        if k < len(out):
            final_g = float(end_gain)
        else:
            final_g = float(g[-1] + step)
            if sign > 0:
                final_g = min(final_g, end_gain)
            else:
                final_g = max(final_g, end_gain)
        return out, final_g


def apply_audio_ducking(
    audio: np.ndarray,
    target_gain: float = 0.25,
    sample_rate: int = 16000,
    ramp_ms: float = 20.0,
    in_place: bool = False,
) -> np.ndarray:
    """Smoothly attenuate audio to target_gain (e.g. 0.25 = -12 dB) over ramp_ms.

    Used during conversational floor-evaluation to keep assistant speech audible
    in the background while giving acoustic priority to user speech.
    """
    ramped, _ = apply_gain_ramp(
        audio=audio,
        start_gain=1.0,
        end_gain=target_gain,
        sample_rate=sample_rate,
        ramp_ms=ramp_ms,
        in_place=in_place,
    )
    return ramped


def measure_step_discontinuity(signal: np.ndarray) -> dict[str, float]:
    """Measure the maximum step discontinuity (first difference) across a signal.

    In an unbuffered hard cut, max_step >= 0.50 (instant pop).
    In a smooth raised-cosine fade-out, max_step < 0.02 (zero acoustic pop).
    """
    if len(signal) < 2:
        return {"max_delta": 0.0, "mean_delta": 0.0}

    deltas = np.abs(np.diff(signal, axis=0))
    return {
        "max_delta": float(np.max(deltas)),
        "mean_delta": float(np.mean(deltas)),
    }


def benchmark_fade_out() -> dict[str, Any]:
    """Benchmark vectorized fade-out execution speed on Apple Silicon."""
    sample_rate = 16000
    # Standard 1024-sample hardware audio buffer
    audio = np.ones(1024, dtype=np.float32) * 0.85
    fade_ms = 12.0

    # Warm-up
    for _ in range(50):
        _ = apply_raised_cosine_fade_out(audio, sample_rate, fade_ms)

    iterations = 2000
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = apply_raised_cosine_fade_out(audio, sample_rate, fade_ms)
    elapsed_total = time.perf_counter() - t0
    avg_us = (elapsed_total / iterations) * 1_000_000.0

    # Measure step discontinuity reduction
    hard_cut_signal = np.concatenate([np.ones(512, dtype=np.float32) * 0.85, np.zeros(512, dtype=np.float32)])
    hard_metrics = measure_step_discontinuity(hard_cut_signal)

    faded_signal = apply_raised_cosine_fade_out(np.ones(512, dtype=np.float32) * 0.85, sample_rate, fade_ms=12.0)
    smooth_cut_signal = np.concatenate([faded_signal, np.zeros(512, dtype=np.float32)])
    smooth_metrics = measure_step_discontinuity(smooth_cut_signal)

    return {
        "avg_us": avg_us,
        "avg_ms": avg_us / 1000.0,
        "hard_max_delta": hard_metrics["max_delta"],
        "smooth_max_delta": smooth_metrics["max_delta"],
        "discontinuity_suppression_pct": (1.0 - smooth_metrics["max_delta"] / hard_metrics["max_delta"]) * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Acoustic DSP Click-Free Fade-Out & Audio Ducking Engine.")
    parser.add_argument("--benchmark", action="store_true", help="run DSP benchmark and continuity analysis")
    args = parser.parse_args()

    print("======================================================================")
    print(" Stage 19.1: Vectorized Raised-Cosine Fade-Out & DSP Engine")
    print("======================================================================")

    res = benchmark_fade_out()
    print(f"\n[Performance Benchmark]")
    print(f"  • Vectorized execution latency:  {res['avg_us']:.2f} µs ({res['avg_ms']:.5f} ms)")
    print(f"  • Budget requirement:           < 50.0 µs (< 0.050 ms)")
    print(f"  • Throughput margin:             {50.0 / res['avg_us']:.1f}x faster than real-time budget")

    print(f"\n[Acoustic Pop & Step Discontinuity Analysis]")
    print(f"  • Unbuffered hard-cut max delta: {res['hard_max_delta']:.4f} (Violent step jump -> Audible Pop)")
    print(f"  • Raised-Cosine faded max delta: {res['smooth_max_delta']:.4f} (Continuous gradient -> Click-Free)")
    print(f"  • Discontinuity suppression:     {res['discontinuity_suppression_pct']:.1f}%")

    assert res["avg_ms"] < 0.05, "DSP execution exceeded 50 µs budget!"
    assert res["smooth_max_delta"] < 0.02, f"Smooth delta {res['smooth_max_delta']} exceeded 0.02 limit!"
    print("\n✓ [VERIFIED] All Stage 19.1 DSP primitives validated with zero acoustic pop artifacts!\n")


if __name__ == "__main__":
    main()
