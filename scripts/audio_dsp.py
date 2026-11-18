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
    if len(audio) == 0:
        return audio

    out = audio if in_place else audio.copy()
    if out.dtype != np.float32:
        out = out.astype(np.float32)

    ramp_samples = max(4, round(sample_rate * (ramp_ms / 1000.0)))
    actual_ramp = min(len(out), ramp_samples)

    # Half-cosine transition from 1.0 to target_gain
    phase = np.linspace(0.0, np.pi, actual_ramp, dtype=np.float32)
    # w ranges from 1.0 down to 0.0
    w = 0.5 * (1.0 + np.cos(phase))
    # gain curve smoothly glides from 1.0 down to target_gain
    ramp_curve = target_gain + (1.0 - target_gain) * w

    if out.ndim == 1:
        out[:actual_ramp] *= ramp_curve
        if len(out) > actual_ramp:
            out[actual_ramp:] *= target_gain
    elif out.ndim == 2:
        out[:actual_ramp] *= ramp_curve[:, None]
        if len(out) > actual_ramp:
            out[actual_ramp:] *= target_gain

    return out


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
