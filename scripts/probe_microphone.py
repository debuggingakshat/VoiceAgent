# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Probe microphone input levels and sample rates on macOS."""

from __future__ import annotations

import time
import numpy as np
import sounddevice as sd


def main() -> None:
    input_device = sd.query_devices(kind="input")
    native_rate = int(round(input_device["default_samplerate"]))
    print(f"Selected Input Device: {input_device['name']}")
    print(f"Native Hardware Sample Rate: {native_rate} Hz\n")

    for rate in [16000, native_rate]:
        print(f"--- Testing {rate} Hz for 2.5 seconds ---")
        print("Speak normally into your microphone now...")
        try:
            samples = sd.rec(
                int(rate * 2.5),
                samplerate=rate,
                channels=1,
                dtype="float32",
                blocking=True,
            )
        except Exception as error:
            print(f"Error opening stream at {rate} Hz: {error}\n")
            continue

        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0

        print(f"Result for {rate} Hz:")
        print(f"  Peak Amplitude: {peak:.4f}")
        print(f"  RMS Energy:     {rms:.4f}")
        if peak < 0.001:
            print("  Status: SILENCE DETECTED (no signal captured)")
        else:
            print("  Status: SIGNAL DETECTED OK!")
        print()


if __name__ == "__main__":
    main()
