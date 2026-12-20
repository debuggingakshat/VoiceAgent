# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the interpreter and environment and audio dependencies without opening an audio stream."""

import sys


def main() -> None:
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Expected Python 3.13. Run this with uv run --frozen python scripts/check_environment.py.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("No virtual environment detected. Use uv run --frozen python scripts/check_environment.py.")
    print(f"Python {sys.version.split()[0]}")
    print("Virtual environment: active")
    import numpy as np
    import scipy
    import sounddevice as sd

    samples = np.zeros(320, dtype=np.float32)
    print(f"NumPy {np.__version__}: sample array created ({samples.size} samples)")
    print(f"SciPy {scipy.__version__}: imported")
    print(f"sounddevice {sd.__version__}: imported")
    print(f"PortAudio: {sd.get_portaudio_version()[1]}")
    print("Environment check passed. No recording or playback was started.")


if __name__ == "__main__":
    main()
