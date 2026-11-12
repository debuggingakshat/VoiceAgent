"""Check the interpreter and environment before adding audio dependencies."""

import sys


def main() -> None:
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("Expected Python 3.13. Run this with .venv/bin/python.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("No virtual environment detected. Use .venv/bin/python.")
    print(f"Python {sys.version.split()[0]}")
    print("Virtual environment: active")
    print("Environment check passed. Audio and model dependencies are not installed yet.")


if __name__ == "__main__":
    main()
