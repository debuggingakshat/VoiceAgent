# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Transcribe 16 kHz audio using local whisper.cpp (persistent server or CLI fallback)."""

from __future__ import annotations

import argparse
import atexit
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen
import wave

import numpy as np


def _whisper_binary(name: str, directory: Path = Path("external/whisper.cpp/build/bin")) -> Path:
    """Locate both single-config and Visual Studio Release builds."""
    if sys.platform == "win32":
        name += ".exe"
        primary, alternate = directory / "Release" / name, directory / name
    else:
        primary, alternate = directory / name, directory / "Release" / name
    return alternate if not primary.is_file() and alternate.is_file() else primary


DEFAULT_MODEL_PATH = Path("external/whisper.cpp/models/ggml-base.en.bin")
DEFAULT_CLI_PATH = _whisper_binary("whisper-cli")
DEFAULT_SERVER_BINARY = _whisper_binary("whisper-server")
DEFAULT_SERVER_URL = "http://127.0.0.1:8080/inference"

# Common whisper non-speech tags to filter
NON_SPEECH_PATTERN = re.compile(r"^\s*(\[inaudible\]|\[blank_audio\]|\(music\)|\(applause\)|\(bell\))\s*$", re.IGNORECASE)


class WhisperServerManager:
    """Manages the lifecycle of a local resident whisper-server background process."""

    def __init__(
        self,
        server_binary: Path = DEFAULT_SERVER_BINARY,
        model_path: Path = DEFAULT_MODEL_PATH,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> None:
        self.server_binary = server_binary
        self.model_path = model_path
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}/inference"
        self.process: subprocess.Popen[bytes] | None = None
        self._owns_process = False
        self._lifecycle = threading.Lock()

    def is_running(self) -> bool:
        """Check if whisper-server is already active and responding on loopback."""
        try:
            req = Request(f"http://{self.host}:{self.port}/health")
            with urlopen(req, timeout=0.5) as response:
                return json.loads(response.read(4096)) == {"status": "ok"}
        except (OSError, ValueError):
            return False

    def ensure_running(self, timeout_sec: float = 15.0) -> bool:
        """Wait for readiness and avoid launching duplicate workers on a slow start."""
        if self.is_running():
            return True

        with self._lifecycle:
            return self._start_locked(timeout_sec)

    def _start_locked(self, timeout_sec: float) -> bool:
        if not self.server_binary.is_file():
            return False
        if not self.model_path.is_file():
            return False

        cmd = [
            str(self.server_binary),
            "-m", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-t", "4",
            "-nt",
            "--suppress-nst",
            "-nth", "0.60",
        ]
        if self.process is None or self.process.poll() is not None:
            self.process = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            self._owns_process = True

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.is_running():
                return True
            if self.process.poll() is not None:
                break
            time.sleep(0.08)
        return False

    def shutdown(self) -> None:
        """Terminate the server process if launched by this manager."""
        with self._lifecycle:
            self._shutdown_locked()

    def _shutdown_locked(self) -> None:
        if self._owns_process and self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=2.0)
            except Exception:
                try:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
                except Exception:
                    pass
            finally:
                self.process = None
                self._owns_process = False


# Module-level default manager
_DEFAULT_MANAGER = WhisperServerManager()
atexit.register(_DEFAULT_MANAGER.shutdown)


def get_default_server_manager() -> WhisperServerManager:
    """Get or initialize the process-wide WhisperServerManager."""
    return _DEFAULT_MANAGER


def is_whisper_hallucination(
    text: str,
    no_speech_prob: float = 0.0,
    no_speech_threshold: float = 0.60,
) -> bool:
    """Evaluate whether candidate transcript is a Whisper hallucination on noise or silence.

    Defense layers:
    1. Confidence score: no_speech_prob >= no_speech_threshold (default 0.60)
    2. Bracketed / parenthetical descriptors (e.g. [Music], (water splashing), (clicking))
    3. YouTube & web training artifacts (e.g. 'Thank you for watching', 'Please subscribe')
    4. Solitary ghost pronouns (e.g. 'you', 'you.')
    5. Pure punctuation or empty whitespace
    """
    if no_speech_prob >= no_speech_threshold:
        return True

    stripped = text.strip()
    if not stripped:
        return True

    # Strip bracketed/parenthetical tokens to check if any real speech remains
    clean = re.sub(r"\[.*?\]|\(.*?\)", "", stripped).strip()
    if not clean:
        return True

    # Match common YouTube / Web training artifacts
    if re.match(
        r"^(thanks?\s+for\s+watching[\.!]*|thank\s+you[\.!]*|thank\s+you\s+very\s+much[\.!]*|please\s+subscribe[\.!]*|like\s+and\s+subscribe[\.!]*|subtitles\s+by.*)$",
        clean,
        re.IGNORECASE,
    ):
        return True

    # Match solitary phantom pronoun 'you' (Whisper silence prior)
    if re.match(r"^you[\.!\?]*$", clean, re.IGNORECASE):
        return True

    # Match solitary punctuation / non-word symbols
    if re.match(r"^[\s\.\?!,;:\-_~'\"*]+$", clean):
        return True

    return False


def clean_transcript(
    raw_text: str,
    no_speech_prob: float = 0.0,
    no_speech_threshold: float = 0.60,
) -> str:
    """Clean raw transcription text, stripping non-speech annotations and dropping hallucinations.

    Returns:
        Cleaned text string, or empty string '' if identified as a hallucination / non-speech.
    """
    if is_whisper_hallucination(
        raw_text,
        no_speech_prob=no_speech_prob,
        no_speech_threshold=no_speech_threshold,
    ):
        return ""

    # Strip embedded bracketed tags (e.g. "[Music] Hello" -> "Hello")
    cleaned = re.sub(r"\[.*?\]|\(.*?\)", "", raw_text).strip()

    # Re-verify cleaned text after stripping
    if is_whisper_hallucination(
        cleaned,
        no_speech_prob=no_speech_prob,
        no_speech_threshold=no_speech_threshold,
    ):
        return ""

    return cleaned


def build_multipart_body(
    wav_bytes: bytes,
    filename: str = "audio.wav",
    response_format: str = "json",
    extra_fields: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    """Construct a standard multipart/form-data payload with the audio file and form options."""
    boundary = f"----VoiceAgentBoundary{int(time.time() * 1000)}"
    body = io.BytesIO()

    # Form field: file
    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"))
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(wav_bytes)
    body.write(b"\r\n")

    # Form field: response_format
    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(b'Content-Disposition: form-data; name="response_format"\r\n\r\n')
    body.write(response_format.encode("utf-8"))
    body.write(b"\r\n")

    if extra_fields:
        for field_name, field_value in extra_fields.items():
            body.write(f"--{boundary}\r\n".encode("utf-8"))
            body.write(f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'.encode("utf-8"))
            body.write(field_value.encode("utf-8"))
            body.write(b"\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))
    content_type = f"multipart/form-data; boundary={boundary}"
    return body.getvalue(), content_type


def transcribe_via_server_detailed(
    wav_bytes: bytes,
    server_url: str = DEFAULT_SERVER_URL,
    timeout: float = 10.0,
    response_format: str = "json",
    extra_fields: dict[str, str] | None = None,
) -> tuple[str, float, list[dict[str, Any]]]:
    """Send WAV bytes to whisper-server via HTTP POST and return text, no_speech_prob, segments."""
    data, content_type = build_multipart_body(
        wav_bytes,
        response_format=response_format,
        extra_fields=extra_fields,
    )
    req = Request(
        server_url,
        data=data,
        headers={"Content-Type": content_type},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as response:
        resp_data = json.loads(response.read().decode("utf-8"))
        raw_text = str(resp_data.get("text", ""))
        no_speech_prob = 0.0
        raw_segments = resp_data.get("segments", [])
        segments: list[dict[str, Any]] = raw_segments if isinstance(raw_segments, list) else []
        if segments:
            no_speech_probs = [float(s.get("no_speech_prob", 0.0)) for s in segments]
            no_speech_prob = float(np.mean(no_speech_probs)) if no_speech_probs else 0.0
        return raw_text, no_speech_prob, segments


def transcribe_via_server(
    wav_bytes: bytes,
    server_url: str = DEFAULT_SERVER_URL,
    timeout: float = 10.0,
    response_format: str = "json",
    extra_fields: dict[str, str] | None = None,
) -> tuple[str, float]:
    """Send WAV bytes to a running whisper-server instance via HTTP POST.

    Returns:
        (raw_text, no_speech_prob)
    """
    raw_text, no_speech_prob, _ = transcribe_via_server_detailed(
        wav_bytes,
        server_url=server_url,
        timeout=timeout,
        response_format=response_format,
        extra_fields=extra_fields,
    )
    return raw_text, no_speech_prob


def transcribe_via_cli(
    wav_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    cli_path: Path = DEFAULT_CLI_PATH,
    timeout: float = 60.0,
) -> str:
    """Run whisper-cli via local subprocess as a fallback."""
    if not cli_path.is_file():
        raise FileNotFoundError(f"whisper-cli executable not found at: {cli_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Whisper model not found at: {model_path}")

    cmd = [
        str(cli_path),
        "--model", str(model_path),
        "--file", str(wav_path),
        "--language", "en",
        "--no-timestamps",
        "--no-prints",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)
    
    # Filter out miniaudio header lines if present
    lines = [
        line.strip() for line in proc.stdout.splitlines()
        if not line.startswith("read_audio_data:") and line.strip()
    ]
    return " ".join(lines)


def audio_array_to_pcm16_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode float32 samples into standard 16-bit PCM WAV bytes in memory."""
    pcm16 = (samples.flatten() * 32767.0).clip(-32768, 32767).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return bio.getvalue()


def transcribe(
    audio: Path | np.ndarray,
    server_url: str = DEFAULT_SERVER_URL,
    allow_cli_fallback: bool = True,
    autostart_server: bool = True,
    timeout: float = 10.0,
    no_speech_threshold: float = 0.60,
    *,
    token_scores: list[float] | None = None,
    speech_confirmed: bool = False,
) -> tuple[str, float, str]:
    """Return (clean_text, latency_ms, engine_used) for a path or NumPy array.

    Pass a per-request list to collect single-segment token probabilities.
    The list stays empty if scores are unavailable, including CLI fallback.
    """
    t0 = time.perf_counter()

    if isinstance(audio, Path):
        wav_path = audio
        with open(wav_path, "rb") as f:
            wav_bytes = f.read()
    elif isinstance(audio, np.ndarray):
        wav_bytes = audio_array_to_pcm16_wav_bytes(audio, sample_rate=16000)
        wav_path = None
    else:
        raise TypeError(f"Expected Path or numpy.ndarray, got {type(audio)}")

    # Ensure resident whisper-server is active if requested
    ready = True
    if autostart_server and server_url == DEFAULT_SERVER_URL:
        ready = get_default_server_manager().ensure_running()

    # The CLI and plain JSON responses have no token metadata.
    if token_scores is not None:
        token_scores.clear()
    # Attempt 1: Try persistent whisper-server
    try:
        if not ready:
            raise ConnectionRefusedError("Local Whisper service is not ready")
        if token_scores is None:
            raw_text, no_speech_prob = transcribe_via_server(
                wav_bytes, server_url=server_url, timeout=timeout
            )
        else:
            raw_text, no_speech_prob, segments = transcribe_via_server_detailed(
                wav_bytes, server_url=server_url, timeout=timeout, response_format="verbose_json",
                extra_fields={"no_language_probabilities": "true", "token_timestamps": "false"},
            )
            if len(segments) == 1:
                words = segments[0].get("words")
                if isinstance(words, list) and all(
                    isinstance(w, dict) and type(w.get("probability")) in (int, float)
                    for w in words
                ):
                    token_scores.extend(w["probability"] for w in words)
        engine_used = "whisper-server (loopback)"
    except (URLError, TimeoutError, ConnectionRefusedError):
        if not allow_cli_fallback:
            raise
        # Fallback to CLI
        engine_used = "whisper-cli (subprocess fallback)"
        no_speech_prob = 0.0
        if wav_path is None:
            # Concurrent burst classifiers must never share a fallback recording.
            with tempfile.NamedTemporaryFile(suffix=".wav", delete_on_close=False) as temp:
                temp.write(wav_bytes)
                temp.close()
                raw_text = transcribe_via_cli(Path(temp.name), timeout=max(30.0, timeout))
        else:
            raw_text = transcribe_via_cli(wav_path, timeout=max(30.0, timeout))

    # Short courtesies are also common silence artifacts. Only override the
    # text-only filter for endpointed speech with explicit segment evidence.
    if (speech_confirmed and engine_used.startswith("whisper-server")
            and re.fullmatch(r"thank you(?: very much)?[.!]*", raw_text.strip(), re.I)):
        try:
            _, _, evidence = transcribe_via_server_detailed(
                wav_bytes, server_url=server_url, timeout=timeout, response_format="verbose_json",
            )
        except (URLError, TimeoutError, ValueError, TypeError, AttributeError):
            evidence = []
        if len(evidence) == 1 and isinstance(evidence[0], dict):
            segment = evidence[0]
            score = segment.get("no_speech_prob")
            if (isinstance(score, (int, float)) and not isinstance(score, bool)
                    and 0 <= score < no_speech_threshold
                    and str(segment.get("text", "")).strip().casefold() == raw_text.strip().casefold()):
                return raw_text.strip(), (time.perf_counter() - t0) * 1000, engine_used

    latency_ms = (time.perf_counter() - t0) * 1000.0
    clean_text = clean_transcript(
        raw_text,
        no_speech_prob=no_speech_prob,
        no_speech_threshold=no_speech_threshold,
    )
    return clean_text, latency_ms, engine_used


def run_hallucination_self_tests() -> bool:
    """Automated unit tests for Whisper hallucination filter (Stage 18.2B)."""
    print("\n--- Running Whisper Hallucination Filter Self-Tests ---")

    test_cases = [
        # (raw_text, no_speech_prob, expected_is_hallucination)
        (" you\n", 0.0, True),
        ("You.", 0.0, True),
        (" (water splashing)\n", 0.92, True),
        (" [Music] ", 0.0, True),
        ("Thank you.", 0.0, True),
        ("Thanks for watching!", 0.0, True),
        ("Please subscribe.", 0.0, True),
        ("...", 0.0, True),
        ("", 0.0, True),
        ("Yes", 0.0, False),
        ("Stop", 0.0, False),
        ("Tell me two sentences about cars.", 0.0, False),
        ("[Music] Tell me about cars.", 0.0, False),
        ("Bye", 0.0, False),
        ("Exit", 0.0, False),
        ("Hi", 0.0, False),
        ("Valid phrase with high no_speech_prob", 0.75, True),
    ]

    for i, (txt, prob, expected_hal) in enumerate(test_cases, 1):
        is_hal = is_whisper_hallucination(txt, no_speech_prob=prob)
        cleaned = clean_transcript(txt, no_speech_prob=prob)
        assert is_hal == expected_hal, f"Case {i} failed for {repr(txt)}: got {is_hal}, expected {expected_hal}"
        if expected_hal:
            assert cleaned == "", f"Expected empty string for hallucination {repr(txt)}, got {repr(cleaned)}"
        else:
            assert len(cleaned) > 0, f"Expected non-empty string for valid speech {repr(txt)}"
        print(f"  [Pass {i:2d}/17] {repr(txt):35} -> is_hal={is_hal!s:5} -> cleaned={repr(cleaned)}")

    print("\n--- All 17 Whisper Hallucination Tests Passed Cleanly! ---")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio using whisper.cpp")
    parser.add_argument("file", nargs="?", type=Path, default=None, help="path to 16 kHz WAV audio file")
    parser.add_argument(
        "--test-hallucination",
        action="store_true",
        help="run automated unit tests for Whisper hallucination filtering",
    )
    args = parser.parse_args()

    if args.test_hallucination:
        run_hallucination_self_tests()
        return

    if args.file is None:
        parser.error("file is required unless running with --test-hallucination")

    print(f"Transcribing: {args.file}...")
    text, latency_ms, engine = transcribe(args.file)
    print(f"Engine: {engine}")
    print(f"Latency: {latency_ms:.2f} ms")
    print(f"Transcript: \"{text}\"")


if __name__ == "__main__":
    main()
