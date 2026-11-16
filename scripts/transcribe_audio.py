"""Transcribe 16 kHz audio using local whisper.cpp (persistent server or CLI fallback)."""

from __future__ import annotations

import argparse
import atexit
import io
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave

import numpy as np


DEFAULT_MODEL_PATH = Path("external/whisper.cpp/models/ggml-base.en.bin")
DEFAULT_CLI_PATH = Path("external/whisper.cpp/build/bin/whisper-cli")
DEFAULT_SERVER_BINARY = Path("external/whisper.cpp/build/bin/whisper-server")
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

    def is_running(self) -> bool:
        """Check if whisper-server is already active and responding on loopback."""
        try:
            req = Request(self.url)
            urlopen(req, timeout=0.5)
            return True
        except HTTPError:
            # Server responded with 404/405, meaning the HTTP port is bound and active
            return True
        except Exception:
            return False

    def ensure_running(self, timeout_sec: float = 4.0) -> bool:
        """Ensure whisper-server is running, launching it if necessary."""
        if self.is_running():
            return True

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
        ]
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._owns_process = True

        # Wait for port to become active
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_sec:
            if self.is_running():
                return True
            time.sleep(0.08)

        return False

    def shutdown(self) -> None:
        """Terminate the server process if launched by this manager."""
        if self._owns_process and self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=2.0)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            finally:
                self.process = None
                self._owns_process = False


# Module-level default manager
_DEFAULT_MANAGER: WhisperServerManager | None = None


def get_default_server_manager() -> WhisperServerManager:
    """Get or initialize the process-wide WhisperServerManager."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = WhisperServerManager()
        atexit.register(_DEFAULT_MANAGER.shutdown)
    return _DEFAULT_MANAGER


def clean_transcript(raw_text: str) -> str:
    """Strip whitespace and bracketed non-speech annotations."""
    stripped = raw_text.strip()
    if NON_SPEECH_PATTERN.match(stripped):
        return ""
    # Remove any trailing / leading artifacts
    return stripped


def build_multipart_body(wav_bytes: bytes, filename: str = "audio.wav") -> tuple[bytes, str]:
    """Construct a standard multipart/form-data payload with the audio file."""
    boundary = f"----VoiceAgentBoundary{int(time.time() * 1000)}"
    body = io.BytesIO()

    # Form field: file
    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"))
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(wav_bytes)
    body.write(b"\r\n")

    # Form field: response_format = json
    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(b'Content-Disposition: form-data; name="response_format"\r\n\r\n')
    body.write(b"json\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))
    content_type = f"multipart/form-data; boundary={boundary}"
    return body.getvalue(), content_type


def transcribe_via_server(wav_bytes: bytes, server_url: str = DEFAULT_SERVER_URL, timeout: float = 10.0) -> str:
    """Send WAV bytes to a running whisper-server instance via HTTP POST."""
    data, content_type = build_multipart_body(wav_bytes)
    req = Request(
        server_url,
        data=data,
        headers={"Content-Type": content_type},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as response:
        resp_data = json.loads(response.read().decode("utf-8"))
        return resp_data.get("text", "")


def transcribe_via_cli(
    wav_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    cli_path: Path = DEFAULT_CLI_PATH,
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
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    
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
) -> tuple[str, float, str]:
    """Transcribe audio (path or numpy array) returning (clean_text, latency_ms, engine_used)."""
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
    if autostart_server and server_url == DEFAULT_SERVER_URL:
        manager = get_default_server_manager()
        manager.ensure_running()

    # Attempt 1: Try persistent whisper-server
    try:
        raw_text = transcribe_via_server(wav_bytes, server_url=server_url)
        engine_used = "whisper-server (loopback)"
    except (URLError, TimeoutError, ConnectionRefusedError):
        if not allow_cli_fallback:
            raise
        # Fallback to CLI
        engine_used = "whisper-cli (subprocess fallback)"
        if wav_path is None:
            # Write temporary WAV for CLI
            temp_path = Path("recordings/derived/_temp_turn_audio.wav")
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(wav_bytes)
            raw_text = transcribe_via_cli(temp_path)
            temp_path.unlink(missing_ok=True)
        else:
            raw_text = transcribe_via_cli(wav_path)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    clean_text = clean_transcript(raw_text)
    return clean_text, latency_ms, engine_used


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio using whisper.cpp")
    parser.add_argument("file", type=Path, help="path to 16 kHz WAV audio file")
    args = parser.parse_args()

    print(f"Transcribing: {args.file}...")
    text, latency_ms, engine = transcribe(args.file)
    print(f"Engine: {engine}")
    print(f"Latency: {latency_ms:.2f} ms")
    print(f"Transcript: \"{text}\"")


if __name__ == "__main__":
    main()
