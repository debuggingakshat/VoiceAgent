# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Local Cori HTTP experiment. One client per worker, one request at a time."""

import argparse
import http.client as http
import json
import math
import struct
import time
from dataclasses import dataclass

import numpy as np

RATE = 22050
MAX_BYTES = 44 + RATE * 2 * 60
# Piper 1.8.0 uses Python's wave writer with a 44-byte PCM header.
HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")


class PiperHTTPError(Exception):
    """An unavailable server, failed request or invalid audio response."""


def decode_cori(data: bytes, content_type: str) -> np.ndarray:
    """Validate Piper's specific WAV layout before interpreting any sample."""
    mime = content_type.partition(";")[0].strip().lower()
    # Flask labels the untyped byte response text/html in Piper 1.8.0.
    if mime not in {"audio/wav", "audio/x-wav", "text/html"}:
        raise PiperHTTPError("Unexpected response content type")
    size = len(data)
    if size <= HEADER.size or size > MAX_BYTES or size % 2:
        raise PiperHTTPError("Invalid WAV length")
    expected = (b"RIFF", size - 8, b"WAVE", b"fmt ", 16, 1, 1, RATE,
                RATE * 2, 2, 16, b"data", size - HEADER.size)
    if HEADER.unpack_from(data) != expected:
        raise PiperHTTPError("Expected a complete Cori WAV (mono PCM16, 22050 Hz)")
    return np.frombuffer(data, dtype="<i2", offset=HEADER.size).astype(np.float32) / 32768.0


@dataclass
class Reply:
    samples: np.ndarray
    content_type: str
    encode_ms: float
    headers_ms: float
    transfer_ms: float
    decode_ms: float
    reused: bool

    @property
    def total_ms(self) -> float:
        return self.encode_ms + self.headers_ms + self.transfer_ms + self.decode_ms


class PiperClient:
    def __init__(self, port: int = 5105, timeout: float = 5.0):
        if not 1 <= port <= 65535 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid port or socket timeout")
        self.connection = http.HTTPConnection("127.0.0.1", port, timeout=timeout)

    def close(self) -> None:
        self.connection.close()

    def synthesize(self, text: str) -> Reply:
        if not text.strip():
            raise ValueError("Provide non-empty text")
        conn = self.connection
        reused = conn.sock is not None
        start = time.perf_counter()
        body = json.dumps({"text": text.strip()}, ensure_ascii=False).encode("utf-8")
        sent = time.perf_counter()
        try:
            conn.request("POST", "/synthesize", body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                headers = time.perf_counter()
                if response.status != 200:
                    raise PiperHTTPError(f"Piper returned HTTP {response.status}")
                mime = response.getheader("Content-Type") or ""
                length = response.length
                if length is None or not HEADER.size < length <= MAX_BYTES:
                    raise PiperHTTPError("Expected Content-Length for up to 60 seconds of WAV")
                data = response.read()
                received = time.perf_counter()
            samples = decode_cori(data, mime)
        except (OSError, http.HTTPException, PiperHTTPError) as exc:
            conn.close()
            if isinstance(exc, PiperHTTPError):
                raise
            if isinstance(exc, TimeoutError):
                raise PiperHTTPError("Piper socket timed out") from exc
            if isinstance(exc, ConnectionRefusedError):
                raise PiperHTTPError(f"No Piper listener at 127.0.0.1:{conn.port}") from exc
            raise PiperHTTPError(f"Failed to receive complete Piper response: {exc}") from exc
        end = time.perf_counter()
        return Reply(samples, mime, (sent-start)*1000, (headers-sent)*1000,
                     (received-headers)*1000, (end-received)*1000, reused)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--port", type=int, default=5105)
    parser.add_argument("--timeout", type=float, default=5, help="Socket timeout in seconds")
    parser.add_argument("--play", action="store_true", help="Play once at 15%% digital gain")
    args = parser.parse_args()
    try:
        client = PiperClient(args.port, args.timeout)
        try:
            r = client.synthesize(args.text)
        finally:
            client.close()
    except (ValueError, PiperHTTPError) as exc:
        parser.exit(1, f"Piper: {exc}\n")
    print(f"{r.content_type} | validated PCM16 mono {RATE} Hz | "
          f"{len(r.samples)} frames | {len(r.samples)/RATE:.3f} s")
    print(f"Encode {r.encode_ms:.3f} ms | request through headers {r.headers_ms:.3f} ms | "
          f"body {r.transfer_ms:.3f} ms | decode {r.decode_ms:.3f} ms | ready {r.total_ms:.3f} ms")
    if args.play:
        import sounddevice as sd
        sd.play(r.samples * .15, RATE, blocking=True)


if __name__ == "__main__":
    main()
