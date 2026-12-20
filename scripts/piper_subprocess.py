# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Experimental single-worker Piper adapter. Own it across turns and close on exit."""

import math
import multiprocessing as mp
import re
import time
from collections.abc import Iterator
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from threading import Event

import numpy as np

from text_chunker import TextChunker
from piper_adapters import DirectPiper
from piper_loader import DEFAULT_MODEL_PATH, load_piper_voice


class PiperWorkerError(RuntimeError):
    """The current request failed. A later request can start a fresh worker."""


def _worker(conn):
    with conn:
        try:
            engine = DirectPiper(load_piper_voice(DEFAULT_MODEL_PATH))
            conn.send((0, engine.sample_rate))
            while (job := conn.recv()) is not None:
                request, text = job
                conn.send((request, engine.render(text)))
        except EOFError:
            return
        except Exception as exc:
            conn.send((None, f"{type(exc).__name__}: {exc}"))


def _exchange(conn, job):
    # Keep blocking pipe I/O off the caller, including partial audio transfers.
    if job is not None:
        conn.send(job)
    return conn.recv()


def stream_phrases(text: str, chunker: TextChunker) -> Iterator[str]:
    """Feed fixed text incrementally so later punctuation cannot mask early breaks."""
    for word in re.finditer(r"\s+|\S+", text):
        yield from chunker.add_token(word.group())
    yield from chunker.flush()


class SubprocessPiper:
    """One caller at a time. Each Future owns its reply, even after cancellation."""

    def __init__(self, *, startup_timeout=10.0, render_timeout=5.0):
        for limit in (startup_timeout, render_timeout):
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("Timeout must be positive and finite")
        self._startup_timeout = startup_timeout
        self._render_timeout = render_timeout
        self._process = None
        self._closed = False
        self._request = 0
        self._start(Event())

    def _start(self, stop):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(child,), daemon=True)
        try:
            process.start()
        except OSError as exc:
            self._conn.close()
            raise PiperWorkerError(f"Cannot start Piper worker: {exc}") from exc
        finally:
            child.close()
        self._process = process
        self._pool = ThreadPoolExecutor(max_workers=1)
        try:
            rate = self._receive(None, stop, self._startup_timeout)
            if rate != 22050:
                raise PiperWorkerError("Unexpected Cori sample rate")
            self.sample_rate = rate
        except BaseException:
            self._discard()
            raise

    def _receive(self, job, stop, limit):
        phase = "startup" if job is None else "synthesis"
        deadline = time.monotonic() + limit
        future = self._pool.submit(_exchange, self._conn, job)
        try:
            while not wait([future], timeout=0.002).done:
                if stop.is_set():
                    future.cancel()
                    raise CancelledError()
                if time.monotonic() >= deadline:
                    raise PiperWorkerError(f"Piper {phase} timed out after {limit:g}s")
            if stop.is_set():
                raise CancelledError()
            received, result = future.result()
        except (EOFError, OSError) as exc:
            raise PiperWorkerError(f"Piper worker disconnected during {phase}") from exc
        if received is None:
            raise PiperWorkerError(f"Piper {phase} failed: {result}")
        if received != (0 if job is None else job[0]):
            raise PiperWorkerError("Unexpected Piper request ID")
        return result

    def render(self, text: str) -> np.ndarray:
        return self.render_interruptible(text, Event())

    def render_interruptible(self, text: str, stop: Event) -> np.ndarray:
        if self._closed:
            raise PiperWorkerError("Piper adapter is closed")
        if stop.is_set():
            raise CancelledError()
        if not text.strip():
            raise ValueError("Provide non-empty text")
        if self._process is not None and not self._process.is_alive():
            self._discard()
        if self._process is None:
            self._start(stop)
        self._request += 1
        try:
            audio = self._receive((self._request, text), stop, self._render_timeout)
            if (not isinstance(audio, np.ndarray) or audio.dtype != np.float32
                    or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all()):
                raise PiperWorkerError("Invalid Piper audio")
            return audio
        except PiperWorkerError:
            self._discard()
            raise

    def stream(self, text: str, stop: Event) -> Iterator[tuple[str, np.ndarray]]:
        """Yield a labeled phrase as soon as it is ready. No speculative work."""
        if not text.strip():
            raise ValueError("Provide non-empty text")
        chunker = TextChunker(enable_phrase_streaming=True)
        for phrase in stream_phrases(text, chunker):
            yield phrase, self.render_interruptible(phrase, stop)

    def close(self):
        self._closed = True
        self._discard(graceful=True)

    def _discard(self, graceful=False):
        process = self._process
        if process is None:
            return
        if graceful and process.is_alive():
            self._pool.submit(self._conn.send, None)
            process.join(0.25)
        if process.is_alive():
            process.terminate()
            process.join(0.25)
        if process.is_alive():
            process.kill()
            process.join(1)
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._conn.close()
        process.close()
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
