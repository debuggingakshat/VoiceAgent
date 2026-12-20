# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Experimental single-worker Piper adapter. Own it across turns and close on exit."""

import multiprocessing as mp
import re
from collections.abc import Iterator
from concurrent.futures import CancelledError, ProcessPoolExecutor, wait
from threading import Event

import numpy as np

from text_chunker import TextChunker
from piper_adapters import DirectPiper
from piper_loader import DEFAULT_MODEL_PATH, load_piper_voice

_engine: DirectPiper


def _initialize(current):
    global _current, _engine
    _current = current
    _engine = DirectPiper(load_piper_voice(DEFAULT_MODEL_PATH))


def _rate():
    return _engine.sample_rate


def _render(text, request):
    # A process pool can mark queued jobs running before the child sees them.
    if _current.value != request:
        raise CancelledError()
    samples = _engine.render(text)
    if _current.value != request:
        raise CancelledError()
    return request, samples


def stream_phrases(text: str, chunker: TextChunker) -> Iterator[str]:
    """Feed fixed text incrementally so later punctuation cannot mask early breaks."""
    for word in re.finditer(r"\s+|\S+", text):
        yield from chunker.add_token(word.group())
    yield from chunker.flush()


class SubprocessPiper:
    """One caller at a time. Each Future owns its reply, even after cancellation."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self._current = ctx.Value("Q", 0)
        self._pool = ProcessPoolExecutor(
            max_workers=1, mp_context=ctx, initializer=_initialize, initargs=(self._current,)
        )
        try:
            self.sample_rate = self._pool.submit(_rate).result()
        except BaseException:
            self.close()
            raise

    def render(self, text: str) -> np.ndarray:
        return self.render_interruptible(text, Event())

    def render_interruptible(self, text: str, stop: Event) -> np.ndarray:
        if stop.is_set():
            raise CancelledError()
        if not text.strip():
            raise ValueError("Provide non-empty text")
        self._current.value += 1
        request = self._current.value
        future = self._pool.submit(_render, text, request)
        while not wait([future], timeout=0.002).done:
            if stop.is_set():
                self._current.value += 1
                future.cancel()
                raise CancelledError()
        if stop.is_set():
            raise CancelledError()
        received, samples = future.result()
        if received != request:
            raise RuntimeError("Unexpected Piper request ID")
        return samples

    def stream(self, text: str, stop: Event) -> Iterator[tuple[str, np.ndarray]]:
        """Yield a labeled phrase as soon as it is ready. No speculative work."""
        if not text.strip():
            raise ValueError("Provide non-empty text")
        chunker = TextChunker(enable_phrase_streaming=True)
        for phrase in stream_phrases(text, chunker):
            yield phrase, self.render_interruptible(phrase, stop)

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
