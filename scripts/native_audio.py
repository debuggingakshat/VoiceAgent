# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared lifetime and capture rules for the ctypes audio bridges."""

from functools import wraps
import threading
import time
from typing import Any, Callable, Protocol, TypeVar, ParamSpec, Concatenate


class NativeCapture(Protocol):
    _native_lock: threading.RLock
    sample_rate: int

    def is_running(self) -> bool: ...
    def mic_available(self) -> int: ...


T = TypeVar("T", bound=NativeCapture)
P = ParamSpec("P")
R = TypeVar("R")


def serialized(method: Callable[Concatenate[T, P], R]) -> Callable[Concatenate[T, P], R]:
    """ctypes releases the GIL. Keep the handle alive through the entire call."""
    @wraps(method)
    def call(self: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._native_lock:
            return method(self, *args, **kwargs)
    return call


def wait_for_capture(driver: NativeCapture, count: int) -> None:
    # Both native rings hold 64 Ki samples. Never hold the handle lock while sleeping.
    if count > 65536:
        raise ValueError("Requested capture exceeds native ring capacity")
    deadline = time.monotonic() + count / driver.sample_rate + 0.4
    while driver.is_running() and driver.mic_available() < count:
        if time.monotonic() >= deadline:
            raise TimeoutError("Microphone capture stalled")
        time.sleep(.005)
