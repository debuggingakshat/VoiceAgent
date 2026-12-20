# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Phrase-level TTS boundary. The caller owns the voice or HTTP connection."""

from typing import Protocol

import numpy as np
from piper import PiperVoice

from piper_http_client import RATE, PiperClient
from piper_loader import cori_speech_text, speech_text


class PhraseSynthesizer(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def render(self, text: str) -> np.ndarray:
        """Return one complete phrase as mono float32 audio."""
        ...


class DirectPiper:
    def __init__(self, voice: PiperVoice):
        self.voice = voice
        self.sample_rate = voice.config.sample_rate

    def render(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError("Provide non-empty text")
        parts = [chunk.audio_float_array for chunk in self.voice.synthesize(speech_text(self.voice, text.strip()))]
        if not parts:
            raise ValueError("Piper generated no audio")
        return np.concatenate(parts, dtype=np.float32)


class HTTPPiper:
    sample_rate = RATE

    def __init__(self, client: PiperClient):
        self.client = client

    def render(self, text: str) -> np.ndarray:
        return self.client.synthesize(cori_speech_text(text)).samples
