# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check local Piper assets once per voice load, outside the synthesis loop."""

import hashlib
import json
import math
from pathlib import Path

from piper.config import PiperConfig
from piper.voice import PiperVoice

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models/piper/cori-med.onnx"
CORI_MODEL = "1899f98e5fb8310154f3c2973f4b8a929ba7245e722b3d3a85680b833d95f10d"
CORI_CONFIG = "4e4e862c06be95e268cb2edeb18eed39b4fc51c515d808ed3c51404f20e96fea"


class PiperModelError(ValueError):
    """A voice cannot be used with its supplied configuration."""


def _check_config(data: bytes) -> PiperConfig:
    try:
        cfg = PiperConfig.from_dict(json.loads(data))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON at line {exc.lineno}, column {exc.colno}") from exc
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"missing or invalid Piper setting ({exc})") from exc

    for key in ("sample_rate", "num_symbols", "num_speakers", "hop_length"):
        value = getattr(cfg, key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(cfg.espeak_voice, str) or not cfg.espeak_voice.strip():
        raise ValueError("invalid espeak.voice")
    for key in ("length_scale", "noise_scale", "noise_w_scale"):
        value = getattr(cfg, key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
    if cfg.length_scale == 0:
        raise ValueError("length_scale must be positive")
    mapping = cfg.phoneme_id_map
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("missing phoneme mappings")
    for ids in mapping.values():
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < cfg.num_symbols for i in ids):
            raise ValueError("invalid phoneme IDs for num_symbols")
    return cfg


def load_piper_voice(model_path: Path | str) -> PiperVoice:
    model = Path(model_path)
    config = Path(f"{model}.json")
    hint = "Use the matching ONNX and .onnx.json files from one release. See README.md for Cori."
    if model.suffix.lower() == ".json":
        raise PiperModelError(f"Expected a Piper ONNX model, received {model}. Pass the .onnx path.")
    for path in (model, config):
        try:
            if not path.is_file():
                raise PiperModelError(f"Missing Piper file: {path}. {hint}")
            if not path.stat().st_size:
                raise PiperModelError(f"Empty Piper file: {path}. {hint}")
        except OSError as exc:
            raise PiperModelError(f"Cannot read {path}: {exc.strerror}. Check file permissions.") from exc
    try:
        data = config.read_bytes()
        cfg = _check_config(data)
    except OSError as exc:
        raise PiperModelError(f"Cannot read {config}: {exc.strerror}") from exc
    except (ValueError, OverflowError, RecursionError) as exc:
        raise PiperModelError(f"Invalid Piper configuration {config}: {exc}. {hint}") from exc

    # Recognize a renamed Cori pair too. Unknown custom voices have no pinned hashes.
    try:
        with model.open("rb") as stream:
            weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise PiperModelError(f"Cannot read {model}: {exc.strerror}") from exc
    config_hash = hashlib.sha256(data).hexdigest()
    if model.name == DEFAULT_MODEL_PATH.name or weights_hash == CORI_MODEL or config_hash == CORI_CONFIG:
        if weights_hash != CORI_MODEL or config_hash != CORI_CONFIG:
            bad = model if weights_hash != CORI_MODEL else config
            raise PiperModelError(f"Cori checksum mismatch: {bad}. File changed or wrong voice pair. {hint}")
    try:
        voice = PiperVoice.load(str(model))
    except Exception as exc:
        reason = str(exc).partition("\n")[0] or type(exc).__name__
        raise PiperModelError(f"Cannot load Piper model {model} with {config}: {reason}. {hint}") from exc
    names = {item.name for item in voice.session.get_inputs()}
    expected = {"input", "input_lengths", "scales"}
    if cfg.num_speakers > 1:
        expected.add("sid")
    if names != expected:
        raise PiperModelError(f"Incompatible Piper inputs for {model} and {config} (check speaker count). {hint}")
    if weights_hash == CORI_MODEL:
        setattr(voice, "_voiceagent_cori", True)
    return voice


def cori_speech_text(text: str) -> str:
    """Avoid Cori's unstable duration for the isolated acknowledgement Yes."""
    stripped = text.strip()
    return stripped[:-1] if stripped.lower() == "yes." else text


def speech_text(voice: PiperVoice, text: str) -> str:
    """Adjust synthesis input only for the checksum-verified Cori pair."""
    if getattr(voice, "_voiceagent_cori", False) is True:
        return cori_speech_text(text)
    return text
