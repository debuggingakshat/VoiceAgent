# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Identify synthetic input audio independently of the agent's reply voice."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class FixtureError(ValueError):
    pass


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def voice_identity(model: Path) -> dict[str, str]:
    return {"model": model.name, "model_sha256": digest(model),
            "config_sha256": digest(Path(str(model) + ".json"))}


def fixture_names(prompts: list[dict[str, Any]]) -> list[str]:
    names = [f"prompt_{p['id']:02d}_{p['name']}.wav" for p in prompts]
    if not names or len(set(names)) != len(names) or any(Path(n).name != n for n in names):
        raise FixtureError("Expected unique, non-empty benchmark filenames without directories.")
    return names


def inspect_inputs(folder: Path, manifest: Path, names: list[str]) -> dict[str, Any]:
    for name in names:
        if not (folder / name).is_file():
            raise FixtureError(f"Missing benchmark input: {folder / name}")
    actual = {"manifest_sha256": digest(manifest),
              "files": {name: digest(folder / name) for name in names}}
    record = folder / "fixtures.json"
    if not record.exists():
        return {**actual, "input_voice": {"model": "unknown"}}
    try:
        saved = json.loads(record.read_text(encoding="utf-8"))
        voice = saved["input_voice"]
        for key in ("model", "model_sha256", "config_sha256"):
            if not isinstance(voice[key], str) or not voice[key]:
                raise ValueError
            if key != "model" and not re.fullmatch(r"[0-9a-f]{64}", voice[key]):
                raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise FixtureError(f"Invalid fixture metadata: {record}") from exc
    if any(saved.get(k) != v for k, v in actual.items()):
        raise FixtureError(f"Prompt manifest or WAVs differ from {record}. Restore the matching set.")
    return {**actual, "input_voice": voice}
