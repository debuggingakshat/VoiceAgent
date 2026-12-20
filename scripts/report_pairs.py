# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate a single paired replay, summarize it and optionally export safe fields."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

METRICS = ("endpoint_ms", "stt_ms", "ttft_ms", "llm_ms", "generation_before_tts_ms",
           "ttfa_ms", "output_delay_ms", "estimated_onset_ms")
PUBLIC = (*METRICS, "id", "warmup", "streaming", "order", "early_cutoff", "silence_ms",
          "input_sha256", "manifest_sha256", "model", "engine", "output_tokens",
          "cached_tokens", "load_ms", "vad_silence_ms")


def group(rows):
    groups = {}
    for row in rows:
        key = (row["warmup"], row["id"])
        variants = groups.setdefault(key, {})
        if row["streaming"] in variants:
            raise ValueError(f"Duplicate mode for {key}")
        variants[row["streaming"]] = row
    pairs = []
    excluded = []
    for key, variants in groups.items():
        if set(variants) != {False, True}:
            raise ValueError(f"Missing mode for {key}")
        base, stream = variants[False], variants[True]
        if {base["order"], stream["order"]} != {1, 2}:
            raise ValueError(f"Invalid trial order for {key}")
        for field in ("input_sha256", "manifest_sha256", "silence_ms", "model", "input_voice", "reply_voice"):
            if base[field] != stream[field]:
                raise ValueError(f"Unmatched {field} for {key}")
        if key[0]:
            continue
        if any(r.get("error") or r.get("early_cutoff") for r in (base, stream)):
            excluded.append(key[1])
            continue
        for row in (base, stream):
            if any(not math.isfinite(row[k]) or row[k] < 0 for k in METRICS):
                raise ValueError(f"Invalid timing for {key}")
            total = sum(row[k] for k in ("endpoint_ms", "stt_ms", "generation_before_tts_ms",
                                         "ttfa_ms", "output_delay_ms"))
            if abs(total - row["estimated_onset_ms"]) > .01:
                raise ValueError(f"Inconsistent timing for {key}")
        pairs.append((base, stream))
    return pairs, excluded


def distribution(values):
    ordered = sorted(values)
    return median(ordered), ordered[math.ceil(len(ordered) * .95) - 1]


def report(rows):
    pairs, excluded = group(rows)
    print("Complete pairs", len(pairs), "excluded prompt IDs", excluded)
    if not pairs:
        raise ValueError("No usable pairs")
    print("Metric                       baseline p50 / p95     streaming p50 / p95")
    for key in METRICS:
        values = [distribution(pair[i][key] for pair in pairs) for i in (0, 1)]
        print(f"{key:28}", "   ".join(f"{m:8.2f} / {p:8.2f}" for m, p in values))
    gains = [a["estimated_onset_ms"] - b["estimated_onset_ms"] for a, b in pairs]
    print("Streaming wins", sum(g > 0 for g in gains), "paired median saving", round(median(gains), 2))
    for order in (1, 2):
        subset = [g for g, (_, row) in zip(gains, pairs) if row["order"] == order]
        if subset:
            print("Streaming position", order, "pairs", len(subset), "median saving", round(median(subset), 2))


def public_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest for export")
    return value


def public_voice(voice):
    # Custom filenames can identify a speaker or a client.
    name = voice["model"]
    if name in ("unknown", "cori-med.onnx", "en_US-lessac-medium.onnx"):
        return name
    return "custom"


def public_row(row):
    """Validate values even on warmups and failed trials skipped by group()."""
    safe = {}
    for key in PUBLIC:
        if key not in row:
            continue
        value = row[key]
        if key in ("input_sha256", "manifest_sha256"):
            public_digest(value)
        elif key in ("model", "engine"):
            expected = "qwen3:4b-instruct" if key == "model" else "whisper-server (loopback)"
            if value != expected:
                raise ValueError(f"Unreviewed {key} for export")
        elif key in ("warmup", "streaming", "early_cutoff"):
            if type(value) is not bool:
                raise ValueError(f"Expected boolean {key}")
        elif key in ("id", "order", "silence_ms"):
            if type(value) is not int:
                raise ValueError(f"Expected integer {key}")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Expected finite number for {key}")
        safe[key] = value
    safe["input_voice"] = {"model": public_voice(row["input_voice"])}
    reply = row["reply_voice"]
    safe["reply_voice"] = {
        "model": public_voice(reply),
        "model_sha256": public_digest(reply["model_sha256"]),
        "config_sha256": public_digest(reply["config_sha256"]),
    }
    if row.get("error"):
        safe["error"] = "empty_transcript" if row["error"] in ("Empty transcription", "empty_transcript") else "trial_failed"
    return safe


def export_rows(rows, destination):
    # Reject the entire batch before creating a file or printing unverified IDs.
    cleaned = [public_row(row) for row in rows]
    group(rows)
    report(cleaned)
    with destination.open("x", encoding="utf-8") as output:
        for record in cleaned:
            print(json.dumps(record, allow_nan=False), file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    data = [json.loads(line) for line in args.path.read_text().splitlines()]
    if args.export:
        export_rows(data, args.export)
    else:
        report(data)
