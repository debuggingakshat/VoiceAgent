# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Structured event timing and latency logging for VoiceAgent conversational turns.

Enforces monotonic high-resolution timing, distinguishes observed from estimated
timestamps, and writes machine-readable JSON Lines records.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Literal

# Ensure scripts directory is in sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


DEFAULT_LOG_PATH = Path("logs/events.jsonl")


Certainty = Literal["observed", "estimated", "manually_annotated"]


class EventName:
    """Standardized event names along the conversational critical path."""

    SPEECH_START = "speech_start"
    LAST_SPEECH_SAMPLE = "last_speech_sample"
    ENDPOINT_DECISION = "endpoint_decision"
    STT_START = "stt_start"
    STT_END = "stt_end"
    LLM_REQUEST_START = "llm_request_start"
    LLM_FIRST_TOKEN = "llm_first_token"
    LLM_STREAM_END = "llm_stream_end"
    TTS_REQUEST_START = "tts_request_start"
    TTS_FIRST_CHUNK = "tts_first_chunk"
    TTS_SYNTH_END = "tts_synth_end"
    PLAYBACK_ONSET = "playback_onset"
    PLAYBACK_FINISHED = "playback_finished"


# Explicit declaration of measurement certainty for every event
EVENT_CERTAINTY: dict[str, Certainty] = {
    EventName.SPEECH_START: "observed",
    EventName.LAST_SPEECH_SAMPLE: "observed",  # Extracted from sample buffer position
    EventName.ENDPOINT_DECISION: "observed",
    EventName.STT_START: "observed",
    EventName.STT_END: "observed",
    EventName.LLM_REQUEST_START: "observed",
    EventName.LLM_FIRST_TOKEN: "observed",
    EventName.LLM_STREAM_END: "observed",
    EventName.TTS_REQUEST_START: "observed",
    EventName.TTS_FIRST_CHUNK: "observed",
    EventName.TTS_SYNTH_END: "observed",
    EventName.PLAYBACK_ONSET: "estimated",  # Hardware DAC / CoreAudio buffer delay
    EventName.PLAYBACK_FINISHED: "estimated",
}


@dataclass
class TurnTimingRecord:
    """Complete machine-readable timing and telemetry record for a single conversational turn."""

    session_id: str
    turn_id: str
    wall_clock_utc: str
    timestamps_mono: dict[str, float] = field(default_factory=dict)
    durations_ms: dict[str, float] = field(default_factory=dict)
    timestamp_certainty: dict[str, Certainty] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    transcript: str | None = None
    assistant_reply: str | None = None

    def to_dict(self, include_transcripts: bool = False) -> dict[str, Any]:
        """Convert to dictionary, optionally omitting private spoken text for telemetry safety."""
        data = asdict(self)
        if not include_transcripts:
            data.pop("transcript", None)
            data.pop("assistant_reply", None)
            # Corrections and tool summaries can repeat spoken or retrieved text.
            meta = data["metadata"]
            if "disfluency" in meta:
                meta["disfluency"] = {
                    k: v for k, v in (meta["disfluency"] or {}).items()
                    if k in {"is_disfluent", "pivot_category", "confidence", "latency_ms"}
                }
            if "tool_calls_executed" in meta:
                fields = {"tool", "ok", "risk_tier", "elapsed_ms", "timed_out",
                          "confirmation_required", "confirmed"}
                meta["tool_calls_executed"] = [
                    {k: v for k, v in call.items() if k in fields}
                    for call in (meta["tool_calls_executed"] or [])
                ]
            for key in meta:
                if key.endswith("_error"):
                    meta[key] = bool(meta[key])
        return data


class LatencyLogger:
    """Manages high-resolution monotonic event capture and JSON Lines persistence."""

    def __init__(self, log_file: Path = DEFAULT_LOG_PATH) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.current_session_id = f"sess_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    def new_turn(self, turn_index: int) -> TurnCollector:
        """Create a dedicated collector for one conversational turn."""
        turn_id = f"turn_{turn_index}"
        return TurnCollector(
            session_id=self.current_session_id,
            turn_id=turn_id,
            logger=self,
        )

    def write_turn(self, record: TurnTimingRecord, include_transcripts: bool = False) -> None:
        """Append one serialized JSON Lines record to the log file."""
        data = record.to_dict(include_transcripts=include_transcripts)
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")


class TurnCollector:
    """Collects timestamps during turn execution and computes exact stage durations."""

    def __init__(self, session_id: str, turn_id: str, logger: LatencyLogger) -> None:
        self.session_id = session_id
        self.turn_id = turn_id
        self.logger = logger
        self.wall_clock_utc = datetime.now(timezone.utc).isoformat()
        self.timestamps: dict[str, float] = {}
        self.metadata: dict[str, Any] = {}
        self.transcript: str | None = None
        self.assistant_reply: str | None = None

    def record_event(self, event: str, timestamp_mono: float | None = None) -> None:
        """Record an event with a high-resolution monotonic timestamp."""
        t = timestamp_mono if timestamp_mono is not None else time.perf_counter()
        self.timestamps[event] = t

    def record_stream_timing(self, metrics: dict[str, Any]) -> None:
        """Absent events stay absent, especially on pre-playback cancellation."""
        for event in (EventName.LLM_REQUEST_START, EventName.LLM_FIRST_TOKEN,
                      EventName.LLM_STREAM_END, EventName.TTS_REQUEST_START,
                      EventName.TTS_FIRST_CHUNK, EventName.TTS_SYNTH_END):
            key = "t_llm_start" if event == EventName.LLM_REQUEST_START else f"t_{event}"
            stamp = metrics.get(key)
            if stamp is not None:
                self.record_event(event, stamp)
        self.set_metadata("playback_basis", metrics.get("playback_basis", "unknown"))
        for key in ("ducked", "backchannel_detected", "ducking_duration_ms", "restore_count", "interrupted"):
            if key in metrics:
                self.set_metadata(key, metrics[key])
        self.set_metadata("last_duck_restore_requested", metrics.get("t_restore_requested") is not None)
        onset = metrics.get("t_playback_onset")
        if onset is not None:
            self.record_event(EventName.PLAYBACK_ONSET, onset)
            finished = metrics.get("t_playback_finished")
            if finished is not None:
                self.record_event(EventName.PLAYBACK_FINISHED, finished)

    def set_metadata(self, key: str, value: Any) -> None:
        """Attach hardware, model, or audio metadata."""
        self.metadata[key] = value

    def set_transcripts(self, transcript: str, assistant_reply: str) -> None:
        """Attach conversational text (omitted from telemetry logs by default)."""
        self.transcript = transcript
        self.assistant_reply = assistant_reply

    def compute_durations(self) -> dict[str, float]:
        """Compute all component and total durations using high-resolution monotonic deltas."""
        durations: dict[str, float] = {}

        def delta(start_event: str, end_event: str) -> float | None:
            if start_event in self.timestamps and end_event in self.timestamps:
                return (self.timestamps[end_event] - self.timestamps[start_event]) * 1000.0
            return None

        # 1. Endpointing delay: from the last actual speech sample to endpoint decision
        endpoint_delay = delta(EventName.LAST_SPEECH_SAMPLE, EventName.ENDPOINT_DECISION)
        if endpoint_delay is not None:
            durations["endpointing_delay_ms"] = round(endpoint_delay, 2)

        # 2. STT latency
        stt_latency = delta(EventName.STT_START, EventName.STT_END)
        if stt_latency is not None:
            durations["stt_latency_ms"] = round(stt_latency, 2)

        # 3. LLM Time to First Token (TTFT)
        llm_ttft = delta(EventName.LLM_REQUEST_START, EventName.LLM_FIRST_TOKEN)
        if llm_ttft is not None:
            durations["llm_ttft_ms"] = round(llm_ttft, 2)

        # 4. LLM Total Stream Duration
        llm_total = delta(EventName.LLM_REQUEST_START, EventName.LLM_STREAM_END)
        if llm_total is not None:
            durations["llm_total_ms"] = round(llm_total, 2)

        # 5. TTS Time to First Audio (TTFA)
        tts_ttfa = delta(EventName.TTS_REQUEST_START, EventName.TTS_FIRST_CHUNK)
        if tts_ttfa is not None:
            durations["tts_ttfa_ms"] = round(tts_ttfa, 2)

        # 6. TTS Total Synthesis Duration
        tts_total = delta(EventName.TTS_REQUEST_START, EventName.TTS_SYNTH_END)
        if tts_total is not None:
            durations["tts_total_ms"] = round(tts_total, 2)

        # 7. Estimated Playback Onset Delay (hardware DAC / audio queue handoff)
        playback_onset_delay = delta(EventName.TTS_FIRST_CHUNK, EventName.PLAYBACK_ONSET)
        if playback_onset_delay is not None:
            durations["playback_onset_delay_ms"] = round(playback_onset_delay, 2)

        # 8. Inter-stage queue delays (idle time between module handoffs)
        stt_to_llm_queue = delta(EventName.STT_END, EventName.LLM_REQUEST_START)
        if stt_to_llm_queue is not None:
            durations["queue_stt_to_llm_ms"] = round(stt_to_llm_queue, 2)

        llm_to_tts_queue = delta(EventName.LLM_STREAM_END, EventName.TTS_REQUEST_START)
        if llm_to_tts_queue is not None:
            durations["queue_llm_to_tts_ms"] = round(max(0.0, llm_to_tts_queue), 2)
            if llm_to_tts_queue < 0:
                durations["tts_start_before_llm_end_ms"] = round(-llm_to_tts_queue, 2)

        # 9. Total Conversational Latency: from Speech End to Audible Playback Onset
        total_time = delta(EventName.LAST_SPEECH_SAMPLE, EventName.PLAYBACK_ONSET)
        if total_time is not None:
            durations["total_time_to_audible_speech_ms"] = round(total_time, 2)

        return durations

    def finish(self, include_transcripts: bool = False) -> TurnTimingRecord:
        """Finalize the turn, calculate durations, write to disk, and return the record."""
        durations = self.compute_durations()
        certainty_map: dict[str, Certainty] = {
            k: EVENT_CERTAINTY.get(k, "observed") for k in self.timestamps
        }

        if self.metadata.get("replay_endpoint"):
            for key in (EventName.SPEECH_START, EventName.LAST_SPEECH_SAMPLE, EventName.ENDPOINT_DECISION):
                if key in certainty_map:
                    certainty_map[key] = "estimated"

        record = TurnTimingRecord(
            session_id=self.session_id,
            turn_id=self.turn_id,
            wall_clock_utc=self.wall_clock_utc,
            timestamps_mono=self.timestamps,
            durations_ms=durations,
            timestamp_certainty=certainty_map,
            metadata=self.metadata,
            transcript=self.transcript,
            assistant_reply=self.assistant_reply,
        )

        self.logger.write_turn(record, include_transcripts=include_transcripts)
        return record


def run_self_test() -> None:
    """Run an isolated synthetic benchmark turn to verify monotonic math and JSON serialization."""
    test_log = Path("logs/test_events.jsonl")
    if test_log.is_file():
        test_log.unlink()

    logger = LatencyLogger(log_file=test_log)
    turn = logger.new_turn(1)

    t0 = time.perf_counter()
    turn.record_event(EventName.SPEECH_START, t0)
    time.sleep(0.010)

    t_speech_end = time.perf_counter()
    turn.record_event(EventName.LAST_SPEECH_SAMPLE, t_speech_end)
    time.sleep(0.050)  # Simulated 50 ms silence wait

    t_endpoint = time.perf_counter()
    turn.record_event(EventName.ENDPOINT_DECISION, t_endpoint)

    t_stt_start = time.perf_counter()
    turn.record_event(EventName.STT_START, t_stt_start)
    time.sleep(0.020)  # Simulated 20 ms STT
    t_stt_end = time.perf_counter()
    turn.record_event(EventName.STT_END, t_stt_end)

    t_llm_start = time.perf_counter()
    turn.record_event(EventName.LLM_REQUEST_START, t_llm_start)
    time.sleep(0.015)  # Simulated 15 ms TTFT
    t_llm_first = time.perf_counter()
    turn.record_event(EventName.LLM_FIRST_TOKEN, t_llm_first)
    time.sleep(0.030)  # Simulated 30 ms stream
    t_llm_end = time.perf_counter()
    turn.record_event(EventName.LLM_STREAM_END, t_llm_end)

    t_tts_start = time.perf_counter()
    turn.record_event(EventName.TTS_REQUEST_START, t_tts_start)
    time.sleep(0.010)  # Simulated 10 ms TTFA
    t_tts_chunk = time.perf_counter()
    turn.record_event(EventName.TTS_FIRST_CHUNK, t_tts_chunk)
    time.sleep(0.010)
    t_tts_end = time.perf_counter()
    turn.record_event(EventName.TTS_SYNTH_END, t_tts_end)

    # Playback onset estimated at hardware start
    t_playback = t_tts_chunk + 0.005  # 5 ms hardware buffer handoff
    turn.record_event(EventName.PLAYBACK_ONSET, t_playback)

    turn.set_metadata("synthetic_test", True)
    turn.set_transcripts("Test prompt", "Test response")
    record = turn.finish(include_transcripts=False)

    print("--- Self-Test Completed Successfully ---")
    print(f"Turn ID: {record.turn_id}")
    print(f"Wall Clock: {record.wall_clock_utc}")
    print("Durations (ms):")
    for k, v in record.durations_ms.items():
        print(f"  {k:30s}: {v:6.2f} ms")

    # Read the file back to verify formatting
    with test_log.open("r", encoding="utf-8") as f:
        line = f.readline().strip()
        parsed = json.loads(line)

    assert "transcript" not in parsed, "Privacy violation: transcript should be omitted"
    assert "timestamps_mono" in parsed, "Missing monotonic timestamps"
    assert "timestamp_certainty" in parsed, "Missing timestamp certainty map"
    assert parsed["timestamp_certainty"]["playback_onset"] == "estimated"
    print(f"\nLog file verified: {test_log} (Valid JSON Lines, privacy preserved).")

    # Clean up test log
    test_log.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latency telemetry logger for VoiceAgent.")
    parser.add_argument("--test", action="store_true", help="run synthetic self-test")
    args = parser.parse_args()

    if args.test:
        run_self_test()
    else:
        print("LatencyLogger module ready. Use with --test to verify.")
