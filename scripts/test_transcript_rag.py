# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 26.5: Recall, Latency & Citation Verification Battery (`scripts/test_transcript_rag.py`).

End-to-end verification across:
1. SQLite chunk indexing, raw UTF-8 text & float32 vector inspectability, idempotent replacement,
   opt-in `[y/N]` policy, `.gitignore` coverage, and zero unrequested disk writes.
2. 30-minute transcript benchmark (120 chunks): BM25 lexical/phrase recall, high-dim 768-d hybrid
   cosine + BM25 ranking, mock loopback Ollama `/api/embed` semantic synonym lookup, `< 20 ms`
   query latency target, offline fallback, and non-loopback endpoint rejection.
3. Live Voice RAG loop via `VoiceAgentCoordinator`: Piper file audio -> `transcribe_audio_file()` ->
   `index_transcription_result()` -> spoken Piper voice questions through Whisper STT, local
   `TranscriptRetriever`, and Qwen3 LLM asserting grounded `[MM:SS]` / spoken timestamp citations
   plus ungrounded hallucination refusal (`< 20 ms` lookup telemetry logged cleanly).
4. Live `.srt` / `.vtt` subtitle formatting, millisecond `divmod` boundary accuracy, overlap clamping,
   `DisfluencyParser` cleanup, Qwen summarization, companion `_summary.txt` isolation, and zero
   unrequested writes to `transcripts/`.
5. CLI integration (`--kb`, `--use-last-transcript`, `transcript_rag.py` subcommands) and
   Pyrefly static type verification (`0 errors` across `scripts/`).
"""

from __future__ import annotations

from glob import glob
from contextlib import chdir
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
from piper.voice import PiperVoice
from audio_dsp import resample_to_16k

from audio_backend import AudioBackend
from chat_with_ollama import DEFAULT_ENDPOINT, DEFAULT_MODEL, warm_ollama_model
from detect_speech import FRAME_SIZE
from latency_logger import LatencyLogger
from run_agent import VoiceAgentCoordinator
from piper_loader import load_piper_voice
from synthesize_speech import DEFAULT_MODEL_PATH as PIPER_MODEL_PATH, save_pcm16_wav
from transcribe_file import (
    DEFAULT_LONG_NO_SPEECH_THRESHOLD,
    TranscribedChunk,
    assemble_srt,
    assemble_vtt,
    format_srt_timestamp,
    prompt_and_save_transcript,
    transcribe_audio_file,
)
from transcript_rag import (
    TranscriptIndexStore,
    TranscriptRetriever,
    _normalize_ollama_root,
    detect_embedding_model,
    embed_recording_if_available,
    format_grounded_excerpts,
    index_transcription_result,
    prompt_and_index_transcript,
    resolve_kb_target,
)

REPO_ROOT = SCRIPTS_DIR.parent


class ScriptedTurnBackend(AudioBackend):
    """Deterministic duplex mock backend feeding 16 kHz PCM frames into VoiceAgentCoordinator."""

    def __init__(self) -> None:
        self.running = False
        self.speaker_samples = 0
        self.active_frames: list[np.ndarray] = []

    def load_utterance_16k(self, pcm_16k: np.ndarray) -> None:
        """Queue pre-silence + speech + trailing silence frames for the next captured user turn."""
        sil_pre = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(3)]
        pcm_16k = np.pad(pcm_16k, (0, -len(pcm_16k) % FRAME_SIZE))
        speech = [
            pcm_16k[i : i + FRAME_SIZE].astype(np.float32)
            for i in range(0, len(pcm_16k) - FRAME_SIZE + 1, FRAME_SIZE)
        ]
        sil_post = [np.zeros(FRAME_SIZE, dtype=np.float32) for _ in range(30)]
        self.active_frames = sil_pre + speech + sil_post

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running = False

    def is_running(self) -> bool:
        return self.running

    def get_name(self) -> str:
        return "ScriptedTurnBackend"

    def write_speaker(self, audio: np.ndarray, source_rate: int = 22050) -> int:
        self.speaker_samples += len(audio)
        return len(audio)

    def read_mic(self, num_samples: int = 512, blocking: bool = True) -> np.ndarray:
        if blocking:
            time.sleep(0.002)
        if self.active_frames:
            return self.active_frames.pop(0)
        if blocking:
            time.sleep(num_samples / 16000.0)
        return np.zeros(num_samples, dtype=np.float32)

    def playback_queued(self) -> int:
        return 0

    def clear_playback(self, fade_ms: float = 12.0) -> None:
        pass

    def clear_capture(self) -> None:
        pass

    def mic_available(self) -> int:
        return FRAME_SIZE if self.active_frames else 0


def _synthesize_16k(voice: PiperVoice, text: str) -> np.ndarray:
    """Synthesize spoken phrase with Piper and resample native rate -> 16,000 Hz float32."""
    raw = np.concatenate([c.audio_float_array for c in voice.synthesize(text)])
    return resample_to_16k(raw, voice.config.sample_rate)


def _snapshot_transcripts_dir() -> list[str]:
    """Return sorted relative entries inside repo `transcripts/` without mutating disk."""
    t_dir = REPO_ROOT / "transcripts"
    if not t_dir.exists():
        return []
    return sorted(str(p.relative_to(t_dir)) for p in t_dir.rglob("*"))


def _make_chunk(idx: int, start_sec: float, end_sec: float, text: str) -> TranscribedChunk:
    """Create a synthetic `TranscribedChunk` with valid duration and default engine fields."""
    return TranscribedChunk(
        chunk_index=idx,
        start_sec=start_sec,
        end_sec=end_sec,
        duration_sec=max(0.0, end_sec - start_sec),
        preceding_silence_sec=0.0,
        text=text,
        no_speech_prob=0.05,
        latency_ms=10.0,
        engine_used="test-stub",
    )


def _make_30min_chunks_with_needles() -> list[dict[str, Any]]:
    """Build 120 realistic 15s chunks spanning 30 minutes with verifiable timestamped facts."""
    filler_topics = [
        "distributed task queues and worker backpressure control",
        "serializing telemetry frames for local latency monitoring",
        "batch audio resampling curves across heterogeneous hardware",
        "connection pooling for loopback microservice handshakes",
    ]
    needles: dict[int, str] = {
        9: "The sprint kickoff confirmed the Q3 infrastructure budget is 420 thousand dollars.",
        57: "Apple CoreAudio VPIO hardware echo cancellation measured 57 decibels on built-in speakers.",
        107: "Database compaction cut SQLite snapshot size by 64 percent using page recycling.",
    }
    rows: list[dict[str, Any]] = []
    for idx in range(120):
        start_s = float(idx * 15)
        end_s = float(idx * 15 + 14)
        text = needles.get(
            idx,
            f"Segment {idx} covers {filler_topics[idx % len(filler_topics)]} during weekly engineering sync.",
        )
        rows.append(
            {
                "chunk_index": idx,
                "start_sec": start_s,
                "end_sec": end_s,
                "text": text,
            }
        )
    return rows


def test_1_sqlite_store_and_zero_write_policy() -> bool:
    """Test 1: SQLite schema, raw inspectability, opt-in guard & zero unrequested disk writes."""
    print("\n--- Test 1: SQLite Chunk Persistence, Inspectability & Zero-Write Policy ---")
    with tempfile.TemporaryDirectory(prefix="va_stage26_5_t1_") as tmp_dir:
        db_file = Path(tmp_dir) / "transcripts" / ".index.db"
        store = TranscriptIndexStore(db_path=db_file)

        # Read operations must never create files prematurely
        assert not store.exists()
        assert store.list_sources() == []
        assert store.get_chunks() == []
        assert store.get_latest_source() is None
        assert not db_file.exists(), "Read operations unexpectedly created SQLite file!"

        # Simulated opt-out via prompt_and_index_transcript must leave DB non-existent
        dummy_result = type(
            "DummyResult",
            (),
            {
                "source_path": Path("recordings/meeting.wav"),
                "total_duration_sec": 30.0,
                "chunks": [_make_chunk(0, 0.0, 12.0, "Zero-write opt-out verification sample.")],
            },
        )()
        for decline in ("", "n", "no"):
            assert prompt_and_index_transcript(
                dummy_result, store=store, input_fn=lambda _p, ans=decline: ans, output_fn=lambda _m: None
            ) is None
        assert not db_file.exists(), "Declined [y/N] prompt still wrote SQLite index!"

        # Accept ('y') -> persisted as single portable DELETE-journal SQLite DB
        summary = prompt_and_index_transcript(
            dummy_result,
            store=store,
            endpoint="http://127.0.0.1:19999",
            input_fn=lambda _p: "y",
            output_fn=lambda _m: None,
        )
        assert summary is not None and summary.chunk_count == 1
        assert db_file.exists()
        assert not Path(f"{db_file}-wal").exists(), "Unexpected WAL sidecar created."

        # Raw sqlite3 inspection confirms unencrypted, inspectable UTF-8 text & bounds
        conn = sqlite3.connect(str(db_file))
        raw_rows = conn.execute(
            "SELECT source_file, chunk_index, start_sec, end_sec, text FROM transcript_chunks"
        ).fetchall()
        conn.close()
        assert len(raw_rows) == 1
        assert raw_rows[0] == (
            "recordings/meeting.wav",
            0,
            0.0,
            12.0,
            "Zero-write opt-out verification sample.",
        )

        # Verify repo gitignore covers default index path
        ig = subprocess.run(
            ["git", "check-ignore", "transcripts/.index.db"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ig.returncode == 0, "transcripts/.index.db must be ignored by git!"
        assert store.delete_source("recordings/meeting.wav") == 1
        assert store.delete_index_file() is True
        assert not db_file.exists()

    print("  [PASS] Single-file SQLite persistence, raw inspection, .gitignore & zero-write policy verified.")
    return True


def test_2_30min_recall_hybrid_and_latency() -> bool:
    """Test 2: 30-min (120-chunk) BM25 + 768-d cosine recall accuracy & < 20 ms query latency."""
    print("\n--- Test 2: 30-Minute Recall Accuracy & < 20 ms Hybrid Search Latency ---")
    with tempfile.TemporaryDirectory(prefix="va_stage26_5_t2_") as tmp_dir:
        chunks = _make_30min_chunks_with_needles()

        # Part A: Offline BM25 recall across early, mid, and late needles in 30-min transcript
        bm25_store = TranscriptIndexStore(db_path=Path(tmp_dir) / "bm25_30min.db")
        bm25_store.index_recording("recordings/all_hands_30m.m4a", chunks, total_duration_sec=1800.0)
        bm25_retriever = TranscriptRetriever(bm25_store)
        _ = bm25_retriever.search("warmup", source_file="recordings/all_hands_30m.m4a", use_ollama_embed=False)

        bm25_queries = [
            ("What is the Q3 infrastructure budget?", 9, "[02:15 - 02:29]"),
            ("How many decibels did CoreAudio VPIO hardware echo cancellation measure?", 57, "[14:15 - 14:29]"),
            ("How much did database compaction shrink SQLite snapshot size?", 107, "[26:45 - 26:59]"),
        ]
        bm25_latencies: list[float] = []
        for query, expected_idx, expected_ts in bm25_queries:
            rep = bm25_retriever.search(
                query,
                source_file="recordings/all_hands_30m.m4a",
                top_k=3,
                use_ollama_embed=False,
            )
            bm25_latencies.append(rep.latency_ms)
            assert rep.hits and rep.hits[0].chunk.chunk_index == expected_idx, (
                f"BM25 top-1 miss for {query!r}: got {rep.hits}"
            )
            assert rep.hits[0].chunk.timestamp_range == expected_ts
            assert rep.latency_ms < 20.0, f"BM25 latency {rep.latency_ms:.2f}ms exceeded 20ms"

        # Part B: Full 120 x 768 float32 dense matrix hybrid cosine + BM25 scaling & semantic lookup
        rng = np.random.default_rng(265)
        dense_store = TranscriptIndexStore(db_path=Path(tmp_dir) / "hybrid_768d.db")
        # Construct nearly orthogonal unit vectors across 120 chunks in R^768
        base_vecs = rng.normal(0.0, 0.05, size=(120, 768)).astype(np.float32)
        base_vecs[:, :120] += np.eye(120, dtype=np.float32) * 3.0
        norms = np.linalg.norm(base_vecs, axis=1, keepdims=True)
        unit_vecs = base_vecs / np.maximum(norms, 1e-8)
        dense_chunks = [
            {**row, "embedding": unit_vecs[i]} for i, row in enumerate(chunks)
        ]
        dense_store.index_recording(
            "recordings/all_hands_768d.m4a",
            dense_chunks,
            total_duration_sec=1800.0,
            embedding_model="nomic-embed-text",
        )
        dense_retriever = TranscriptRetriever(dense_store, vector_weight=0.65)
        _ = dense_retriever.search(
            "warmup",
            source_file="recordings/all_hands_768d.m4a",
            query_embedding=unit_vecs[0],
        )

        # Pure semantic synonym query sharing ZERO keywords with chunk #57 ("acoustic feedback issue")
        hybrid_latencies: list[float] = []
        for idx, syn_query in (
            (9, "quarterly financial spending plan"),
            (57, "laptop speaker acoustic feedback problem"),
            (107, "storage shrinkage metrics"),
        ):
            rep = dense_retriever.search(
                syn_query,
                source_file="recordings/all_hands_768d.m4a",
                top_k=3,
                query_embedding=unit_vecs[idx],
            )
            hybrid_latencies.append(rep.latency_ms)
            assert rep.vector_used
            assert rep.hits and rep.hits[0].chunk.chunk_index == idx
            assert rep.hits[0].vector_score > 0.98
            assert rep.latency_ms < 20.0, f"Hybrid 768-d latency {rep.latency_ms:.2f}ms >= 20ms"

        # Part C: Loopback Ollama `/api/tags` + `/api/embed` protocol & non-loopback rejection
        class _MockEmbedHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "nomic-embed-text:latest"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                if self.path == "/api/embed":
                    length = int(self.headers.get("Content-Length", "0"))
                    req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
                    embs = [
                        [0.0, 1.0, 0.0, 0.0] if ("echo" in t.lower() or "microphone" in t.lower()) else [1.0, 0.0, 0.0, 0.0]
                        for t in req_obj["input"]
                    ]
                    body = json.dumps({"model": req_obj["model"], "embeddings": embs}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockEmbedHandler)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            ep = f"http://127.0.0.1:{srv.server_port}"
            srv_store = TranscriptIndexStore(db_path=Path(tmp_dir) / "srv_embed.db")
            srv_store.index_recording("recordings/mini.wav", chunks[:2], total_duration_sec=30.0)
            srv_store.index_recording(
                "recordings/mini.wav",
                [
                    {"chunk_index": 0, "start_sec": 0.0, "end_sec": 12.0, "text": "Opening agenda."},
                    {"chunk_index": 1, "start_sec": 860.0, "end_sec": 875.0, "text": "Acoustic echo study."},
                ],
                total_duration_sec=900.0,
            )
            used_model = embed_recording_if_available(srv_store, "recordings/mini.wav", endpoint=ep)
            assert used_model == "nomic-embed-text:latest"
            srv_ret = TranscriptRetriever(srv_store, endpoint=ep)
            sem_hit = srv_ret.search("microphone quality", source_file="recordings/mini.wav", top_k=2)
            assert sem_hit.vector_used and sem_hit.hits and sem_hit.hits[0].chunk.chunk_index == 1
        finally:
            srv.shutdown()
            srv.server_close()

        # Guard non-loopback hosts + offline graceful fallback
        try:
            _normalize_ollama_root("https://remote.example.com/api/embed")
            raise AssertionError("Non-loopback endpoint must raise ValueError")
        except ValueError:
            pass
        assert detect_embedding_model(endpoint="http://127.0.0.1:19997") is None

        print(
            f"  [PASS] 3/3 30-min needles ranked #1 | BM25 max={max(bm25_latencies):.2f} ms | "
            f"768-d hybrid max={max(hybrid_latencies):.2f} ms (< 20 ms target)."
        )
    return True


def test_3_live_coordinator_grounded_citation_and_refusal() -> bool:
    """Test 3: Live Piper -> transcribe_audio_file -> SQLite -> VoiceAgentCoordinator RAG citations."""
    print("\n--- Test 3: Live Coordinator Grounded [MM:SS] Citation & Hallucination Refusal ---")
    voice = load_piper_voice(PIPER_MODEL_PATH)

    with tempfile.TemporaryDirectory(prefix="va_stage26_5_t3_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        rec_wav = tmp_path / "architecture_review.wav"
        save_pcm16_wav(
            rec_wav,
            np.concatenate(
                [c.audio_int16_array for c in voice.synthesize(
                    "CoreAudio VPIO achieved 57 decibels of echo cancellation on MacBook speakers."
                )]
            ).tobytes(),
            voice.config.sample_rate,
            channels=1,
        )

        # Transcribe real Piper recording via Stage 23 engine and persist at realistic timestamp
        tr_res = transcribe_audio_file(
            rec_wav,
            no_speech_threshold=DEFAULT_LONG_NO_SPEECH_THRESHOLD,
            show_progress=False,
        )
        print("Indexed speech:", tr_res.plain_text)
        assert tr_res.chunks and "57" in tr_res.plain_text

        shifted_chunks = [
            {"chunk_index": 0, "start_sec": 140.0, "end_sec": 156.0, "text": "The quarterly server budget is 42 thousand dollars."},
            {"chunk_index": 1, "start_sec": 860.0, "end_sec": 878.0, "text": tr_res.plain_text},
        ]
        custom_db = tmp_path / "live_rag.db"
        store = TranscriptIndexStore(db_path=custom_db)
        sum_row, _ = index_transcription_result(
            type(
                "LiveIndexedResult",
                (),
                {"source_path": rec_wav, "total_duration_sec": 920.0, "chunks": shifted_chunks},
            )(),
            store=store,
            endpoint="http://127.0.0.1:19997",
        )
        assert sum_row.chunk_count == 2

        backend = ScriptedTurnBackend()
        coord = VoiceAgentCoordinator(
            silence_threshold_ms=800.0,
            stream_tts=True,
            stream_stt=False,
            dynamic_turn_prediction=True,
            enable_barge_in=False,
            enable_tools=False,
            persistent_audio=True,
            audio_backend=backend,
            kb_path=custom_db,
            calibrate_ambient=False,
            min_rms=0.005,
            warm_llm=False,
        )
        log_jsonl = tmp_path / "events.jsonl"
        coord.logger = LatencyLogger(log_file=log_jsonl)
        try:
            backend.start()

            # Turn 1: Grounded question expecting "57" + timestamp "14 minutes 20 seconds" / "14:20"
            q1_audio = _synthesize_16k(
                voice,
                "How many decibels of echo cancellation were achieved, and when in the recording was that mentioned?",
            )
            backend.load_utterance_16k(q1_audio)
            with chdir(tmp_path):
                assert coord.run_turn()
            assert len(coord.history) >= 2
            ans1 = coord.history[-1]["content"]
            ans1_low = ans1.lower()
            print(f"  • Turn 1 answer: {ans1}")
            assert "57" in ans1 or "fifty-seven" in ans1_low or "fifty seven" in ans1_low, (
                f"Expected grounded metric '57' in answer: {ans1!r}"
            )
            has_ts = re.search(
                r"\b(?:14:20|(?:14|fourteen) minutes?,? (?:and )?(?:20|twenty) seconds?)\b", ans1_low
            )
            assert has_ts, f"Expected spoken/formatted 14:20 timestamp citation in answer: {ans1!r}"

            # Turn 2: Ungrounded off-topic query -> clean refusal without hallucinated numbers/timestamps
            q2_audio = _synthesize_16k(voice, "What did the recording say about Mars submarine recipes?")
            backend.load_utterance_16k(q2_audio)
            with chdir(tmp_path):
                assert coord.run_turn()
            ans2 = coord.history[-1]["content"]
            ans2_low = ans2.lower()
            print(f"  • Turn 2 answer: {ans2}")
            assert "57" not in ans2 and "14 minute" not in ans2_low and "42" not in ans2, (
                f"Hallucinated ungrounded recording details: {ans2!r}"
            )
            assert any(
                marker in ans2_low
                for marker in (
                    "not found",
                    "not mentioned",
                    "not in the",
                    "no transcript",
                    "no excerpt",
                    "no relevant",
                    "no match",
                    "did not match",
                    "does not",
                    "doesn't",
                    "did not",
                    "didn't",
                    "no mention",
                    "no information",
                    "wasn't",
                    "was not",
                    "cannot",
                    "can't",
                    "nothing about",
                )
            ), f"Expected clean refusal for ungrounded query: {ans2!r}"

            # Verify JSONL telemetry recorded sub-20ms RAG search + [14:20 - 14:38] citation
            records = [json.loads(line) for line in log_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(records) == 2
            rag1 = records[0]["metadata"]["rag"]
            rag2 = records[1]["metadata"]["rag"]
            assert rag1["hits"] >= 1 and "[14:20 - 14:38]" in rag1["citations"]
            assert rag1["latency_ms"] < 20.0
            assert rag2["hits"] == 0 and rag2["latency_ms"] < 20.0
            formatted_excerpt = format_grounded_excerpts(
                TranscriptRetriever(store).search("echo cancellation", use_ollama_embed=False).hits
            )
            assert "[14:20 - 14:38]" in formatted_excerpt
            print(
                f"  [PASS] Live coordinator grounded citation + hallucination refusal verified "
                f"(RAG latencies: {rag1['latency_ms']:.2f} ms, {rag2['latency_ms']:.2f} ms)."
            )
        finally:
            coord.close()
    return True


def test_4_subtitle_export_disfluency_summary_and_zero_writes() -> bool:
    """Test 4: Live `.srt`/`.vtt` export, boundary clamping, disfluency cleanup & Qwen summary."""
    print("\n--- Test 4: Subtitle Export (.srt/.vtt), Disfluency Cleanup & Qwen Summary ---")
    # Deterministic timestamp rounding + overlap clamping verification
    assert format_srt_timestamp(5.9999) == "00:00:06,000"
    sample_chunks = [
        _make_chunk(0, 0.0, 5.9999, "Opening statement."),
        _make_chunk(1, 5.800, 12.250, "Overlapping padding clamped cleanly."),
    ]
    srt_text = assemble_srt(sample_chunks)
    vtt_text = assemble_vtt(sample_chunks)
    assert "1\n00:00:00,000 --> 00:00:06,000\nOpening statement." in srt_text
    assert "2\n00:00:06,000 --> 00:00:12,250\nOverlapping padding clamped cleanly." in srt_text
    assert vtt_text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:06.000")

    voice = load_piper_voice(PIPER_MODEL_PATH)
    with tempfile.TemporaryDirectory(prefix="va_stage26_5_t4_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        wav_path = tmp_path / "subtitle_demo.wav"
        pcm = np.concatenate(
            [c.audio_int16_array for c in voice.synthesize(
                "Go to Boston, wait no, go to Seattle. Replication protects distributed state during node failures."
            )]
        )
        save_pcm16_wav(wav_path, pcm.tobytes(), voice.config.sample_rate, channels=1)

        # Live CLI via run_agent.py --transcribe --format srt/vtt --clean-disfluencies --summarize --no-save-prompt
        for fmt in ("srt", "vtt"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_agent.py"),
                    "--transcribe",
                    str(wav_path),
                    "--format",
                    fmt,
                    "--clean-disfluencies",
                    "--summarize",
                    "--no-save-prompt",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            assert proc.returncode == 0, f"run_agent --format {fmt} failed:\n{proc.stderr}"
            out = proc.stdout
            assert "Disfluency cleaning: repaired 1 self-correction(s)" in out, out
            assert "Boston" not in out.split(f"Transcript [{fmt.upper()}]", 1)[1], (
                f"Repaired transcript/summary still leaked retracted 'Boston':\n{out}"
            )
            assert "Summary (local Qwen):" in out and "Seattle" in out
            if fmt == "srt":
                assert re.search(r"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}", out)
            else:
                assert "WEBVTT" in out
                assert re.search(r"\d{2}:\d{2}:\d{2}\.\d{3} --> \d{2}:\d{2}:\d{2}\.\d{3}", out)

        # Explicit opt-in export into isolated tmp_path keeps subtitle strictly valid & companion summary separate
        out_dir = tmp_path / "exports"
        res = transcribe_audio_file(
            wav_path,
            no_speech_threshold=DEFAULT_LONG_NO_SPEECH_THRESHOLD,
            show_progress=False,
        )
        saved_srt = prompt_and_save_transcript(
            res,
            transcripts_dir=out_dir,
            output_format="srt",
            summary_text="- Distributed state protected by replication.",
            input_fn=lambda _p: "y",
            output_fn=lambda _m: None,
        )
        assert saved_srt is not None and saved_srt.exists() and saved_srt.suffix == ".srt"
        companion_sum = saved_srt.with_name(f"{saved_srt.stem}_summary.txt")
        assert companion_sum.exists()
        assert "Distributed state protected by replication." not in saved_srt.read_text(encoding="utf-8")
        assert "replication" in companion_sum.read_text(encoding="utf-8").lower()

    print("  [PASS] Live .srt/.vtt cues, overlap clamp, self-correction cleanup, Qwen summary & companion file verified.")
    return True


def test_5_cli_kb_resolution_and_pyrefly() -> bool:
    """Test 5: `--kb`, `--use-last-transcript`, `transcript_rag.py` CLI & Pyrefly 0 errors."""
    print("\n--- Test 5: CLI Flags, KB Resolution & Pyrefly Static Type Check ---")
    help_proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "run_agent.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    for flag in ("--kb", "--use-last-transcript", "--format", "--clean-disfluencies", "--summarize"):
        assert flag in help_proc.stdout, f"Missing CLI flag {flag} in run_agent.py --help"

    with tempfile.TemporaryDirectory(prefix="va_stage26_5_t5_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        txt_file = tmp_path / "talk_transcript.txt"
        txt_file.write_text(
            "[14:20 - 14:38] CoreAudio VPIO handles full-duplex echo cancellation.\n\n"
            "[18:00 - 18:20] Whisper server stays warm in memory on loopback HTTP.\n",
            encoding="utf-8",
        )
        db_file = tmp_path / "cli_rag.db"
        store, src_key, summary = resolve_kb_target(txt_file, db_path=db_file, endpoint="http://127.0.0.1:19997")
        assert src_key == str(txt_file) and summary.chunk_count == 2
        assert resolve_kb_target(None, use_last=True, db_path=db_file)[1] == src_key

        # Raw unindexed .wav must fail clearly instead of silent misindexing
        raw_wav = tmp_path / "unindexed.wav"
        raw_wav.write_bytes(b"RIFF0000WAVE")
        try:
            resolve_kb_target(raw_wav, db_path=db_file)
            raise AssertionError("Expected ValueError on unindexed .wav KB path")
        except ValueError:
            pass

        # CLI inspect / search / clear subcommands
        search_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "transcript_rag.py"),
                "--db",
                str(db_file),
                "--search",
                "Whisper server loopback",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert "[18:00 - 18:20]" in search_proc.stdout

        clear_proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "transcript_rag.py"), "--db", str(db_file), "--clear"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert not db_file.exists() and "Removed" in clear_proc.stdout
        assert store.list_sources() == []

    pyrefly_bin = shutil.which("pyrefly")
    if not pyrefly_bin:
        candidates = sorted(glob("/Users/*/.antigravity-ide/extensions/meta.pyrefly-*-darwin-*/bin/pyrefly"))
        pyrefly_bin = candidates[0] if candidates else None
    assert pyrefly_bin is not None, "Pyrefly binary not found in PATH or IDE extensions."

    pf = subprocess.run(
        [pyrefly_bin, "check", str(SCRIPTS_DIR)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    pf_out = (pf.stdout or "") + (pf.stderr or "")
    print(f"  • Pyrefly: {pf_out.strip().splitlines()[-1] if pf_out.strip() else 'exit 0'}")
    assert pf.returncode == 0, f"Pyrefly reported errors:\n{pf_out}"
    print("  [PASS] CLI flags, KB resolution, raw .wav rejection & Pyrefly 0 errors verified.")
    return True


def main() -> None:
    print("=" * 72)
    print(" Stage 26.5: Voice RAG Recall, Latency & Citation Verification")
    print("=" * 72)

    before_transcripts = _snapshot_transcripts_dir()
    warm = warm_ollama_model(model=DEFAULT_MODEL, endpoint=DEFAULT_ENDPOINT, autostart=True, timeout_sec=30.0)
    assert warm.reachable, f"Local Ollama server unreachable: {warm.error}"

    assert test_1_sqlite_store_and_zero_write_policy()
    assert test_2_30min_recall_hybrid_and_latency()
    assert test_3_live_coordinator_grounded_citation_and_refusal()
    assert test_4_subtitle_export_disfluency_summary_and_zero_writes()
    assert test_5_cli_kb_resolution_and_pyrefly()

    after_transcripts = _snapshot_transcripts_dir()
    assert before_transcripts == after_transcripts, (
        f"Unexpected writes in repo transcripts/: before={before_transcripts}, after={after_transcripts}"
    )

    print("\n" + "=" * 72)
    print("  >>> ALL 5 STAGE 26.5 VOICE RAG & SUBTITLE TESTS PASSED! <<<")
    print("=" * 72)


if __name__ == "__main__":
    main()
