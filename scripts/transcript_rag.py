"""Local Chunk Index & Metadata Store for Voice RAG (Stage 26.1).

Persists chunked recording transcripts (`source_file`, `chunk_index`, `start_sec`,
`end_sec`, `text`, and optional `float32` embedding vectors) in a portable,
inspectable single-file SQLite database inside Git-ignored `transcripts/.index.db`.

Design goals:
- Zero unrequested disk writes: read/query operations never create `.index.db`.
- Inspectable & trivially deletable: raw UTF-8 chunk text lives directly in SQLite
  with `journal_mode=DELETE` so deleting `transcripts/.index.db` removes all state cleanly.
- Fast vectorized load: optional 1-D embeddings are packed as little-endian IEEE-754
  `float32` blobs for sub-millisecond `np.frombuffer` decoding in Stage 26.2 search.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np


DEFAULT_INDEX_DB = Path("transcripts/.index.db")
SCHEMA_VERSION = "1"


def format_timestamp_label(seconds: float) -> str:
    """Format non-negative seconds as MM:SS or HH:MM:SS for spoken/text citations."""
    total_sec = max(0, round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def normalize_source_key(source_file: str | Path) -> str:
    """Normalize a recording/transcript identifier to a clean consistent key string."""
    raw = str(source_file).strip()
    if not raw:
        raise ValueError("source_file cannot be empty.")
    return Path(raw).as_posix()


def serialize_embedding(vector: Sequence[float] | np.ndarray | None) -> tuple[bytes | None, int]:
    """Pack a 1-D finite vector into little-endian float32 bytes and return (blob, dim)."""
    if vector is None:
        return None, 0
    arr = np.asarray(vector, dtype="<f4")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Embedding vector must be non-empty 1-D, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Embedding vector must contain only finite float32 values.")
    return arr.tobytes(), arr.size


def deserialize_embedding(blob: bytes | None, expected_dim: int = 0) -> np.ndarray | None:
    """Decode a stored little-endian float32 BLOB back into a writable NumPy array."""
    if blob is None:
        return None
    if len(blob) == 0 or (len(blob) % 4) != 0:
        raise ValueError(f"Corrupt float32 embedding byte length: {len(blob)}.")
    arr = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)
    if expected_dim > 0 and arr.size != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: stored dim={expected_dim}, blob elements={arr.size}."
        )
    return arr


@dataclass(frozen=True)
class IndexedChunk:
    """Single timestamped transcript chunk stored in `transcripts/.index.db`."""

    source_file: str
    chunk_index: int
    start_sec: float
    end_sec: float
    text: str
    embedding: np.ndarray | None = None
    chunk_id: int | None = None

    @property
    def timestamp_range(self) -> str:
        """Human-readable `[MM:SS - MM:SS]` interval for grounded citations."""
        return f"[{format_timestamp_label(self.start_sec)} - {format_timestamp_label(self.end_sec)}]"


@dataclass(frozen=True)
class RecordingSummary:
    """Metadata summary for one indexed recording inside the SQLite catalog."""

    source_file: str
    title: str
    chunk_count: int
    embedded_chunk_count: int
    total_duration_sec: float
    indexed_at: str
    embedding_model: str = ""
    embedding_dim: int = 0


def _coerce_chunk(source_key: str, raw: Any, fallback_index: int) -> IndexedChunk | None:
    """Normalize dict, `IndexedChunk`, or `TranscribedChunk`-like object into `IndexedChunk`."""
    if isinstance(raw, IndexedChunk):
        text = " ".join(raw.text.split())
        if not text:
            return None
        return IndexedChunk(
            source_file=source_key,
            chunk_index=raw.chunk_index,
            start_sec=float(raw.start_sec),
            end_sec=float(raw.end_sec),
            text=text,
            embedding=raw.embedding,
            chunk_id=raw.chunk_id,
        )

    if isinstance(raw, Mapping):
        text_val = str(raw.get("text") or "")
        text = " ".join(text_val.split())
        if not text:
            return None
        idx_val = raw.get("chunk_index", fallback_index)
        start_val = float(raw.get("start_sec", 0.0))
        end_val = float(raw.get("end_sec", start_val))
        emb_raw = raw.get("embedding")
        emb_arr = None if emb_raw is None else np.asarray(emb_raw, dtype=np.float32)
        return IndexedChunk(
            source_file=source_key,
            chunk_index=int(idx_val),
            start_sec=start_val,
            end_sec=max(start_val, end_val),
            text=text,
            embedding=emb_arr,
        )

    text = " ".join(str(getattr(raw, "text", "")).split())
    if not text:
        return None
    chunk_idx = int(getattr(raw, "chunk_index", fallback_index))
    start_sec = float(getattr(raw, "start_sec", 0.0))
    end_sec = max(start_sec, float(getattr(raw, "end_sec", start_sec)))
    emb_attr = getattr(raw, "embedding", None)
    emb_arr = None if emb_attr is None else np.asarray(emb_attr, dtype=np.float32)
    return IndexedChunk(
        source_file=source_key,
        chunk_index=chunk_idx,
        start_sec=start_sec,
        end_sec=end_sec,
        text=text,
        embedding=emb_arr,
    )


def prepare_chunks(
    source_file: str | Path,
    chunks: Sequence[Any],
    *,
    total_duration_sec: float | None = None,
) -> tuple[list[IndexedChunk], float]:
    """Validate, filter empty text, sort deterministically, and compute duration."""
    source_key = normalize_source_key(source_file)
    normalized: list[IndexedChunk] = []
    max_end = 0.0
    for idx, item in enumerate(chunks):
        coerced = _coerce_chunk(source_key, item, fallback_index=idx)
        if coerced is None:
            continue
        max_end = max(max_end, coerced.end_sec)
        normalized.append(coerced)

    normalized.sort(key=lambda c: (c.start_sec, c.chunk_index))
    seen_indices: set[int] = set()
    for pos, item in enumerate(normalized):
        if item.chunk_index in seen_indices:
            raise ValueError(
                f"Duplicate chunk_index {item.chunk_index} for source {source_key!r} at item {pos}."
            )
        seen_indices.add(item.chunk_index)

    duration = float(total_duration_sec) if total_duration_sec is not None else max_end
    return normalized, max(0.0, duration)


class TranscriptIndexStore:
    """Manages local SQLite persistence of chunked transcripts and float32 vectors."""

    def __init__(self, db_path: Path = DEFAULT_INDEX_DB) -> None:
        self.db_path = Path(db_path)

    def exists(self) -> bool:
        """Return True only if the SQLite index file already exists on disk."""
        return self.db_path.is_file()

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        if create:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        if create:
            self._init_schema(conn)
        return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS recordings (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                total_duration_sec REAL NOT NULL DEFAULT 0.0,
                indexed_at TEXT NOT NULL,
                embedding_model TEXT NOT NULL DEFAULT '',
                embedding_dim INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS transcript_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT NOT NULL REFERENCES recordings(source_file) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER NOT NULL DEFAULT 0,
                UNIQUE(source_file, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS idx_transcript_chunks_source
                ON transcript_chunks(source_file, chunk_index);
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO index_meta(key, value) VALUES ('schema_version', ?);",
            (SCHEMA_VERSION,),
        )

    def index_recording(
        self,
        source_file: str | Path,
        chunks: Sequence[Any],
        *,
        title: str | None = None,
        total_duration_sec: float | None = None,
        embedding_model: str = "",
        replace: bool = True,
    ) -> RecordingSummary:
        """Persist a recording's metadata and timestamped chunks atomically in SQLite."""
        source_key = normalize_source_key(source_file)
        prepared, duration = prepare_chunks(
            source_key, chunks, total_duration_sec=total_duration_sec
        )
        clean_title = (title or Path(source_key).stem or source_key).strip()
        now_iso = datetime.now().astimezone().isoformat(timespec="seconds")

        packed_rows: list[tuple[str, int, float, float, str, bytes | None, int]] = []
        detected_dim = 0
        embedded_count = 0
        for item in prepared:
            blob, dim = serialize_embedding(item.embedding)
            if dim > 0:
                if detected_dim == 0:
                    detected_dim = dim
                elif dim != detected_dim:
                    raise ValueError(
                        f"Inconsistent chunk embedding dimensions ({detected_dim} vs {dim})."
                    )
                embedded_count += 1
            packed_rows.append(
                (
                    source_key,
                    item.chunk_index,
                    item.start_sec,
                    item.end_sec,
                    item.text,
                    blob,
                    dim,
                )
            )

        with self._connect(create=True) as conn:
            if replace:
                conn.execute("DELETE FROM recordings WHERE source_file = ?;", (source_key,))
            conn.execute(
                """
                INSERT INTO recordings (
                    source_file, title, total_duration_sec, indexed_at, embedding_model, embedding_dim
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_file) DO UPDATE SET
                    title = excluded.title,
                    total_duration_sec = excluded.total_duration_sec,
                    indexed_at = excluded.indexed_at,
                    embedding_model = excluded.embedding_model,
                    embedding_dim = excluded.embedding_dim;
                """,
                (source_key, clean_title, duration, now_iso, embedding_model, detected_dim),
            )
            if packed_rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO transcript_chunks (
                        source_file, chunk_index, start_sec, end_sec, text, embedding, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    packed_rows,
                )

        return RecordingSummary(
            source_file=source_key,
            title=clean_title,
            chunk_count=len(packed_rows),
            embedded_chunk_count=embedded_count,
            total_duration_sec=duration,
            indexed_at=now_iso,
            embedding_model=embedding_model,
            embedding_dim=detected_dim,
        )

    def update_embeddings(
        self,
        source_file: str | Path,
        chunk_embeddings: Mapping[int, Sequence[float] | np.ndarray],
        *,
        embedding_model: str = "",
    ) -> int:
        """Attach or refresh float32 embeddings for existing chunks of an indexed recording."""
        if not self.exists():
            raise FileNotFoundError(f"Transcript index database does not exist: {self.db_path}")
        source_key = normalize_source_key(source_file)
        if not chunk_embeddings:
            return 0

        updates: list[tuple[bytes, int, str, int]] = []
        expected_dim = 0
        for chunk_idx, vec in chunk_embeddings.items():
            blob, dim = serialize_embedding(vec)
            assert blob is not None
            if expected_dim == 0:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(
                    f"Inconsistent embedding dimensions in batch ({expected_dim} vs {dim})."
                )
            updates.append((blob, dim, source_key, chunk_idx))

        with self._connect(create=False) as conn:
            cur = conn.executemany(
                """
                UPDATE transcript_chunks
                SET embedding = ?, embedding_dim = ?
                WHERE source_file = ? AND chunk_index = ?;
                """,
                updates,
            )
            conn.execute(
                """
                UPDATE recordings
                SET embedding_model = ?, embedding_dim = ?
                WHERE source_file = ?;
                """,
                (embedding_model, expected_dim, source_key),
            )
            return cur.rowcount

    def list_sources(self) -> list[RecordingSummary]:
        """Return metadata summaries for all indexed recordings ordered newest-first."""
        if not self.exists():
            return []
        with self._connect(create=False) as conn:
            rows = conn.execute(
                """
                SELECT
                    r.source_file,
                    r.title,
                    r.total_duration_sec,
                    r.indexed_at,
                    r.embedding_model,
                    r.embedding_dim,
                    COUNT(c.id) AS chunk_count,
                    COALESCE(SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS embedded_count
                FROM recordings r
                LEFT JOIN transcript_chunks c ON c.source_file = r.source_file
                GROUP BY r.source_id
                ORDER BY r.indexed_at DESC, r.source_id DESC;
                """
            ).fetchall()
        return [
            RecordingSummary(
                source_file=str(row["source_file"]),
                title=str(row["title"]),
                chunk_count=int(row["chunk_count"]),
                embedded_chunk_count=int(row["embedded_count"]),
                total_duration_sec=float(row["total_duration_sec"]),
                indexed_at=str(row["indexed_at"]),
                embedding_model=str(row["embedding_model"] or ""),
                embedding_dim=int(row["embedding_dim"] or 0),
            )
            for row in rows
        ]

    def get_latest_source(self) -> RecordingSummary | None:
        """Return the most recently indexed recording summary, or None if empty."""
        sources = self.list_sources()
        return sources[0] if sources else None

    def get_chunks(
        self,
        source_file: str | Path | None = None,
        *,
        include_embeddings: bool = True,
    ) -> list[IndexedChunk]:
        """Fetch ordered transcript chunks (optionally filtered to one `source_file`)."""
        if not self.exists():
            return []

        cols = "id, source_file, chunk_index, start_sec, end_sec, text"
        if include_embeddings:
            cols += ", embedding, embedding_dim"

        with self._connect(create=False) as conn:
            if source_file is not None:
                source_key = normalize_source_key(source_file)
                rows = conn.execute(
                    f"SELECT {cols} FROM transcript_chunks WHERE source_file = ? ORDER BY start_sec ASC, chunk_index ASC;",
                    (source_key,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {cols} FROM transcript_chunks ORDER BY source_file ASC, start_sec ASC, chunk_index ASC;"
                ).fetchall()

        out: list[IndexedChunk] = []
        for row in rows:
            vec: np.ndarray | None = None
            if include_embeddings:
                vec = deserialize_embedding(row["embedding"], int(row["embedding_dim"] or 0))
            out.append(
                IndexedChunk(
                    chunk_id=int(row["id"]),
                    source_file=str(row["source_file"]),
                    chunk_index=int(row["chunk_index"]),
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                    text=str(row["text"]),
                    embedding=vec,
                )
            )
        return out

    def load_embedding_matrix(
        self,
        source_file: str | Path | None = None,
    ) -> tuple[list[IndexedChunk], np.ndarray]:
        """Load indexed chunks plus dense `(N, D)` float32 embedding matrix for search."""
        chunks = self.get_chunks(source_file, include_embeddings=True)
        if not chunks:
            return [], np.zeros((0, 0), dtype=np.float32)

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded or len(embedded) != len(chunks):
            return chunks, np.zeros((0, 0), dtype=np.float32)

        dims = {c.embedding.size for c in embedded if c.embedding is not None}
        if len(dims) != 1:
            return chunks, np.zeros((0, 0), dtype=np.float32)

        matrix = np.vstack([c.embedding for c in embedded if c.embedding is not None]).astype(
            np.float32, copy=False
        )
        return chunks, matrix

    def delete_source(self, source_file: str | Path) -> int:
        """Delete one recording and cascade-remove its indexed chunks cleanly."""
        if not self.exists():
            return 0
        source_key = normalize_source_key(source_file)
        with self._connect(create=False) as conn:
            chunk_count_row = conn.execute(
                "SELECT COUNT(*) AS n FROM transcript_chunks WHERE source_file = ?;",
                (source_key,),
            ).fetchone()
            deleted_chunks = int(chunk_count_row["n"]) if chunk_count_row else 0
            cur = conn.execute("DELETE FROM recordings WHERE source_file = ?;", (source_key,))
            if cur.rowcount == 0:
                return 0
            return deleted_chunks if deleted_chunks > 0 else 1

    def delete_index_file(self) -> bool:
        """Remove `db_path` (plus any sidecar files if present) cleanly from disk."""
        removed = False
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.is_file():
                candidate.unlink()
                removed = True
        return removed

    def inspect_summary(self, source_file: str | Path | None = None) -> str:
        """Format a readable plain-text inspection report of stored metadata & chunks."""
        if not self.exists():
            return f"No transcript index found at {self.db_path}."
        sources = self.list_sources()
        if not sources:
            return f"Transcript index at {self.db_path} contains 0 recordings."

        lines = [f"Transcript Index: {self.db_path} ({len(sources)} recording(s))"]
        for src in sources:
            if source_file is not None and src.source_file != normalize_source_key(source_file):
                continue
            emb_desc = (
                f"{src.embedded_chunk_count}/{src.chunk_count} vec (dim={src.embedding_dim}, {src.embedding_model or 'unlabeled'})"
                if src.embedded_chunk_count > 0
                else "text-only"
            )
            lines.append(
                f"- {src.source_file} | {src.chunk_count} chunks | "
                f"{format_timestamp_label(src.total_duration_sec)} | {emb_desc} | {src.indexed_at}"
            )
            if source_file is not None:
                for ch in self.get_chunks(src.source_file, include_embeddings=False)[:10]:
                    lines.append(f"    #{ch.chunk_index} {ch.timestamp_range}: {ch.text[:100]}")
        return "\n".join(lines)


def run_self_tests() -> bool:
    """Verify Stage 26.1 SQLite schema, float32 vector packing, inspectability & cleanup."""
    print("=" * 72)
    print(" Stage 26.1: Local Chunk Index & Metadata Store Verification")
    print("=" * 72)

    with tempfile.TemporaryDirectory(prefix="va_stage26_1_") as tmp_dir:
        db_file = Path(tmp_dir) / "transcripts" / ".index.db"
        store = TranscriptIndexStore(db_path=db_file)

        # Test 1: Zero unrequested disk writes on read/inspect before indexing
        assert not store.exists()
        assert store.list_sources() == []
        assert store.get_chunks() == []
        assert store.get_latest_source() is None
        assert not db_file.exists(), "Read operations created .index.db unexpectedly!"
        print("  [Pass 1/6] Zero unrequested disk writes before indexing verified.")

        # Test 2: Index chunks from dict & attribute objects (including skipping blank text)
        vec0 = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
        vec1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        summary = store.index_recording(
            "recordings/lecture_01.m4a",
            [
                {"chunk_index": 0, "start_sec": 12.5, "end_sec": 30.0, "text": "  Intro to CoreAudio VPIO. ", "embedding": vec0},
                {"chunk_index": 1, "start_sec": 31.0, "end_sec": 49.2, "text": "   "},  # skipped blank
                {"chunk_index": 2, "start_sec": 860.0, "end_sec": 878.4, "text": "Whisper server runs locally on loopback.", "embedding": vec1},
            ],
            total_duration_sec=900.0,
            embedding_model="nomic-embed-text",
        )
        assert store.exists()
        assert summary.chunk_count == 2
        assert summary.embedded_chunk_count == 2
        assert summary.embedding_dim == 4
        assert not Path(f"{db_file}-wal").exists(), "Unexpected WAL sidecar created."
        print("  [Pass 2/6] Indexed chunks cleanly into single portable SQLite file (blank chunks skipped).")

        # Test 3: Inspect raw UTF-8 text directly in SQLite + load exact float32 vectors back
        conn = sqlite3.connect(str(db_file))
        raw_rows = conn.execute(
            "SELECT source_file, chunk_index, start_sec, end_sec, text FROM transcript_chunks ORDER BY chunk_index;"
        ).fetchall()
        conn.close()
        assert len(raw_rows) == 2
        assert raw_rows[0] == ("recordings/lecture_01.m4a", 0, 12.5, 30.0, "Intro to CoreAudio VPIO.")
        assert raw_rows[1][1:] == (2, 860.0, 878.4, "Whisper server runs locally on loopback.")

        chunks, mat = store.load_embedding_matrix("recordings/lecture_01.m4a")
        assert len(chunks) == 2 and chunks[1].timestamp_range == "[14:20 - 14:38]"
        assert mat.shape == (2, 4) and mat.dtype == np.float32
        assert np.allclose(mat[0], vec0, atol=1e-6) and np.allclose(mat[1], vec1, atol=1e-6)
        print("  [Pass 3/6] Raw SQLite text inspection & lossless float32 BLOB vector round-trip passed.")

        # Test 4: Text-only indexing + deferred batch embedding updates + re-index idempotency
        store.index_recording(
            "recordings/standup_02.wav",
            [
                IndexedChunk("recordings/standup_02.wav", 0, 0.0, 14.0, "First standup note."),
                IndexedChunk("recordings/standup_02.wav", 1, 16.0, 29.0, "Action item: ship RAG."),
            ],
            total_duration_sec=30.0,
        )
        assert store.get_latest_source() is not None
        updated = store.update_embeddings(
            "recordings/standup_02.wav",
            {0: [1.0, 0.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0, 0.0]},
            embedding_model="all-minilm",
        )
        assert updated == 2
        _, mat2 = store.load_embedding_matrix("recordings/standup_02.wav")
        assert mat2.shape == (2, 4)
        # Re-indexing same source replaces old rows cleanly (no duplicate bloat)
        store.index_recording(
            "recordings/standup_02.wav",
            [{"chunk_index": 0, "start_sec": 0.0, "end_sec": 10.0, "text": "Replaced concise note."}],
            replace=True,
        )
        assert len(store.get_chunks("recordings/standup_02.wav")) == 1
        print("  [Pass 4/6] Text-only store, batch vector attachment & idempotent replacement verified.")

        # Test 5: Invalid vectors / duplicate indices rejected cleanly
        for bad_vec in ([], [float("nan"), 1.0], np.zeros((2, 2), dtype=np.float32)):
            try:
                serialize_embedding(bad_vec)  # type: ignore[arg-type]
                raise AssertionError(f"Expected ValueError for bad vector {bad_vec!r}")
            except ValueError:
                pass
        print("  [Pass 5/6] Corrupt/non-1D/NaN embedding guardrails verified cleanly.")

        # Test 6: Cascade delete & trivial full index deletion + human-readable report
        report = store.inspect_summary("recordings/lecture_01.m4a")
        assert "[14:20 - 14:38]" in report and "CoreAudio VPIO" in report
        del_n = store.delete_source("recordings/lecture_01.m4a")
        assert del_n == 2
        assert store.get_chunks("recordings/lecture_01.m4a") == []
        assert len(store.list_sources()) == 1
        assert store.delete_index_file() is True
        assert not store.exists() and store.delete_index_file() is False
        print("  [Pass 6/6] Cascade source removal & trivial single-file DB deletion verified.")

    print("=" * 72)
    print("  >>> ALL 6 STAGE 26.1 LOCAL CHUNK INDEX STORE TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage local SQLite transcript chunk index (Stage 26.1).")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_INDEX_DB,
        help="path to SQLite transcript index (default: transcripts/.index.db)",
    )
    parser.add_argument("--list", action="store_true", help="list indexed recordings without modifying disk")
    parser.add_argument("--inspect", metavar="SOURCE", help="print stored chunks for SOURCE")
    parser.add_argument("--delete", metavar="SOURCE", help="delete indexed chunks for SOURCE")
    parser.add_argument("--clear", action="store_true", help="remove the index database file completely")
    parser.add_argument("--test", action="store_true", help="run automated Stage 26.1 SQLite index tests")
    args = parser.parse_args()

    if args.test:
        sys.exit(0 if run_self_tests() else 1)

    store = TranscriptIndexStore(db_path=args.db)
    if args.clear:
        removed = store.delete_index_file()
        print(f"Removed {args.db}." if removed else f"No index file at {args.db}.")
        return
    if args.delete:
        count = store.delete_source(args.delete)
        print(f"Deleted {count} chunk(s) for {args.delete}." if count else f"Source not found: {args.delete}")
        return
    if args.inspect:
        print(store.inspect_summary(args.inspect))
        return
    if args.list:
        print(store.inspect_summary())
        return
    parser.print_help()


if __name__ == "__main__":
    main()
