#
# manifest.py
# ResearchLite
#
# Created by Wonky-Wombat on 2026-09-22.
#

"""SQLite-backed state for a local ResearchLite document library."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    import numpy as np

    from research_lite import Document
    from research_lite.embedding import EmbeddedDocument
from research_lite.chunk_kind import BODY
from research_lite.preprocessing import SplitConfig
from research_lite.running_text import RUNNING_TEXT_RULES

SCHEMA_VERSION = "5"
FAISS_SCHEMA_VERSION = "2"
RECHUNK_SCHEMA_VERSIONS = (FAISS_SCHEMA_VERSION, "4")
UPGRADABLE_SCHEMA_VERSIONS = (*RECHUNK_SCHEMA_VERSIONS, "3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS library_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    canonical_path TEXT PRIMARY KEY,
    indexed_source_id TEXT,
    indexed_config_fingerprint TEXT,
    indexed_at TEXT,
    last_attempt_source_id TEXT,
    last_attempt_at TEXT NOT NULL,
    last_refresh_error TEXT,
    CHECK (
        (indexed_source_id IS NULL
         AND indexed_config_fingerprint IS NULL
         AND indexed_at IS NULL)
        OR
        (indexed_source_id IS NOT NULL
         AND indexed_config_fingerprint IS NOT NULL
         AND indexed_at IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL,
    source_unit TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'body',
    text TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_source_path ON chunks(source_path);

CREATE TABLE IF NOT EXISTS vectors (
    id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """The manifest's file-level record for one library source."""

    canonical_path: str
    indexed_source_id: str | None
    indexed_config_fingerprint: str | None
    indexed_at: str | None
    last_attempt_source_id: str | None
    last_attempt_at: str
    last_refresh_error: str | None

    @property
    def has_indexed_content(self) -> bool:
        """Whether this source still has a successfully indexed version."""
        return self.indexed_source_id is not None


def config_fingerprint(*, model_name: str, split_config: SplitConfig) -> str:
    """Return a stable digest of settings that affect chunk vectors."""
    payload = {
        "embedding_model": model_name,
        "running_text_rules": RUNNING_TEXT_RULES,
        "chunk_size": split_config.chunk_size,
        "chunk_overlap": split_config.chunk_overlap,
        "keep_separator": split_config.keep_separator,
        "separators": list(split_config.separators),
        "separators_by_ext": {
            extension: list(separators)
            for extension, separators in sorted(split_config.separators_by_ext.items())
        },
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def resolve_library_root(path: str | Path, library_dir: str | Path | None = None) -> Path:
    """Choose the directory that owns the hidden ResearchLite state directory."""
    if library_dir is not None:
        return Path(library_dir).expanduser().resolve()
    candidate = Path(path).expanduser()
    return (candidate.parent if candidate.is_file() else candidate).resolve()


class IngestionManifest:
    """Own the local SQLite manifest for a single document library."""

    def __init__(self, state_dir: Path, connection: sqlite3.Connection) -> None:
        self._state_dir = state_dir
        self._connection = connection
        self._in_transaction = False

    @property
    def state_dir(self) -> Path:
        """Return the hidden directory containing this manifest database."""
        return self._state_dir

    @classmethod
    def initialize(
        cls, library_root: Path, *, current_config_fingerprint: str
    ) -> IngestionManifest:
        """Create or open a manifest without loading sources or chunks."""
        state_dir = library_root.expanduser().resolve() / ".researchlite"
        state_dir.mkdir(parents=True, exist_ok=True)
        connection = _connect(state_dir / "manifest.sqlite")
        existing_schema_version = _stored_schema_version(connection)
        if existing_schema_version in UPGRADABLE_SCHEMA_VERSIONS:
            _upgrade_schema(state_dir, connection, existing_schema_version)
            existing_schema_version = SCHEMA_VERSION
        if existing_schema_version is not None and existing_schema_version != SCHEMA_VERSION:
            connection.close()
            msg = (
                f"Manifest at {state_dir} uses schema version {existing_schema_version}. "
                "Delete .researchlite and run `researchlite library sync` again."
            )
            raise RuntimeError(msg)
        connection.executescript(SCHEMA)
        if _rebuild_chunk_tables_if_outdated(connection):
            connection.execute(
                "INSERT INTO library_state(key, value) VALUES ('config_fingerprint', '') "
                "ON CONFLICT(key) DO UPDATE SET value = ''"
            )

        for key, value in {
            "initialized_at": _utc_now(),
            "config_fingerprint": current_config_fingerprint,
        }.items():
            connection.execute(
                "INSERT OR IGNORE INTO library_state(key, value) VALUES (?, ?)", (key, value)
            )
        for key, value in {
            "schema_version": SCHEMA_VERSION,
            "library_root": str(library_root.expanduser().resolve()),
        }.items():
            connection.execute(
                "INSERT INTO library_state(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
        connection.commit()
        return cls(state_dir, connection)

    @classmethod
    def open(cls, library_root: Path) -> IngestionManifest:
        """Open an existing manifest without changing its recorded state."""
        state_dir = library_root.expanduser().resolve() / ".researchlite"
        database_path = state_dir / "manifest.sqlite"
        if not database_path.is_file():
            msg = (
                f"No ResearchLite manifest found at {database_path}. "
                "Run `researchlite library sync` first."
            )
            raise FileNotFoundError(msg)

        connection = _connect(database_path)
        try:
            schema_version = _stored_schema_version(connection)
            if schema_version is None:
                msg = f"Manifest at {database_path} has no schema version."
                raise RuntimeError(msg)
            if schema_version in UPGRADABLE_SCHEMA_VERSIONS:
                _upgrade_schema(state_dir, connection, schema_version)
            elif schema_version != SCHEMA_VERSION:
                msg = (
                    f"Unsupported manifest schema version at {database_path}. "
                    "Delete .researchlite and run `researchlite library sync` again."
                )
                raise RuntimeError(msg)
            elif _rebuild_chunk_tables_if_outdated(connection):
                connection.execute(
                    "INSERT INTO library_state(key, value) VALUES ('config_fingerprint', '') "
                    "ON CONFLICT(key) DO UPDATE SET value = ''"
                )
                connection.commit()
        except Exception:
            connection.close()
            raise
        return cls(state_dir, connection)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Read one snapshot or publish a group of changes together."""
        self._connection.execute("BEGIN")
        self._in_transaction = True
        try:
            with self._connection:
                yield
        finally:
            self._in_transaction = False

    def _commit(self) -> None:
        if not self._in_transaction:
            self._connection.commit()

    def get_source(self, path: str | Path) -> SourceRecord | None:
        """Return the existing record for a source path, if any."""
        row = self._connection.execute(
            "SELECT canonical_path, indexed_source_id, indexed_config_fingerprint, "
            "indexed_at, last_attempt_source_id, last_attempt_at, last_refresh_error "
            "FROM sources WHERE canonical_path = ?",
            (_canonical_path(path),),
        ).fetchone()
        return _source_record(row) if row is not None else None

    def list_sources(self) -> list[SourceRecord]:
        """Return all source records in stable path order."""
        rows = self._connection.execute(
            """
            SELECT canonical_path, indexed_source_id, indexed_config_fingerprint,
                   indexed_at, last_attempt_source_id, last_attempt_at, last_refresh_error
            FROM sources
            ORDER BY canonical_path
            """
        ).fetchall()
        return [_source_record(row) for row in rows]

    def record_indexed_source(
        self,
        *,
        path: str | Path,
        source_id: str,
        config_fingerprint: str,
    ) -> None:
        """Record a source whose current version was successfully indexed."""
        now = _utc_now()
        self._connection.execute(
            "INSERT INTO sources("
            "canonical_path, indexed_source_id, indexed_config_fingerprint, indexed_at, "
            "last_attempt_source_id, last_attempt_at, last_refresh_error"
            ") VALUES (?, ?, ?, ?, ?, ?, NULL) "
            "ON CONFLICT(canonical_path) DO UPDATE SET "
            "indexed_source_id = excluded.indexed_source_id, "
            "indexed_config_fingerprint = excluded.indexed_config_fingerprint, "
            "indexed_at = excluded.indexed_at, "
            "last_attempt_source_id = excluded.last_attempt_source_id, "
            "last_attempt_at = excluded.last_attempt_at, "
            "last_refresh_error = NULL",
            (
                _canonical_path(path),
                source_id,
                config_fingerprint,
                now,
                source_id,
                now,
            ),
        )
        self._commit()

    def record_refresh_failure(
        self,
        *,
        path: str | Path,
        source_id: str | None,
        error_message: str,
        keep_indexed_version: bool = True,
    ) -> None:
        """Record a failed refresh, keeping any prior indexed version unless told otherwise."""
        now = _utc_now()
        forget_indexed_version = (
            ""
            if keep_indexed_version
            else ", indexed_source_id = NULL, indexed_config_fingerprint = NULL, indexed_at = NULL"
        )
        self._connection.execute(
            "INSERT INTO sources("
            "canonical_path, indexed_source_id, indexed_config_fingerprint, indexed_at, "
            "last_attempt_source_id, last_attempt_at, last_refresh_error"
            ") VALUES (?, NULL, NULL, NULL, ?, ?, ?) "
            "ON CONFLICT(canonical_path) DO UPDATE SET "
            "last_attempt_source_id = excluded.last_attempt_source_id, "
            "last_attempt_at = excluded.last_attempt_at, "
            "last_refresh_error = excluded.last_refresh_error" + forget_indexed_version,
            (_canonical_path(path), source_id, now, error_message),
        )
        self._commit()

    @property
    def index_revision(self) -> str | None:
        return self.state_value("index_revision")

    def _commit_index_change(self, *, changed: bool = True) -> None:
        """Publish the new revision in the same transaction as the indexed data."""
        if changed:
            self.set_state_value("index_revision", uuid4().hex)
        else:
            self._commit()

    def chunk_batches(self, size: int = 128) -> Iterator[list[tuple[int, str]]]:
        """Stream text without loading the old vectors or touching source files."""
        cursor = self._connection.execute("SELECT id, text FROM chunks ORDER BY id")
        cursor.row_factory = None
        while rows := cursor.fetchmany(size):
            yield rows

    def replace_vectors(self, vectors: Sequence[tuple[int, list[float]]]) -> None:
        """Replace only the dense vectors, preserving citation and FTS row IDs."""
        import numpy as np

        self._connection.executemany(
            "INSERT INTO vectors(id, vector) VALUES (?, ?) "
            "ON CONFLICT(id) DO UPDATE SET vector = excluded.vector",
            (
                (row_id, np.asarray(vector, dtype=np.float32).tobytes())
                for row_id, vector in vectors
            ),
        )
        self._commit_index_change(changed=bool(vectors))

    def add_chunks(self, embedded_documents: list[EmbeddedDocument]) -> None:
        """Store chunk text, citation fields, and float32 vectors."""
        import numpy as np

        for embedded in embedded_documents:
            metadata = embedded.document.metadata
            cursor = self._connection.execute(
                "INSERT INTO chunks(source_path, title, source_unit, chunk_id, kind, text) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    _canonical_path(metadata["source_path"]),
                    str(metadata.get("title", "")),
                    str(metadata.get("source_unit", "")),
                    str(metadata["chunk_id"]),
                    str(metadata.get("kind", "body")),
                    embedded.document.page_content,
                ),
            )
            self._connection.execute(
                "INSERT INTO vectors(id, vector) VALUES (?, ?)",
                (cursor.lastrowid, np.asarray(embedded.vector, dtype=np.float32).tobytes()),
            )
        self._commit_index_change(changed=bool(embedded_documents))

    def delete_chunks(self, paths: list[Path]) -> int:
        """Delete every chunk that belongs to the given source paths."""
        deleted = 0
        for path in paths:
            cursor = self._connection.execute(
                "DELETE FROM chunks WHERE source_path = ?", (_canonical_path(path),)
            )
            deleted += cursor.rowcount
        self._commit_index_change(changed=bool(deleted))
        return deleted

    def clear_chunks(self) -> None:
        """Delete every stored chunk before a full rebuild."""
        self._connection.execute("DELETE FROM vectors")
        self._connection.execute("DELETE FROM chunks")
        self._commit_index_change()

    def set_chunk_title(self, path: Path, title: str) -> None:
        """Change the display title stored with a source's chunks."""
        self._connection.execute(
            "UPDATE chunks SET title = ? WHERE source_path = ?", (title, _canonical_path(path))
        )
        self._commit_index_change()

    def chunk_count(self) -> int:
        """Return the number of stored chunks."""
        return int(self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def vectors_match(self, dimensions: int) -> bool:
        """Check float32 widths and coverage without reading vector contents into Python."""
        return (
            self._connection.execute(
                "SELECT 1 FROM chunks LEFT JOIN vectors USING (id) "
                "WHERE vector IS NULL OR length(vector) != ? LIMIT 1",
                (dimensions * 4,),
            ).fetchone()
            is None
        )

    def sources_containing(self, terms: Sequence[str]) -> list[str]:
        """The documents whose body text holds every one of these words.

        Naming them rather than counting them is what a question like "which papers are
        about computer vision" needs; a count alongside every title in the library leaves
        the caller to guess which ones matched.
        """
        wanted = [term for term in (t.strip().lower() for t in terms) if term]
        if not wanted:
            return []
        match = " AND ".join(f'"{term}"' for term in dict.fromkeys(wanted))
        rows = self._connection.execute(
            "SELECT DISTINCT source_path FROM chunks WHERE kind = ? AND id IN "
            "(SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?) ORDER BY source_path",
            (BODY, match),
        ).fetchall()
        return [str(row["source_path"]) for row in rows]

    def documents_containing(self, terms: Sequence[str]) -> int:
        """Count the documents whose body text holds every one of these words."""
        return len(self.sources_containing(terms))

    def keyword_search(self, query: str, *, k: int) -> list[int]:
        """Return ids of up to ``k`` chunks ranked by FTS5 BM25."""
        terms = re.findall(r"\w+", query.lower())
        if not terms or k < 1:
            return []
        rows = self._connection.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (" OR ".join(f'"{term}"' for term in dict.fromkeys(terms)), k),
        ).fetchall()
        return [int(row[0]) for row in rows]

    def chunk_neighbourhood(self, chunk_id: str, *, radius: int) -> list[Document]:
        """Return a stored chunk together with its neighbours from the same source."""
        from research_lite import Document
        from research_lite.chunk_kind import BODY

        anchor = self._connection.execute(
            "SELECT id, source_path FROM chunks WHERE chunk_id = ? ORDER BY id LIMIT 1",
            (chunk_id,),
        ).fetchone()
        if anchor is None:
            return []
        cursor = self._connection.execute(
            "SELECT title, source_unit, chunk_id, kind, text FROM chunks "
            "WHERE source_path = ? AND id BETWEEN ? AND ? ORDER BY id",
            (anchor["source_path"], int(anchor["id"]) - radius, int(anchor["id"]) + radius),
        )
        cursor.row_factory = None
        return [
            Document(
                page_content=text,
                metadata={
                    "source_path": str(anchor["source_path"]),
                    "title": title,
                    "source_unit": source_unit,
                    "chunk_id": neighbour_id,
                    "kind": kind or BODY,
                },
            )
            for title, source_unit, neighbour_id, kind, text in cursor
        ]

    def load_chunks(self) -> tuple[list[int], list[Document], np.ndarray]:
        """Return stored chunks and their vectors as one float32 matrix."""
        import numpy as np

        from research_lite import Document

        cursor = self._connection.execute(
            "SELECT id, source_path, title, source_unit, chunk_id, kind, text FROM chunks "
            "ORDER BY id"
        )
        cursor.row_factory = None
        rows = cursor.fetchall()
        documents = [
            Document(
                page_content=text,
                metadata={
                    "source_path": source_path,
                    "title": title,
                    "source_unit": source_unit,
                    "chunk_id": chunk_id,
                    "kind": kind,
                },
            )
            for _, source_path, title, source_unit, chunk_id, kind, text in rows
        ]
        ids = [int(row[0]) for row in rows]
        if not documents:
            return ids, documents, np.zeros((0, 0), dtype=np.float32)
        cursor = self._connection.execute(
            "SELECT vector FROM chunks LEFT JOIN vectors USING (id) ORDER BY chunks.id"
        )
        cursor.row_factory = None
        blobs: list[bytes] = [row[0] for row in cursor]
        width = len(blobs[0]) if blobs and blobs[0] else 0
        if (
            not width
            or width % 4
            or len(blobs) != len(ids)
            or any(blob is None or len(blob) != width for blob in blobs)
        ):
            raise RuntimeError(
                "Missing or inconsistent vectors. Run `researchlite library sync` to repair them."
            )
        vectors = np.frombuffer(b"".join(blobs), dtype=np.float32)
        return ids, documents, vectors.reshape(len(documents), -1)

    def remove_source(self, path: str | Path) -> None:
        """Remove a source record after its indexed chunks have been removed."""
        self._connection.execute(
            "DELETE FROM sources WHERE canonical_path = ?", (_canonical_path(path),)
        )
        self._commit()

    def set_state_value(self, key: str, value: str) -> None:
        """Store a manifest-wide state value."""
        self._connection.execute(
            "INSERT INTO library_state(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self._commit()

    def state_value(self, key: str) -> str | None:
        """Return a manifest-wide state value, if present."""
        row = self._connection.execute(
            "SELECT value FROM library_state WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row is not None else None


def _canonical_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def _stored_schema_version(connection: sqlite3.Connection) -> str | None:
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'library_state'"
    ).fetchone()
    if table is None:
        return None
    row = connection.execute(
        "SELECT value FROM library_state WHERE key = 'schema_version'"
    ).fetchone()
    return str(row["value"]) if row is not None else None


# The tables a rebuild recreates. Anything else has to go through a schema version bump,
# because dropping these would not bring it up to date and the check would never settle.
REBUILDABLE_TABLES = ("chunks", "vectors", "chunks_fts")

DROP_REBUILDABLE_TABLES = (
    "DROP TRIGGER IF EXISTS chunks_fts_insert;"
    "DROP TRIGGER IF EXISTS chunks_fts_delete;"
    "DROP TABLE IF EXISTS chunks_fts;"
    "DROP TABLE IF EXISTS vectors;"
    "DROP TABLE IF EXISTS chunks;"
)


@cache
def expected_columns() -> dict[str, frozenset[str]]:
    """Ask SQLite which columns ``SCHEMA`` defines, so no column list is maintained by hand."""
    probe = sqlite3.connect(":memory:")
    try:
        probe.executescript(SCHEMA)
        return {
            table: frozenset(str(row[1]) for row in probe.execute(f"PRAGMA table_info({table})"))
            for table in REBUILDABLE_TABLES
        }
    finally:
        probe.close()


def _rebuild_chunk_tables_if_outdated(connection: sqlite3.Connection) -> bool:
    """Recreate the chunk tables when they predate a column, so one re-index can refill them."""
    for table, columns in expected_columns().items():
        stored = {str(row["name"]) for row in connection.execute(f"PRAGMA table_info({table})")}
        if stored.issuperset(columns):
            continue
        connection.executescript(DROP_REBUILDABLE_TABLES)
        connection.executescript(SCHEMA)
        return True
    return False


def _upgrade_schema(state_dir: Path, connection: sqlite3.Connection, version: str) -> None:
    connection.executescript(SCHEMA)
    rebuilt = _rebuild_chunk_tables_if_outdated(connection)
    rechunk = rebuilt or version in RECHUNK_SCHEMA_VERSIONS
    connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    values = {"schema_version": SCHEMA_VERSION}
    if rechunk:
        values["config_fingerprint"] = ""
    for key, value in values.items():
        connection.execute(
            "INSERT INTO library_state(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
    connection.commit()
    if version == FAISS_SCHEMA_VERSION:
        for filename in ("index.faiss", "index.pkl"):
            (state_dir / filename).unlink(missing_ok=True)


def _connect(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def _source_record(row: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        canonical_path=str(row["canonical_path"]),
        indexed_source_id=(
            str(row["indexed_source_id"]) if row["indexed_source_id"] is not None else None
        ),
        indexed_config_fingerprint=(
            str(row["indexed_config_fingerprint"])
            if row["indexed_config_fingerprint"] is not None
            else None
        ),
        indexed_at=str(row["indexed_at"]) if row["indexed_at"] is not None else None,
        last_attempt_source_id=(
            str(row["last_attempt_source_id"])
            if row["last_attempt_source_id"] is not None
            else None
        ),
        last_attempt_at=str(row["last_attempt_at"]),
        last_refresh_error=(
            str(row["last_refresh_error"]) if row["last_refresh_error"] is not None else None
        ),
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
