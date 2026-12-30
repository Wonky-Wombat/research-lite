#
# __init__.py
# ResearchLite
#
# Created by Wonky-Wombat on 2026-09-22.
#

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from research_lite import Document, embedding_probe
from research_lite.manifest import IngestionManifest


class LibraryIndex:
    """Search a library's chunks by vector similarity and FTS5 keywords."""

    def __init__(
        self,
        library_root: Path,
        ids: list[int],
        documents: list[Document],
        vectors: np.ndarray,
        *,
        revision: str | None = None,
        probe: str | None = None,
    ) -> None:
        if not len(ids) == len(documents) == len(vectors):
            msg = f"Got {len(vectors)} vectors and {len(ids)} ids for {len(documents)} chunks."
            raise ValueError(msg)
        first_by_chunk_id: dict[str, int] = {}
        for position, document in enumerate(documents):
            key = str(document.metadata.get("chunk_id", position))
            kept = first_by_chunk_id.get(key)
            if kept is None or _source_path(document) < _source_path(documents[kept]):
                first_by_chunk_id[key] = position
        rows = sorted(first_by_chunk_id.values())
        vectors = vectors[rows] if len(rows) < len(documents) else vectors
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) if len(vectors) else 1.0
        self._library_root = library_root
        self.revision = revision
        self.probe = probe
        self._documents = [documents[row] for row in rows]
        self._documents_by_id = {ids[row]: documents[row] for row in rows}
        self._hidden_duplicates = len(documents) - len(rows)
        self._vectors = vectors / np.maximum(norms, 1e-12)

    @classmethod
    def load(cls, library_root: Path, *, expected_config: str | None = None) -> LibraryIndex:
        with closing(IngestionManifest.open(library_root)) as manifest, manifest.transaction():
            if (
                expected_config is not None
                and manifest.state_value("config_fingerprint") != expected_config
            ):
                raise RuntimeError(
                    f"Library at '{library_root}' was indexed with different embedding or chunking "
                    "settings. Run `researchlite library sync` with the settings used to query it."
                )
            revision = manifest.index_revision
            probe = manifest.state_value(embedding_probe.STATE_KEY)
            ids, documents, vectors = manifest.load_chunks()
            if expected_config is not None and not ids:
                raise FileNotFoundError(
                    f"No indexed chunks found in '{library_root}'. "
                    "Run `researchlite library sync` before querying this library."
                )
        return cls(library_root, ids, documents, vectors, revision=revision, probe=probe)

    def documents(self) -> list[Document]:
        return list(self._documents)

    def similarity_search(self, query_vector: Sequence[float], *, k: int = 4) -> list[Document]:
        if not self._documents or not query_vector or k < 1:
            return []
        if len(query_vector) != self._vectors.shape[1]:
            raise RuntimeError(
                "Embedding dimensions changed. Run `researchlite library sync` before searching."
            )
        scores = self._vectors @ np.asarray(query_vector, dtype=np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        return [self._documents[i] for i in top[np.argsort(-scores[top], kind="stable")]]

    def keyword_search(self, query: str, *, k: int = 4) -> list[Document]:
        with (
            closing(IngestionManifest.open(self._library_root)) as manifest,
            manifest.transaction(),
        ):
            if self.revision is not None and self.revision != manifest.index_revision:
                raise RuntimeError("The library changed during search. Retry the query.")
            ids = manifest.keyword_search(query, k=k + self._hidden_duplicates)
        return [self._documents_by_id[i] for i in ids if i in self._documents_by_id][:k]


def _source_path(document: Document) -> str:
    return str(document.metadata.get("source_path", ""))


__all__ = ["LibraryIndex"]
