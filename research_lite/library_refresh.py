#
# library_refresh.py
# ResearchLite
#
# Created by Wonky-Wombat on 2026-09-25.
#

"""Apply safe, incremental updates to a ResearchLite document library."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from research_lite import Document, embedding_probe
from research_lite.embedding import EmbeddedDocument, EmbeddingService
from research_lite.ingestion import (
    PDF_READER,
    SUPPORTED_EXTENSIONS,
    IngestReport,
    load_documents,
    read_title,
)
from research_lite.library_backup import RefreshBackup
from research_lite.library_lock import acquire_refresh_lock
from research_lite.manifest import IngestionManifest
from research_lite.preprocessing import SplitConfig, split_documents
from research_lite.refresh_plan import RefreshPlan, plan_library_refresh
from research_lite.utils.loader_utils import build_source_metadata

TITLE_RULES = "2"


@dataclass(frozen=True, slots=True)
class RefreshProgress:
    """Progress for source files or, when source is None, stored chunks."""

    source: Path | None
    index: int
    total: int
    done_bytes: int
    total_bytes: int


@dataclass(slots=True)
class RefreshResult:
    """The outcome of applying a library refresh plan."""

    plan: RefreshPlan
    indexed_sources: list[Path] = field(default_factory=list)
    failed_sources: list[Path] = field(default_factory=list)
    deleted_chunks: int = 0
    added_chunks: int = 0
    reembedded_chunks: int = 0


def refresh_library(
    library_root: Path,
    *,
    current_config_fingerprint: str,
    load_embedding_service: Callable[[], EmbeddingService],
    split_config: SplitConfig,
    extensions: list[str] | None = None,
    on_progress: Callable[[RefreshProgress], None] | None = None,
) -> RefreshResult:
    """Synchronize a library while holding an exclusive refresh lock."""
    root = library_root.expanduser().resolve()
    state_dir = root / ".researchlite"
    normalized_extensions = extensions or list(SUPPORTED_EXTENSIONS)
    preflight_manifest = IngestionManifest.open(root)
    preflight_manifest.close()
    with acquire_refresh_lock(state_dir):
        RefreshBackup.recover_interrupted_refresh(state_dir)
        with closing(IngestionManifest.open(root)) as manifest:
            plan = plan_library_refresh(
                root,
                manifest,
                current_config_fingerprint=current_config_fingerprint,
                extensions=normalized_extensions,
            )
            result = RefreshResult(plan=plan)
            has_chunks = manifest.chunk_count() > 0
            if not has_chunks and not plan.sources_requiring_indexing and not plan.deleted:
                return result

            try:
                service = load_embedding_service()
            except Exception as exc:
                raise RuntimeError(f"Could not load the embedding model: {exc}") from exc
            current = embedding_probe.measure(service)
            rebuild = plan.configuration_changed or (
                has_chunks and _needs_reembedding(manifest, current)
            )
            if rebuild and plan.failed:
                failure = plan.failed[0]
                raise RuntimeError(f"Could not inspect {failure.path}: {failure.reason}")

            if not (rebuild or plan.sources_requiring_indexing or plan.deleted):
                with manifest.transaction():
                    _refresh_titles(manifest, plan.unchanged)
                return result

            with _refresh_transaction(manifest):
                _apply_refresh_plan(
                    manifest,
                    result,
                    current_config_fingerprint=current_config_fingerprint,
                    embedding_service=service,
                    split_config=split_config,
                    extensions=normalized_extensions,
                    on_progress=on_progress,
                    rebuild=rebuild,
                    dimensions=len(current),
                )
                if rebuild or not has_chunks:
                    manifest.set_state_value(
                        embedding_probe.STATE_KEY, embedding_probe.encode(current)
                    )
                _refresh_titles(manifest, plan.unchanged)
            return result


def _needs_reembedding(manifest: IngestionManifest, current: list[float]) -> bool:
    recorded = embedding_probe.decode(manifest.state_value(embedding_probe.STATE_KEY))
    return (
        recorded is None
        or embedding_probe.drifted(recorded, current)
        or not manifest.vectors_match(len(current))
    )


@contextmanager
def _refresh_transaction(manifest: IngestionManifest) -> Iterator[None]:
    """SQLite rolls back exceptions. Keep a snapshot for interrupted processes."""
    backup = RefreshBackup.create(manifest.state_dir)
    try:
        with manifest.transaction():
            yield
    except BaseException:
        backup.discard()
        raise
    else:
        backup.complete()


def _source_size(source: Path) -> int:
    try:
        return source.stat().st_size
    except OSError:
        return 0


def _refresh_titles(manifest: IngestionManifest, sources: list[Path]) -> None:
    """Re-read titles of already indexed sources once after the title rules change."""
    if manifest.state_value("title_rules") == TITLE_RULES:
        return
    for source in sources:
        try:
            title = read_title(source)
        except Exception:
            continue
        manifest.set_chunk_title(source, title)
    manifest.set_state_value("title_rules", TITLE_RULES)


def _embed(
    service: EmbeddingService, chunks: list[Document], dimensions: int
) -> list[EmbeddedDocument]:
    import numpy as np

    embedded = service.embed_documents(chunks)
    if len(embedded) != len(chunks) or not embedded:
        raise RuntimeError("Expected one embedding per nonempty chunk.")
    vectors = np.asarray([item.vector for item in embedded], dtype=np.float32)
    if (
        vectors.shape != (len(chunks), dimensions)
        or not np.isfinite(vectors).all()
        or not vectors.any(axis=1).all()
    ):
        raise RuntimeError("Invalid document vectors for the current embedding model.")
    return embedded


def _reembed_stored_chunks(
    manifest: IngestionManifest,
    service: EmbeddingService,
    dimensions: int,
    on_progress: Callable[[RefreshProgress], None] | None,
) -> int:
    total = manifest.chunk_count()
    done = 0
    for batch in manifest.chunk_batches():
        if on_progress is not None:
            on_progress(RefreshProgress(None, done, total, 0, 0))
        chunks = [Document(page_content=text) for _, text in batch]
        try:
            embedded = _embed(service, chunks, dimensions)
        except Exception as exc:
            raise RuntimeError(f"Could not re-embed stored chunks: {exc}") from exc
        manifest.replace_vectors(
            [(row_id, item.vector) for (row_id, _), item in zip(batch, embedded, strict=True)]
        )
        done += len(batch)
    if on_progress is not None and done:
        on_progress(RefreshProgress(None, done, total, 0, 0))
    return done


def _apply_refresh_plan(
    manifest: IngestionManifest,
    result: RefreshResult,
    *,
    current_config_fingerprint: str,
    embedding_service: EmbeddingService,
    split_config: SplitConfig,
    extensions: list[str],
    on_progress: Callable[[RefreshProgress], None] | None,
    rebuild: bool,
    dimensions: int,
) -> None:
    plan = result.plan
    if plan.configuration_changed:
        result.deleted_chunks = manifest.chunk_count()
        manifest.clear_chunks()
        manifest.set_state_value("config_fingerprint", current_config_fingerprint)
    else:
        removed = [*plan.deleted, *plan.changed] if rebuild else plan.deleted
        result.deleted_chunks = manifest.delete_chunks(removed)
        if rebuild:
            result.reembedded_chunks = _reembed_stored_chunks(
                manifest, embedding_service, dimensions, on_progress
            )

    for source in plan.deleted:
        manifest.remove_source(source)

    pending = [*plan.new, *plan.changed]
    changed = set(plan.changed)
    sizes = [_source_size(source) for source in pending]
    total_bytes = sum(sizes)
    done_bytes = 0
    for index, source in enumerate(pending, start=1):
        if on_progress is not None:
            on_progress(RefreshProgress(source, index, len(pending), done_bytes, total_bytes))
        done_bytes += sizes[index - 1]
        source_id = None
        try:
            source_id = str(build_source_metadata(source)["source_id"])
            report = IngestReport()
            documents = load_documents(str(source), extensions=extensions, report=report)
            if report.failures:
                raise RuntimeError(report.failures[0].reason)
            chunks = split_documents(documents, config=split_config)
            embedded = _embed(embedding_service, chunks, dimensions)
        except Exception as exc:
            if rebuild:
                raise RuntimeError(f"Could not rebuild the index for {source}: {exc}") from exc
            result.failed_sources.append(source)
            manifest.record_refresh_failure(
                path=source,
                source_id=source_id,
                error_message=str(exc) or "Could not load, split, or embed this source.",
            )
            continue

        if not rebuild and source in changed:
            result.deleted_chunks += manifest.delete_chunks([source])
        manifest.add_chunks(embedded)
        manifest.record_indexed_source(
            path=source,
            source_id=source_id,
            config_fingerprint=current_config_fingerprint,
        )
        result.indexed_sources.append(source)
        result.added_chunks += len(embedded)

    if any(ext.lower().lstrip(".") == "pdf" for ext in extensions):
        manifest.set_state_value("pdf_reader", PDF_READER)


__all__ = ["RefreshProgress", "RefreshResult", "refresh_library"]
