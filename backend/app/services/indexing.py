"""Independent per-architecture document indexing coordinator."""

from dataclasses import dataclass, field
import logging
import time
from typing import Any, Callable, Sequence

from app.db.database import Database
from app.db.repositories import DocumentRepository, IndexRecordRepository
from app.schemas.models import ArchitectureName, DocumentRecord, IndexRecord, PageContent

logger = logging.getLogger(__name__)

ALL_ARCHITECTURES: tuple[ArchitectureName, ...] = ("vector", "hierarchical", "pageindex")


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    """Output produced by a single architecture's index builder."""

    artifact_path: str | None = None
    external_doc_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


IndexBuilder = Callable[[DocumentRecord, list[PageContent]], IndexBuildResult]


class IndexingService:
    """Coordinates independent indexing jobs for Vector, Hierarchical, and PageIndex."""

    def __init__(
        self,
        db: Database,
        builders: dict[ArchitectureName, IndexBuilder] | None = None,
    ) -> None:
        self._doc_repo = DocumentRepository(db)
        self._index_repo = IndexRecordRepository(db)
        self._builders: dict[ArchitectureName, IndexBuilder] = dict(builders or {})

    def register_builder(self, architecture: ArchitectureName, builder: IndexBuilder) -> None:
        """Register or replace an index builder for a single architecture."""
        self._builders[architecture] = builder

    def queue_indexes(
        self,
        document_id: str,
        architectures: Sequence[ArchitectureName] | None = None,
    ) -> list[IndexRecord]:
        """Mark each selected architecture as 'queued' without starting execution yet."""
        self._doc_repo.get_document(document_id)
        targets = tuple(architectures or ALL_ARCHITECTURES)
        records: list[IndexRecord] = []
        for arch in targets:
            records.append(
                self._index_repo.upsert_index(
                    document_id=document_id,
                    architecture=arch,
                    status="queued",
                    error_message=None,
                )
            )
        return records

    def run_single_architecture(
        self,
        document_id: str,
        architecture: ArchitectureName,
    ) -> IndexRecord:
        """Run indexing for one architecture in isolation so failures never propagate."""
        document = self._doc_repo.get_document(document_id)
        pages = self._doc_repo.get_pages(document_id)

        self._index_repo.upsert_index(
            document_id=document_id,
            architecture=architecture,
            status="processing",
            error_message=None,
        )

        started = time.perf_counter()
        builder = self._builders.get(architecture)
        if builder is None:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            msg = f"No index builder registered for architecture '{architecture}'"
            logger.warning("Indexing skipped/failed doc=%s arch=%s reason=%s", document_id, architecture, msg)
            record = self._index_repo.upsert_index(
                document_id=document_id,
                architecture=architecture,
                status="failed",
                build_time_ms=elapsed_ms,
                error_message=msg,
            )
            self._sync_document_status(document_id)
            return record

        try:
            result = builder(document, pages)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Indexing completed doc=%s arch=%s elapsed_ms=%.1f",
                document_id,
                architecture,
                elapsed_ms,
            )
            record = self._index_repo.upsert_index(
                document_id=document_id,
                architecture=architecture,
                status="completed",
                artifact_path=result.artifact_path,
                external_doc_id=result.external_doc_id,
                metadata=result.metadata,
                build_time_ms=elapsed_ms,
                error_message=None,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.exception(
                "Indexing failed doc=%s arch=%s elapsed_ms=%.1f",
                document_id,
                architecture,
                elapsed_ms,
            )
            record = self._index_repo.upsert_index(
                document_id=document_id,
                architecture=architecture,
                status="failed",
                build_time_ms=elapsed_ms,
                error_message=str(exc),
            )

        self._sync_document_status(document_id)
        return record

    def _sync_document_status(self, document_id: str) -> None:
        """Update document status based on current per-architecture index statuses."""
        all_records = self._index_repo.list_for_document(document_id)
        if any(r.status == "completed" for r in all_records):
            self._doc_repo.update_status(document_id, "indexed")
        elif all_records and all(r.status == "failed" for r in all_records):
            self._doc_repo.update_status(document_id, "failed", "All indexing jobs failed")

    def run_indexing_jobs(
        self,
        document_id: str,
        architectures: Sequence[ArchitectureName] | None = None,
    ) -> list[IndexRecord]:
        """Run independent indexing jobs for all requested architectures."""
        targets = tuple(architectures or ALL_ARCHITECTURES)
        return [self.run_single_architecture(document_id, arch) for arch in targets]
