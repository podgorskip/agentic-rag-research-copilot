"""Configurable ingestion pipeline fake, for use in the API test suite only.

Records every request it receives and can be told to fail, so route tests can exercise both the
success and error responses without loaders, models or a running Qdrant.
"""

from agentic_rag_copilot.domain.models import DocumentInfo, IngestRequest, IngestResponse
from agentic_rag_copilot.domain.protocols import DocumentCatalogProtocol
from agentic_rag_copilot.ingestion import IngestionPipeline

from .ingestion import InMemoryVectorStore, MockChunker, MockEmbedder


class MockIngestionPipeline(IngestionPipeline):
    """Returns a configured response, or raises a configured error, for every ingest call."""

    def __init__(
        self,
        response: IngestResponse | None = None,
        *,
        fail_with: Exception | None = None,
    ) -> None:
        super().__init__(
            loaders={},
            chunker=MockChunker(),
            embedder=MockEmbedder(),
            vector_store=InMemoryVectorStore(),
        )
        self.response = response or IngestResponse(document_id="mock-document", chunks_created=1)
        self.fail_with = fail_with
        self.requests: list[IngestRequest] = []

    async def ingest(self, request: IngestRequest) -> IngestResponse:
        self.requests.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        return self.response


class InMemoryDocumentCatalog(DocumentCatalogProtocol):
    """Document catalog fake that can be told to fail, for route tests."""

    def __init__(
        self, documents: list[DocumentInfo] | None = None, *, fail_with: Exception | None = None
    ) -> None:
        self.documents = list(documents or [])
        self.fail_with = fail_with

    async def list_documents(self) -> list[DocumentInfo]:
        if self.fail_with is not None:
            raise self.fail_with
        return list(self.documents)

    async def set_document_enabled(self, document_id: str, enabled: bool) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        matching = [d for d in self.documents if d.document_id == document_id]
        self.documents = [
            d.model_copy(update={"enabled": enabled}) if d.document_id == document_id else d
            for d in self.documents
        ]
        return sum(d.chunk_count for d in matching)

    async def delete_document(self, document_id: str) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        removed = sum(d.chunk_count for d in self.documents if d.document_id == document_id)
        self.documents = [d for d in self.documents if d.document_id != document_id]
        return removed
