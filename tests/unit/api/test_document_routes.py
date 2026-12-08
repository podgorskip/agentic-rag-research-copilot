from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentic_rag_copilot.api import APISettings, create_app
from agentic_rag_copilot.api._dependencies import get_document_catalog
from agentic_rag_copilot.domain.models import DocumentInfo
from agentic_rag_copilot.ingestion import IngestionSettings
from tests.mocks.api import InMemoryDocumentCatalog

_DOCUMENT = DocumentInfo(document_id="doc-1", source_uri="paper.pdf", chunk_count=3, enabled=True)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep a developer's own config/.env from influencing the app under test."""
    monkeypatch.chdir(tmp_path)


def _client(catalog: InMemoryDocumentCatalog) -> Iterator[TestClient]:
    app = create_app(APISettings(), IngestionSettings())
    app.dependency_overrides[get_document_catalog] = lambda: catalog
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def catalog() -> InMemoryDocumentCatalog:
    return InMemoryDocumentCatalog([_DOCUMENT])


@pytest.fixture
def client(catalog: InMemoryDocumentCatalog) -> Iterator[TestClient]:
    yield from _client(catalog)


def test_list_documents_returns_catalog_entries(client: TestClient) -> None:
    # When
    response = client.get("/documents")

    # Then
    assert response.status_code == 200
    assert response.json() == [_DOCUMENT.model_dump()]


def test_patch_document_toggles_enabled_state(
    client: TestClient, catalog: InMemoryDocumentCatalog
) -> None:
    # When
    response = client.patch("/documents/doc-1", json={"enabled": False})

    # Then
    assert response.status_code == 204
    assert [d.enabled for d in catalog.documents] == [False]


def test_patch_unknown_document_returns_404(client: TestClient) -> None:
    # When
    response = client.patch("/documents/ghost", json={"enabled": False})

    # Then
    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_patch_rejects_invalid_body(client: TestClient) -> None:
    # When
    response = client.patch("/documents/doc-1", json={"enabled": "maybe"})

    # Then
    assert response.status_code == 422


def test_delete_document_removes_it_and_404s_when_unknown(
    client: TestClient, catalog: InMemoryDocumentCatalog
) -> None:
    # When
    first = client.delete("/documents/doc-1")
    second = client.delete("/documents/doc-1")

    # Then
    assert first.status_code == 204
    assert catalog.documents == []
    assert second.status_code == 404


def test_store_failures_map_to_503() -> None:
    # Given
    failing = InMemoryDocumentCatalog([_DOCUMENT], fail_with=ValueError("qdrant down"))

    # When / Then
    for client in _client(failing):
        listed = client.get("/documents")
        patched = client.patch("/documents/doc-1", json={"enabled": True})
        deleted = client.delete("/documents/doc-1")
        assert listed.status_code == patched.status_code == deleted.status_code == 503
        assert "qdrant" not in listed.text
