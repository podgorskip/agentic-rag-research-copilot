"""Unit tests asserting the uniform ``{"detail": str}`` error contract and input size caps."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentic_rag_copilot.api import APISettings, create_app
from agentic_rag_copilot.api._dependencies import (
    get_agentic_loop_service,
    get_ingestion_pipeline,
)
from agentic_rag_copilot.domain.exceptions import EmbeddingError, LLMError
from agentic_rag_copilot.domain.models import AskRequest, AskResponse
from agentic_rag_copilot.ingestion import IngestionError, IngestionSettings, IngestionStage
from tests.mocks.api import MockIngestionPipeline

_MAX_UPLOAD_BYTES: Final[int] = 1024
_ASK_LIMIT_BYTES: Final[int] = 64 * 1024


class _FailingLoop:
    """Fake loop that raises a configured exception on ``ask()``."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with

    async def ask(self, request: AskRequest) -> AskResponse:
        if self.fail_with is not None:
            raise self.fail_with
        return AskResponse(query=request.query, answer="ok", citations=[], iterations_taken=1)


def _assert_error_contract(response: Any, expected_status: int, secret: str = "") -> None:
    """Assert response status, ``{"detail": str}`` shape, and absence of tracebacks/secrets.

    Args:
        response: HTTP response returned by ``TestClient``.
        expected_status: Expected HTTP status code.
        secret: Optional sensitive string that must not appear in the response body.
    """
    assert response.status_code == expected_status
    body = response.json()
    assert set(body) == {"detail"}
    assert isinstance(body["detail"], str)
    assert body["detail"].strip() != ""
    assert "Traceback" not in response.text
    if secret:
        assert secret not in response.text


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep a developer's own ``config/.env`` from influencing the app under test.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary working directory.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def pipeline() -> MockIngestionPipeline:
    """Provide a fresh ``MockIngestionPipeline`` per test.

    Returns:
        Configured ``MockIngestionPipeline``.
    """
    return MockIngestionPipeline()


@pytest.fixture
def loop() -> _FailingLoop:
    """Provide a fresh fake loop per test.

    Returns:
        Configured ``_FailingLoop``.
    """
    return _FailingLoop()


@pytest.fixture
def client(pipeline: MockIngestionPipeline, loop: _FailingLoop) -> Iterator[TestClient]:
    """Build a ``TestClient`` with pipeline and loop dependencies overridden.

    Args:
        pipeline: Fake ingestion pipeline.
        loop: Fake agentic loop.

    Yields:
        Active ``TestClient``.
    """
    app = create_app(
        APISettings(max_upload_bytes=_MAX_UPLOAD_BYTES),
        IngestionSettings(),
    )
    app.dependency_overrides[get_ingestion_pipeline] = lambda: pipeline
    app.dependency_overrides[get_agentic_loop_service] = lambda: loop
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_ingest_oversized_multipart_returns_413_error_contract(client: TestClient) -> None:
    """Verify oversized ``/ingest`` upload returns 413 with ``{"detail": str}``."""
    # Given
    oversized = b"%PDF" + b"x" * (_MAX_UPLOAD_BYTES + 1)

    # When
    response = client.post("/ingest", files={"file": ("big.pdf", oversized, "application/pdf")})

    # Then
    _assert_error_contract(response, 413)


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_ask_routes_reject_body_over_64kib_with_413_error_contract(
    client: TestClient, path: str
) -> None:
    """Verify ``/ask`` and ``/ask/stream`` enforce the fixed 64 KiB JSON body cap."""
    # Given
    oversized_query = "a" * (_ASK_LIMIT_BYTES + 128)

    # When
    response = client.post(path, json={"query": oversized_query})

    # Then
    _assert_error_contract(response, 413)


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/ingest", {"source_uri": "notes.docx", "source_type": "docx"}),
        ("/ask", {"query": ""}),
        ("/ask", {"query": "q", "top_k": 0}),
        ("/ask/stream", {"query": ""}),
        ("/ask/stream", {"query": "q", "top_k": 99}),
    ],
)
def test_validation_errors_return_422_string_detail_contract(
    client: TestClient, path: str, payload: dict[str, object]
) -> None:
    """Verify all 422 validation errors conform to ``{"detail": str}`` without tracebacks."""
    # When
    response = client.post(path, json=payload)

    # Then
    _assert_error_contract(response, 422)


def test_ingest_pipeline_failure_returns_422_error_contract(
    client: TestClient, pipeline: MockIngestionPipeline
) -> None:
    """Verify ``IngestionError`` maps to 422 ``{"detail": str}`` without leaking file paths."""
    # Given
    pipeline.fail_with = IngestionError("/secret/local.pdf", IngestionStage.LOAD, "bad pdf")

    # When
    response = client.post(
        "/ingest", json={"source_uri": "/secret/local.pdf", "source_type": "pdf"}
    )

    # Then
    _assert_error_contract(response, 422, secret="/secret/local.pdf")


def test_ask_synthesizer_rejection_returns_502_error_contract(
    client: TestClient, loop: _FailingLoop
) -> None:
    """Verify synthesizer ``ValueError`` maps to 502 ``{"detail": str}`` without leaking details."""
    # Given
    loop.fail_with = ValueError("unknown chunk_id=secret-chunk-42")

    # When
    response = client.post("/ask", json={"query": "What is RAG?"})

    # Then
    _assert_error_contract(response, 502, secret="secret-chunk-42")


def test_infrastructure_errors_return_503_error_contract(
    client: TestClient, pipeline: MockIngestionPipeline, loop: _FailingLoop
) -> None:
    """Verify ``EmbeddingError`` and ``LLMError`` map to 503 ``{"detail": str}`` safely."""
    # Given
    pipeline.fail_with = EmbeddingError("internal-embed-secret")
    loop.fail_with = LLMError("internal-llm-secret")

    # When
    ingest_response = client.post(
        "/ingest", json={"source_uri": "https://example.org", "source_type": "html"}
    )
    ask_response = client.post("/ask", json={"query": "What is RAG?"})

    # Then
    _assert_error_contract(ingest_response, 503, secret="internal-embed-secret")
    _assert_error_contract(ask_response, 503, secret="internal-llm-secret")


def test_unexpected_exception_returns_500_without_traceback(client: TestClient) -> None:
    """Verify unhandled exceptions return 500 ``{"detail": str}`` with no traceback leaked."""
    # Given
    app = client.app
    assert isinstance(app, FastAPI)

    @app.get("/_unexpected_boom")
    async def unexpected_boom() -> None:
        raise RuntimeError("super-secret-internal-crash")

    # When
    response = client.get("/_unexpected_boom")

    # Then
    _assert_error_contract(response, 500, secret="super-secret-internal-crash")


def test_openapi_schema_documents_all_routes_and_error_statuses(client: TestClient) -> None:
    """Verify code-first OpenAPI docs expose status codes for all API endpoints."""
    # When
    response = client.get("/openapi.json")

    # Then
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert set(paths["/ingest"]["post"]["responses"]) >= {"201", "413", "422", "503"}
    assert set(paths["/ask"]["post"]["responses"]) >= {"200", "413", "422", "502", "503"}
    assert set(paths["/ask/stream"]["post"]["responses"]) >= {"200", "413", "422"}
    assert "200" in paths["/health"]["get"]["responses"]
