"""Unit tests for the HTTP-only UI ``ApiClient``, SSE parser, and isolation boundary."""

import ast
import json
from pathlib import Path

import httpx
import pytest

from agentic_rag_copilot.ui import (
    ApiClient,
    ApiClientError,
    DocumentSummary,
    IngestResult,
    StreamEvent,
    parse_sse_lines,
)

_UI_DIR = Path(__file__).resolve().parents[3] / "src" / "agentic_rag_copilot" / "ui"


def test_parse_sse_lines_handles_multiline_data_comments_and_done_termination() -> None:
    """Verify SSE parser joins multi-line data, skips comments, and stops on ``done``."""
    # Given
    lines = [
        ": keep-alive comment\n",
        "\n",
        "event: retrieve\n",
        'data: {"type": "retrieve",\n',
        'data:  "iteration": 1, "payload": {"query": "What is RAG?"}}\n',
        "\n",
        "event: answer\n",
        'data: {"type": "answer", "iteration": 1, "payload": {"answer": "RAG uses retrieval."}}\n',
        "\n",
        "event: done\n",
        "data: {}\n",
        "\n",
        "event: retrieve\n",
        'data: {"type": "retrieve", "iteration": 2, "payload": {}}\n',
        "\n",
    ]

    # When
    events = list(parse_sse_lines(lines))

    # Then
    assert events == [
        StreamEvent(type="retrieve", iteration=1, payload={"query": "What is RAG?"}),
        StreamEvent(type="answer", iteration=1, payload={"answer": "RAG uses retrieval."}),
    ]


def test_parse_sse_lines_forwards_mid_stream_error_event() -> None:
    """Verify SSE parser yields a mid-stream ``error`` event cleanly."""
    # Given
    lines = [
        "event: error\n",
        'data: {"type": "error", "iteration": 1, "payload": {"detail": "Service unavailable"}}\n',
        "\n",
    ]

    # When
    events = list(parse_sse_lines(lines))

    # Then
    assert events == [
        StreamEvent(type="error", iteration=1, payload={"detail": "Service unavailable"})
    ]


def test_api_client_ingest_url_and_file_send_expected_requests() -> None:
    """Verify ``ingest_url`` and ``ingest_file`` send the documented ``/ingest`` payloads."""
    # Given
    seen: list[tuple[str, bytes, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.url.path,
                request.content,
                request.headers.get("content-type", ""),
            )
        )
        return httpx.Response(201, json={"document_id": "doc-123", "chunks_created": 4})

    client = ApiClient("http://api.test/", transport=httpx.MockTransport(handler))

    # When
    url_result = client.ingest_url("https://example.org/guide", "html")
    file_result = client.ingest_file("paper.pdf", b"%PDF-1.4")

    # Then
    assert url_result == IngestResult(document_id="doc-123", chunks_created=4)
    assert file_result == IngestResult(document_id="doc-123", chunks_created=4)
    assert seen[0][0] == "/ingest"
    assert json.loads(seen[0][1]) == {
        "source_uri": "https://example.org/guide",
        "source_type": "html",
    }
    assert seen[1][0] == "/ingest"
    assert seen[1][2].startswith("multipart/form-data")
    assert b'name="file"' in seen[1][1]
    assert b'filename="paper.pdf"' in seen[1][1]


def test_api_client_ask_stream_sends_expected_body_and_yields_events() -> None:
    """Verify ``ask_stream`` posts ``{"query", "top_k"}`` and streams parsed events."""
    # Given
    seen_bodies: list[dict[str, object]] = []
    sse_body = (
        b'event: retrieve\ndata: {"type":"retrieve","iteration":1,"payload":{"query":"q"}}\n\n'
        b'event: answer\ndata: {"type":"answer","iteration":1,"payload":{"answer":"ok"}}\n\n'
        b"event: done\ndata: {}\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/ask/stream"
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))

    # When
    events = list(client.ask_stream("What is RAG?", top_k=6))

    # Then
    assert seen_bodies == [{"query": "What is RAG?", "top_k": 6}]
    assert [event.type for event in events] == ["retrieve", "answer"]


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [(422, "Invalid request"), (503, "Backing service unavailable")],
)
def test_api_client_maps_http_errors_to_api_client_error(status_code: int, detail: str) -> None:
    """Verify 422 and 503 error payloads surface via ``ApiClientError`` with their detail."""

    # Given
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": detail})

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))

    # When / Then
    with pytest.raises(ApiClientError, match=detail) as ingest_exc:
        client.ingest_url("https://example.org", "html")
    assert ingest_exc.value.status_code == status_code

    with pytest.raises(ApiClientError, match=detail) as stream_exc:
        list(client.ask_stream("What is RAG?"))
    assert stream_exc.value.status_code == status_code


def test_api_client_maps_connection_error_to_api_client_error() -> None:
    """Verify ``httpx.ConnectError`` is wrapped in ``ApiClientError`` cleanly."""

    # Given
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))

    # When / Then
    with pytest.raises(ApiClientError, match="Could not reach the API server"):
        list(client.ask_stream("What is RAG?"))


def test_ui_package_does_not_import_domain_or_agent() -> None:
    """Verify UI modules talk over HTTP only and never import internal backend packages."""
    # Given
    forbidden_prefixes = (
        "agentic_rag_copilot.domain",
        "agentic_rag_copilot.agent",
        "agentic_rag_copilot.ingestion",
        "agentic_rag_copilot.services",
        "agentic_rag_copilot.adapters",
    )
    ui_files = [_UI_DIR / "_client.py", _UI_DIR / "app.py"]

    # When
    imported_modules: list[str] = []
    for path in ui_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_modules.append(node.module)

    # Then
    violations = [
        mod
        for mod in imported_modules
        if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    ]
    assert violations == []


def test_api_client_lists_and_toggles_documents() -> None:
    """Verify ``list_documents`` parses rows and ``set_document_enabled`` PATCHes the toggle."""
    # Given
    seen: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "document_id": "d1",
                        "source_uri": "paper.pdf",
                        "chunk_count": 3,
                        "enabled": False,
                    }
                ],
            )
        return httpx.Response(204)

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))

    # When
    documents = client.list_documents()
    client.set_document_enabled("d1", True)

    # Then
    assert documents == [DocumentSummary("d1", "paper.pdf", 3, False)]
    assert seen[1][:2] == ("PATCH", "/documents/d1")
    assert json.loads(seen[1][2]) == {"enabled": True}


def test_api_client_document_calls_raise_on_http_and_network_errors() -> None:
    """Verify document calls surface API details and connection failures as ``ApiClientError``."""

    # Given
    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Document not found"})

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    # When / Then
    with pytest.raises(ApiClientError, match="Document not found") as http_error:
        ApiClient("http://api.test", transport=httpx.MockTransport(failing)).set_document_enabled(
            "x", False
        )
    assert http_error.value.status_code == 404
    with pytest.raises(ApiClientError, match="Could not reach"):
        ApiClient("http://api.test", transport=httpx.MockTransport(unreachable)).list_documents()


def test_api_client_delete_document_sends_delete_request() -> None:
    """Verify ``delete_document`` issues ``DELETE /documents/{id}``."""
    # Given
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(204)

    # When
    ApiClient("http://api.test", transport=httpx.MockTransport(handler)).delete_document("d1")

    # Then
    assert seen == [("DELETE", "/documents/d1")]
