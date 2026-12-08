"""HTTP-only API client and pure SSE parser for the Streamlit UI."""

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Final, cast

import httpx

from agentic_rag_copilot.logging import get_logger

_logger = get_logger(__name__)

_DEFAULT_API_URL: Final[str] = "http://localhost:8000"
_DEFAULT_TIMEOUT_SECONDS: Final[float] = 120.0
_API_URL_ENV: Final[str] = "RAG_API_URL"


def _empty_payload() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class StreamEvent:
    """Single parsed Server-Sent Event emitted by ``POST /ask/stream``."""

    type: str
    iteration: int
    payload: dict[str, Any] = field(default_factory=_empty_payload)


@dataclass(frozen=True)
class IngestResult:
    """Response returned by ``POST /ingest``."""

    document_id: str
    chunks_created: int


@dataclass(frozen=True)
class DocumentSummary:
    """One ingested document returned by ``GET /documents``."""

    document_id: str
    source_uri: str
    chunk_count: int
    enabled: bool


class ApiClientError(RuntimeError):
    """User-facing error raised when an API request or stream fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        """Initialize the client error with an optional HTTP status code.

        Args:
            message: Human-readable error message.
            status_code: HTTP status code when the server returned a non-2xx response.
        """
        super().__init__(message)
        self.status_code = status_code


def parse_sse_lines(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """Parse raw SSE text lines into ``StreamEvent`` objects until ``event: done``.

    Supports multi-line ``data:`` fields, ignores ``:`` comment lines, and stops iteration cleanly
    when a ``done`` frame is encountered.

    Args:
        lines: Iterable of text lines from an ``text/event-stream`` response.

    Yields:
        Parsed ``StreamEvent`` instances.

    Raises:
        ApiClientError: If an SSE frame contains malformed JSON or invalid payload fields.
    """
    event_type: str | None = None
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if event_type == "done":
                return
            if data_lines or event_type is not None:
                yield _decode_sse_frame(event_type, data_lines)
                event_type = None
                data_lines = []
            continue

        if line.startswith(":"):
            continue

        field_name, _, field_value = line.partition(":")
        value = field_value[1:] if field_value.startswith(" ") else field_value
        if field_name == "event":
            event_type = value
        elif field_name == "data":
            data_lines.append(value)

    if event_type == "done":
        return
    if data_lines:
        yield _decode_sse_frame(event_type, data_lines)


def _decode_sse_frame(event_type: str | None, data_lines: list[str]) -> StreamEvent:
    """Decode one buffered SSE frame into a ``StreamEvent``.

    Args:
        event_type: Value of the frame's ``event:`` header, if present.
        data_lines: Collected ``data:`` lines for the frame.

    Returns:
        Decoded ``StreamEvent``.

    Raises:
        ApiClientError: If the frame's JSON payload cannot be parsed.
    """
    raw_data = "\n".join(data_lines) if data_lines else "{}"
    try:
        decoded: object = json.loads(raw_data)
    except json.JSONDecodeError as exc:
        raise ApiClientError("Received invalid event payload from the API server.") from exc

    if not isinstance(decoded, dict):
        raise ApiClientError("Received unexpected event payload shape from the API server.")

    decoded_map = cast("dict[str, Any]", decoded)
    raw_type: Any = decoded_map.get("type")
    resolved_type = raw_type if isinstance(raw_type, str) else (event_type or "message")
    raw_iteration: Any = decoded_map.get("iteration", 0)
    resolved_iteration = raw_iteration if isinstance(raw_iteration, int) else 0
    raw_payload: Any = decoded_map.get("payload", {})
    resolved_payload: dict[str, Any] = (
        cast("dict[str, Any]", raw_payload) if isinstance(raw_payload, dict) else {}
    )

    return StreamEvent(
        type=resolved_type,
        iteration=resolved_iteration,
        payload=resolved_payload,
    )


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a clean ``detail`` string from a non-2xx API response.

    Args:
        response: HTTP error response.

    Returns:
        Human-readable detail string.
    """
    try:
        body: object = response.json()
    except ValueError:
        return f"API request failed with HTTP {response.status_code}."

    if isinstance(body, dict):
        detail: Any = cast("dict[str, Any]", body).get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail
    return f"API request failed with HTTP {response.status_code}."


class ApiClient:
    """Synchronous HTTP client talking to the FastAPI backend for the Streamlit UI."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize the API client.

        Args:
            base_url: API root URL. Defaults to ``RAG_API_URL`` or ``http://localhost:8000``.
            timeout: Request and streaming timeout in seconds.
            transport: Optional custom ``httpx`` transport (used in unit tests).
        """
        resolved_url = (
            base_url if base_url is not None else os.getenv(_API_URL_ENV, _DEFAULT_API_URL)
        )
        self._base_url = resolved_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport

    def ingest_url(self, source_uri: str, source_type: str) -> IngestResult:
        """Submit a URL source to ``POST /ingest``.

        Args:
            source_uri: URL of the PDF or HTML document.
            source_type: Document type (``"pdf"`` or ``"html"``).

        Returns:
            ``IngestResult`` with the stored document ID and created chunk count.

        Raises:
            ApiClientError: On HTTP error status or connection failure.
        """
        return self._post_ingest(json_body={"source_uri": source_uri, "source_type": source_type})

    def ingest_file(
        self,
        filename: str,
        content: bytes,
        content_type: str = "application/pdf",
    ) -> IngestResult:
        """Upload a local PDF or HTML file to ``POST /ingest``.

        Args:
            filename: Original filename used for source-type detection.
            content: Raw file bytes.
            content_type: MIME type for the multipart upload.

        Returns:
            ``IngestResult`` with the stored document ID and created chunk count.

        Raises:
            ApiClientError: On HTTP error status or connection failure.
        """
        return self._post_ingest(files={"file": (filename, content, content_type)})

    def list_documents(self) -> list[DocumentSummary]:
        """Fetch the ingested documents from ``GET /documents``.

        Returns:
            One ``DocumentSummary`` per ingested document.

        Raises:
            ApiClientError: On HTTP error status or connection failure.
        """
        response = self._request("GET", "/documents")
        rows: list[dict[str, Any]] = response.json()
        return [
            DocumentSummary(
                document_id=str(row["document_id"]),
                source_uri=str(row["source_uri"]),
                chunk_count=int(row["chunk_count"]),
                enabled=bool(row["enabled"]),
            )
            for row in rows
        ]

    def set_document_enabled(self, document_id: str, enabled: bool) -> None:
        """Include or exclude a document from retrieval via ``PATCH /documents/{id}``.

        Args:
            document_id: Identifier of the document to update.
            enabled: ``True`` to include the document in retrieval, ``False`` to exclude it.

        Raises:
            ApiClientError: On HTTP error status or connection failure.
        """
        self._request("PATCH", f"/documents/{document_id}", json={"enabled": enabled})

    def delete_document(self, document_id: str) -> None:
        """Permanently delete a document via ``DELETE /documents/{id}``.

        Args:
            document_id: Identifier of the document to delete.

        Raises:
            ApiClientError: On HTTP error status or connection failure.
        """
        self._request("DELETE", f"/documents/{document_id}")

    def ask_stream(self, query: str, top_k: int = 5) -> Iterator[StreamEvent]:
        """Stream progress and answer events from ``POST /ask/stream``.

        Args:
            query: User question.
            top_k: Maximum chunks per retrieval pass.

        Yields:
            Parsed ``StreamEvent`` objects until ``done``.

        Raises:
            ApiClientError: If the server returns a non-2xx status or the stream fails.
        """
        try:
            with (
                self._build_client() as client,
                client.stream("POST", "/ask/stream", json={"query": query, "top_k": top_k}) as resp,
            ):
                if not resp.is_success:
                    resp.read()
                    raise ApiClientError(
                        _extract_error_detail(resp),
                        status_code=resp.status_code,
                    )
                yield from parse_sse_lines(resp.iter_lines())
        except httpx.HTTPError as exc:
            _logger.warning(f"POST /ask/stream failed: {exc}")
            raise ApiClientError("Could not reach the API server during streaming.") from exc

    def _request(
        self, method: str, path: str, *, json: dict[str, Any] | None = None
    ) -> httpx.Response:
        """Send a request and raise ``ApiClientError`` on network or HTTP failure.

        Args:
            method: HTTP method.
            path: Path relative to the API root.
            json: Optional JSON body.

        Returns:
            The successful response.

        Raises:
            ApiClientError: On network errors or non-2xx HTTP status codes.
        """
        try:
            with self._build_client() as client:
                response = client.request(method, path, json=json)
        except httpx.HTTPError as exc:
            _logger.warning(f"{method} {path} failed: {exc}")
            raise ApiClientError("Could not reach the API server.") from exc

        if not response.is_success:
            raise ApiClientError(_extract_error_detail(response), status_code=response.status_code)
        return response

    def _post_ingest(
        self,
        *,
        json_body: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> IngestResult:
        """Send an ingestion request to ``POST /ingest`` and parse the response.

        Args:
            json_body: Optional JSON body for URI ingestion.
            files: Optional multipart files dictionary for file upload.

        Returns:
            Parsed ``IngestResult``.

        Raises:
            ApiClientError: On network errors or non-2xx HTTP status codes.
        """
        try:
            with self._build_client() as client:
                response = client.post("/ingest", json=json_body, files=files)
        except httpx.HTTPError as exc:
            _logger.warning(f"POST /ingest failed: {exc}")
            raise ApiClientError("Could not reach the API server.") from exc

        if not response.is_success:
            raise ApiClientError(
                _extract_error_detail(response),
                status_code=response.status_code,
            )

        data: dict[str, Any] = response.json()
        return IngestResult(
            document_id=str(data["document_id"]),
            chunks_created=int(data["chunks_created"]),
        )

    def _build_client(self) -> httpx.Client:
        """Create a configured synchronous ``httpx.Client`` instance.

        Returns:
            Configured ``httpx.Client``.
        """
        if self._transport is not None:
            return httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            )
        return httpx.Client(base_url=self._base_url, timeout=self._timeout)
