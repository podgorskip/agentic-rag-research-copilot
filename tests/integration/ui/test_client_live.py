"""Live streaming integration test for ``ApiClient`` against a real ``uvicorn`` server."""

import asyncio
import socket
import threading
import time
from collections.abc import Iterator
from typing import Final, TypeVar

import httpx
import pytest
import uvicorn
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from agentic_rag_copilot.adapters.retrieval import FastEmbedReranker
from agentic_rag_copilot.agent import AgentSettings
from agentic_rag_copilot.api import APISettings, create_app
from agentic_rag_copilot.ingestion import IngestionSettings
from agentic_rag_copilot.ui import ApiClient
from tests.integration.conftest import SAMPLE_PAPER_PATH
from tests.mocks.agent import ScriptedLoopLLM
from tests.mocks.ingestion import MockEmbedder

_COLLECTION: Final[str] = "integration_ui_live"
_STAGE_DELAY_SECONDS: Final[float] = 0.15
_T = TypeVar("_T", bound=BaseModel)


class _SlowScriptedLoopLLM(ScriptedLoopLLM):
    """Delayed ``ScriptedLoopLLM`` so live SSE events arrive at distinct timestamps."""

    async def generate_structured(
        self, prompt: str, response_model: type[_T], system_prompt: str | None = None
    ) -> _T:
        await asyncio.sleep(_STAGE_DELAY_SECONDS)
        return await super().generate_structured(prompt, response_model, system_prompt)


def _free_port() -> int:
    """Bind an ephemeral localhost socket and return the allocated port number.

    Returns:
        Unused TCP port on ``127.0.0.1``.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_ready(base_url: str, timeout_seconds: float = 10.0) -> None:
    """Poll ``GET /openapi.json`` until the live ``uvicorn`` server responds 200.

    Polls ``/openapi.json`` rather than ``/health`` because ``/health`` probes external
    Qdrant/Ollama URLs with a multi-second timeout.

    Args:
        base_url: Live API base URL.
        timeout_seconds: Maximum wait duration before failing.

    Raises:
        TimeoutError: If the server does not become ready within ``timeout_seconds``.
    """
    deadline = time.perf_counter() + timeout_seconds
    while time.perf_counter() < deadline:
        try:
            response = httpx.get(f"{base_url}/openapi.json", timeout=1.0)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError(f"Live uvicorn server did not become ready at {base_url}")


@pytest.fixture(scope="session")
def live_api_url(shared_reranker: FastEmbedReranker) -> Iterator[str]:
    """Start a real ``uvicorn`` server for the test session and yield its base URL.

    Args:
        shared_reranker: Session-scoped cross-encoder reranker.

    Yields:
        Root HTTP URL of the running ``uvicorn`` server.
    """
    qdrant = AsyncQdrantClient(":memory:")
    app = create_app(
        APISettings(max_upload_bytes=10 * 1024 * 1024),
        IngestionSettings(qdrant_collection=_COLLECTION),
        AgentSettings(max_loop_count=3),
        qdrant_client=qdrant,
        embedder=MockEmbedder(),
        llm=_SlowScriptedLoopLLM(grade_verdicts=[True]),
        reranker=shared_reranker,
    )
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        _wait_for_ready(base_url)
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        asyncio.run(qdrant.close())


def test_api_client_receives_streamed_events_incrementally_from_live_uvicorn(
    live_api_url: str,
) -> None:
    """Verify ``ApiClient.ask_stream`` receives SSE events incrementally rather than buffered."""
    # Given
    client = ApiClient(live_api_url)
    ingest_result = client.ingest_file(
        SAMPLE_PAPER_PATH.name,
        SAMPLE_PAPER_PATH.read_bytes(),
    )
    assert ingest_result.chunks_created > 0

    # When
    observed: list[tuple[str, float]] = []
    for event in client.ask_stream("What does this paper study?", top_k=3):
        observed.append((event.type, time.perf_counter()))

    # Then
    assert [name for name, _ in observed] == ["retrieve", "grade", "generate", "answer"]
    elapsed = observed[-1][1] - observed[0][1]
    assert elapsed >= 0.12
