"""End-to-end API tests driving ``POST /ingest`` -> ``POST /ask/stream`` through ``TestClient``.

Includes deterministic CI cases backed by ``ScriptedLoopLLM`` + ``MockEmbedder`` + in-memory
Qdrant, plus one ``@pytest.mark.ollama`` case running the same flow against a live local Ollama
instance (skipped automatically when Ollama is unreachable).
"""

import asyncio
import json
from pathlib import Path
from typing import Final

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from agentic_rag_copilot.adapters.retrieval import FastEmbedReranker
from agentic_rag_copilot.agent import AgentSettings
from agentic_rag_copilot.api import APISettings, create_app
from agentic_rag_copilot.domain.models import AskResponse
from agentic_rag_copilot.ingestion import IngestionSettings
from tests.integration.conftest import SAMPLE_PAPER_PATH, stored_chunk_ids
from tests.mocks.agent import ScriptedLoopLLM
from tests.mocks.ingestion import MockEmbedder

_COLLECTION: Final[str] = "e2e_api_flow"
_UPLOAD_LIMIT: Final[int] = 10 * 1024 * 1024
_AGENT_SETTINGS: Final[AgentSettings] = AgentSettings()


def _ollama_is_reachable() -> bool:
    """Check whether the configured Ollama server responds on ``/api/tags``.

    Returns:
        ``True`` if Ollama responds with a 2xx status, ``False`` otherwise.
    """
    try:
        httpx.get(f"{_AGENT_SETTINGS.ollama_url}/api/tags", timeout=2.0).raise_for_status()
    except httpx.HTTPError:
        return False
    return True


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    """Parse SSE text into ``(event_name, json_data)`` tuples.

    Args:
        body: Raw ``text/event-stream`` response body.

    Returns:
        Ordered list of ``(event_name, payload_dict)`` tuples.
    """
    frames: list[tuple[str, dict[str, object]]] = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame.strip():
            continue
        lines = raw_frame.splitlines()
        event_name = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        frames.append((event_name, data))
    return frames


def _upload_sample_paper(client: TestClient) -> str:
    """Upload ``e2e/data/paper-01.pdf`` via ``POST /ingest`` and return its ``document_id``.

    Args:
        client: Active FastAPI ``TestClient``.

    Returns:
        Ingested document ID.
    """
    response = client.post(
        "/ingest",
        files={"file": (SAMPLE_PAPER_PATH.name, SAMPLE_PAPER_PATH.read_bytes(), "application/pdf")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["chunks_created"] > 0
    return str(body["document_id"])


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep a developer's own ``config/.env`` from influencing deterministic tests.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary working directory.
    """
    monkeypatch.chdir(tmp_path)


def test_e2e_ingest_then_ask_stream_single_hop_grounded_in_qdrant(
    shared_reranker: FastEmbedReranker,
) -> None:
    """Verify full ``/ingest`` -> ``/ask/stream`` flow emits ordered events and Qdrant citations."""
    # Given
    qdrant = AsyncQdrantClient(":memory:")
    app = create_app(
        APISettings(max_upload_bytes=_UPLOAD_LIMIT),
        IngestionSettings(qdrant_collection=_COLLECTION),
        AgentSettings(max_loop_count=3),
        qdrant_client=qdrant,
        embedder=MockEmbedder(),
        llm=ScriptedLoopLLM(grade_verdicts=[True]),
        reranker=shared_reranker,
    )

    try:
        # When
        with TestClient(app) as client:
            document_id = _upload_sample_paper(client)
            response = client.post(
                "/ask/stream",
                json={"query": "What does this paper study?", "top_k": 3},
            )

        # Then
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"
        frames = _parse_sse(response.text)
        assert [name for name, _ in frames] == ["retrieve", "grade", "generate", "answer", "done"]
        assert frames[-1] == ("done", {})
        answer = AskResponse.model_validate(frames[3][1]["payload"])
        assert answer.iterations_taken == 1
        stored_ids = asyncio.run(stored_chunk_ids(qdrant, _COLLECTION))
        assert answer.citations
        for citation in answer.citations:
            assert citation.chunk_id in stored_ids
            assert citation.document_id == document_id
    finally:
        asyncio.run(qdrant.close())


def test_e2e_ingest_then_ask_stream_multi_hop_rewrite(
    shared_reranker: FastEmbedReranker,
) -> None:
    """Verify full ``/ingest`` -> ``/ask/stream`` multi-hop rewrite flow and grounded citations."""
    # Given
    qdrant = AsyncQdrantClient(":memory:")
    app = create_app(
        APISettings(max_upload_bytes=_UPLOAD_LIMIT),
        IngestionSettings(qdrant_collection=_COLLECTION),
        AgentSettings(max_loop_count=3),
        qdrant_client=qdrant,
        embedder=MockEmbedder(),
        llm=ScriptedLoopLLM(grade_verdicts=[False, True]),
        reranker=shared_reranker,
    )

    try:
        # When
        with TestClient(app) as client:
            _upload_sample_paper(client)
            response = client.post(
                "/ask/stream",
                json={"query": "Explain the architecture in detail", "top_k": 3},
            )

        # Then
        assert response.status_code == 200
        frames = _parse_sse(response.text)
        assert [name for name, _ in frames] == [
            "retrieve",
            "grade",
            "rewrite",
            "retrieve",
            "grade",
            "generate",
            "answer",
            "done",
        ]
        assert frames[-1] == ("done", {})
        answer_payload = frames[-2][1]["payload"]
        assert isinstance(answer_payload, dict)
        assert answer_payload["iterations_taken"] == 2
        stored_ids = asyncio.run(stored_chunk_ids(qdrant, _COLLECTION))
        assert answer_payload["citations"][0]["chunk_id"] in stored_ids
    finally:
        asyncio.run(qdrant.close())


@pytest.mark.ollama
@pytest.mark.skipif(
    not _ollama_is_reachable(),
    reason=f"Ollama is not reachable at {_AGENT_SETTINGS.ollama_url}; start it to run this test",
)
def test_e2e_ingest_then_ask_stream_with_real_ollama(
    shared_reranker: FastEmbedReranker,
) -> None:
    """Verify ``POST /ingest`` -> ``POST /ask/stream`` end-to-end against a live Ollama server."""
    # Given
    qdrant = AsyncQdrantClient(":memory:")
    app = create_app(
        APISettings(max_upload_bytes=_UPLOAD_LIMIT),
        IngestionSettings(qdrant_collection=_COLLECTION),
        _AGENT_SETTINGS,
        qdrant_client=qdrant,
        reranker=shared_reranker,
    )

    try:
        # When
        with TestClient(app) as client:
            document_id = _upload_sample_paper(client)
            response = client.post(
                "/ask/stream",
                json={"query": "What is the main topic of this paper?", "top_k": 3},
            )

        # Then
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse(response.text)
        event_names = [name for name, _ in frames]
        assert event_names[0] == "retrieve"
        assert "error" not in event_names
        assert event_names[-2:] == ["answer", "done"]
        answer = AskResponse.model_validate(frames[-2][1]["payload"])
        assert answer.answer.strip() != ""
        stored_ids = asyncio.run(stored_chunk_ids(qdrant, _COLLECTION))
        for citation in answer.citations:
            assert citation.chunk_id in stored_ids
            assert citation.document_id == document_id
    finally:
        asyncio.run(qdrant.close())
