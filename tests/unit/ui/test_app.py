# pyright: reportPrivateUsage=false
"""Unit tests for the Streamlit UI module using a lightweight Streamlit stub."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_rag_copilot.ui import app
from agentic_rag_copilot.ui._client import ApiClientError, IngestResult, StreamEvent


class _FakeContext:
    """No-op context manager used for ``st.sidebar``, ``st.form``, and ``st.spinner``."""

    def __enter__(self) -> "_FakeContext":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeStatus(_FakeContext):
    """Captures status writes and state transitions from ``st.status``."""

    def __init__(self, label: str) -> None:
        self.writes: list[str] = []
        self.updates: list[tuple[str | None, str | None]] = [(label, None)]

    def write(self, text: str) -> None:
        self.writes.append(text)

    def update(self, *, label: str | None = None, state: str | None = None) -> None:
        self.updates.append((label, state))


class _FakeUploadedFile:
    """Minimal stand-in for Streamlit's ``UploadedFile``."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _FakeStreamlit:
    """In-memory stub for the subset of Streamlit calls used by ``ui/app.py``."""

    def __init__(
        self,
        *,
        uploaded: Any = None,
        upload_clicked: bool = False,
        text_inputs: list[str] | None = None,
        source_type: str = "html",
        form_submitted: bool = False,
        top_k: int = 5,
    ) -> None:
        self.sidebar = _FakeContext()
        self.session_state: dict[str, Any] = {}
        self._uploaded = uploaded
        self._upload_clicked = upload_clicked
        self._text_inputs = iter(text_inputs or [""])
        self._source_type = source_type
        self._form_submitted = form_submitted
        self._top_k = top_k

        self.page_config: dict[str, Any] = {}
        self.titles: list[str] = []
        self.successes: list[str] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.captions: list[str] = []
        self.markdowns: list[str] = []
        self.streamed_text: str = ""
        self.last_status: _FakeStatus | None = None

    def set_page_config(self, **kwargs: Any) -> None:
        self.page_config = kwargs

    def title(self, text: str) -> None:
        self.titles.append(text)

    def header(self, _text: str) -> None:
        return None

    def subheader(self, _text: str) -> None:
        return None

    def divider(self) -> None:
        return None

    def file_uploader(self, _label: str, **_kwargs: Any) -> Any:
        return self._uploaded

    def button(self, _label: str, **_kwargs: Any) -> bool:
        return self._upload_clicked

    def spinner(self, _text: str) -> _FakeContext:
        return _FakeContext()

    def form(self, _key: str) -> _FakeContext:
        return _FakeContext()

    def text_input(self, _label: str, **_kwargs: Any) -> str:
        return next(self._text_inputs, "")

    def selectbox(self, _label: str, _options: list[str], **_kwargs: Any) -> str:
        return self._source_type

    def slider(self, _label: str, **_kwargs: Any) -> int:
        return self._top_k

    def form_submit_button(self, _label: str) -> bool:
        return self._form_submitted

    def status(self, label: str, **_kwargs: Any) -> _FakeStatus:
        self.last_status = _FakeStatus(label)
        return self.last_status

    def write_stream(self, chunks: Iterable[str]) -> str:
        self.streamed_text = "".join(chunks)
        return self.streamed_text

    def success(self, text: str) -> None:
        self.successes.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def caption(self, text: str) -> None:
        self.captions.append(text)

    def markdown(self, text: str) -> None:
        self.markdowns.append(text)


class _FakeApiClient:
    """In-memory stand-in for ``ApiClient``."""

    def __init__(
        self,
        *,
        ingest_result: IngestResult | None = None,
        ingest_error: ApiClientError | None = None,
        events: list[StreamEvent] | None = None,
        stream_error: ApiClientError | None = None,
    ) -> None:
        self._ingest_result = ingest_result or IngestResult(
            document_id="doc-1234567890abcdef", chunks_created=4
        )
        self._ingest_error = ingest_error
        self._events = events or []
        self._stream_error = stream_error
        self.file_calls: list[tuple[str, bytes]] = []
        self.url_calls: list[tuple[str, str]] = []
        self.ask_calls: list[tuple[str, int]] = []

    def ingest_file(
        self, filename: str, content: bytes, content_type: str = "application/pdf"
    ) -> IngestResult:
        self.file_calls.append((filename, content))
        if self._ingest_error is not None:
            raise self._ingest_error
        return self._ingest_result

    def ingest_url(self, source_uri: str, source_type: str) -> IngestResult:
        self.url_calls.append((source_uri, source_type))
        if self._ingest_error is not None:
            raise self._ingest_error
        return self._ingest_result

    def ask_stream(self, query: str, top_k: int = 5) -> Iterator[StreamEvent]:
        self.ask_calls.append((query, top_k))
        if self._stream_error is not None:
            raise self._stream_error
        yield from self._events


def test_step_label_formats_retrieve_rewrite_and_generic_steps() -> None:
    # Given
    retrieve_event = StreamEvent(
        type="retrieve",
        iteration=1,
        payload={"query": "What is RAG?", "retrieved_count": 5, "total_chunks": 10},
    )
    rewrite_event = StreamEvent(type="rewrite", iteration=1, payload={"query": "RAG architecture"})
    grade_event = StreamEvent(type="grade", iteration=1, payload={})
    unknown_event = StreamEvent(type="custom", iteration=1, payload={})

    # When / Then
    assert app._step_label(retrieve_event) == "Retrieving… (What is RAG?) — 5 retrieved, 10 total"
    assert app._step_label(rewrite_event) == "Rewriting query… (RAG architecture)"
    assert app._step_label(grade_event) == "Grading context…"
    assert app._step_label(unknown_event) == "Custom…"


def test_format_source_label_keeps_urls_and_strips_local_paths() -> None:
    # Given / When / Then
    assert app._format_source_label("https://arxiv.org/pdf/2005.11401") == (
        "https://arxiv.org/pdf/2005.11401"
    )
    assert app._format_source_label(str(Path("/tmp/rag-copilot-uploads/abc/paper.pdf"))) == (
        "paper.pdf"
    )


def test_chunk_text_yields_space_preserving_words() -> None:
    # When / Then
    assert list(app._chunk_text("RAG uses DPR")) == ["RAG ", "uses ", "DPR "]


def test_render_sidebar_uploads_pdf_and_ingests_url_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit(
        uploaded=_FakeUploadedFile("paper.pdf", b"%PDF-1.4"),
        upload_clicked=True,
        text_inputs=["https://example.com/rag"],
        source_type="html",
        form_submitted=True,
    )
    client = _FakeApiClient()
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_sidebar(client)  # type: ignore[arg-type]

    # Then
    assert client.file_calls == [("paper.pdf", b"%PDF-1.4")]
    assert client.url_calls == [("https://example.com/rag", "html")]
    assert len(fake_st.successes) == 2
    assert "4 chunks" in fake_st.successes[0]


def test_render_sidebar_surfaces_api_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    fake_st = _FakeStreamlit(
        uploaded=_FakeUploadedFile("paper.pdf", b"%PDF-1.4"),
        upload_clicked=True,
        text_inputs=["https://example.com/rag"],
        form_submitted=True,
    )
    client = _FakeApiClient(ingest_error=ApiClientError("Server unavailable", status_code=503))
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_sidebar(client)  # type: ignore[arg-type]

    # Then
    assert len(fake_st.errors) == 2
    assert all("Server unavailable" in msg for msg in fake_st.errors)


def test_render_query_area_skips_unsubmitted_and_warns_on_blank_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    client = _FakeApiClient()
    unsubmitted_st = _FakeStreamlit(form_submitted=False)
    monkeypatch.setattr(app, "st", unsubmitted_st)

    # When
    app._render_query_area(client)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == []

    # Given
    blank_st = _FakeStreamlit(text_inputs=["   "], form_submitted=True)
    monkeypatch.setattr(app, "st", blank_st)

    # When
    app._render_query_area(client)  # type: ignore[arg-type]

    # Then
    assert blank_st.warnings == ["Please enter a question."]
    assert client.ask_calls == []


def test_render_query_area_streams_steps_answer_and_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    events = [
        StreamEvent(
            type="retrieve",
            iteration=1,
            payload={"query": "What is RAG?", "retrieved_count": 5, "total_chunks": 5},
        ),
        StreamEvent(type="grade", iteration=1, payload={}),
        StreamEvent(
            type="answer",
            iteration=1,
            payload={
                "answer": "RAG combines retrieval and generation [1].",
                "iterations_taken": 1,
                "citations": [
                    {
                        "source_uri": "/tmp/uploads/2005.11401.pdf",
                        "quote": "Retrieval-Augmented Generation",
                    }
                ],
            },
        ),
    ]
    fake_st = _FakeStreamlit(text_inputs=["What is RAG?"], form_submitted=True, top_k=6)
    client = _FakeApiClient(events=events)
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_query_area(client)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == [("What is RAG?", 6)]
    assert fake_st.last_status is not None
    assert "Retrieving… (What is RAG?) — 5 retrieved, 5 total" in fake_st.last_status.writes
    assert ("Completed in 1 pass(es)", "complete") in fake_st.last_status.updates
    assert fake_st.streamed_text.strip() == "RAG combines retrieval and generation [1]."
    assert fake_st.markdowns == ["**[1]** `2005.11401.pdf`  \n> Retrieval-Augmented Generation"]


def test_render_query_area_handles_empty_citations_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given — answer without citations
    no_cit_st = _FakeStreamlit(text_inputs=["Q"], form_submitted=True)
    no_cit_client = _FakeApiClient(
        events=[
            StreamEvent(
                type="answer",
                iteration=1,
                payload={"answer": "No info.", "iterations_taken": 1, "citations": []},
            )
        ]
    )
    monkeypatch.setattr(app, "st", no_cit_st)

    # When
    app._render_query_area(no_cit_client)  # type: ignore[arg-type]

    # Then
    assert no_cit_st.captions == ["No citations returned."]

    # Given — mid-stream error event
    err_st = _FakeStreamlit(text_inputs=["Q"], form_submitted=True)
    err_client = _FakeApiClient(
        events=[StreamEvent(type="error", iteration=1, payload={"detail": "Loop failed."})]
    )
    monkeypatch.setattr(app, "st", err_st)

    # When
    app._render_query_area(err_client)  # type: ignore[arg-type]

    # Then
    assert err_st.errors == ["Loop failed. Please try again."]

    # Given — ApiClientError raised while connecting
    conn_st = _FakeStreamlit(text_inputs=["Q"], form_submitted=True)
    conn_client = _FakeApiClient(stream_error=ApiClientError("Connection refused"))
    monkeypatch.setattr(app, "st", conn_st)

    # When
    app._render_query_area(conn_client)  # type: ignore[arg-type]

    # Then
    assert conn_st.errors == ["Connection refused Please try again."]

    # Given — stream closes without answer event
    empty_st = _FakeStreamlit(text_inputs=["Q"], form_submitted=True)
    monkeypatch.setattr(app, "st", empty_st)

    # When
    app._render_query_area(_FakeApiClient(events=[]))  # type: ignore[arg-type]

    # Then
    assert empty_st.streamed_text == ""


def test_main_configures_page_and_renders_interface(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    fake_st = _FakeStreamlit(form_submitted=False)
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "ApiClient", lambda: _FakeApiClient())

    # When
    app.main()

    # Then
    assert fake_st.page_config["page_title"] == "Agentic RAG Research Copilot"
    assert fake_st.titles == ["Agentic RAG Research Copilot"]


def test_render_previous_answer_redisplays_stored_answer_and_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit()
    fake_st.session_state["last_answer"] = {
        "answer": "RAG uses DPR.",
        "citations": [{"source_uri": "paper.pdf", "quote": "DPR bi-encoder"}],
    }
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_previous_answer()  # pyright: ignore[reportPrivateUsage]

    # Then
    assert fake_st.markdowns[0] == "RAG uses DPR."
    assert any("DPR bi-encoder" in markdown for markdown in fake_st.markdowns)


def test_render_previous_answer_is_silent_without_stored_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_previous_answer()  # pyright: ignore[reportPrivateUsage]

    # Then
    assert fake_st.markdowns == []
