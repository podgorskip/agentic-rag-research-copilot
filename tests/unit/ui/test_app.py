# pyright: reportPrivateUsage=false
"""Unit tests for the Streamlit UI module using a lightweight Streamlit stub."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from agentic_rag_copilot.ui import app
from agentic_rag_copilot.ui._client import (
    ApiClientError,
    DocumentSummary,
    IngestResult,
    StreamEvent,
)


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

    def update(
        self, *, label: str | None = None, state: str | None = None, expanded: bool | None = None
    ) -> None:
        self.updates.append((label, state))


class _FakeUploadedFile:
    """Minimal stand-in for Streamlit's ``UploadedFile``."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _Rerun(Exception):
    """Raised by ``_FakeStreamlit.rerun`` like Streamlit's script-rerun control flow."""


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
        chat_text: str | None = None,
        toggles: dict[str, bool] | None = None,
        clicked: set[str] | None = None,
    ) -> None:
        self.sidebar = _FakeContext()
        self.session_state: dict[str, Any] = {}
        self._uploaded = uploaded
        self._upload_clicked = upload_clicked
        self._text_inputs = iter(text_inputs or [""])
        self._source_type = source_type
        self._form_submitted = form_submitted
        self._top_k = top_k
        self._chat_text = chat_text
        self._toggles = toggles or {}
        self._clicked = clicked or set()
        self.warnings: list[str] = []
        self.toggle_keys: list[str] = []

        self.page_config: dict[str, Any] = {}
        self.successes: list[str] = []
        self.errors: list[str] = []
        self.captions: list[str] = []
        self.markdowns: list[str] = []
        self.buttons: list[str] = []
        self.roles: list[str] = []
        self.expanders: list[str] = []
        self.streamed_text: str = ""
        self.last_status: _FakeStatus | None = None

    def set_page_config(self, **kwargs: Any) -> None:
        self.page_config = kwargs

    def subheader(self, _text: str) -> None:
        return None

    def divider(self) -> None:
        return None

    def columns(self, spec: list[int], **_kwargs: Any) -> list[_FakeContext]:
        return [_FakeContext() for _ in spec]

    def popover(self, _label: str, **_kwargs: Any) -> _FakeContext:
        return _FakeContext()

    def container(self, **_kwargs: Any) -> _FakeContext:
        return _FakeContext()

    def toggle(self, _label: str, *, value: bool, key: str, **_kwargs: Any) -> bool:
        self.toggle_keys.append(key)
        return self._toggles.get(key, value)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def rerun(self) -> None:
        raise _Rerun

    def tabs(self, labels: list[str]) -> list[_FakeContext]:
        return [_FakeContext() for _ in labels]

    def expander(self, label: str, **_kwargs: Any) -> _FakeContext:
        self.expanders.append(label)
        return _FakeContext()

    def chat_message(self, role: str) -> _FakeContext:
        self.roles.append(role)
        return _FakeContext()

    def chat_input(self, _placeholder: str) -> str | None:
        return self._chat_text

    def file_uploader(self, _label: str, **_kwargs: Any) -> Any:
        return self._uploaded

    def button(self, label: str, **_kwargs: Any) -> bool:
        self.buttons.append(label)
        return label in self._clicked or self._upload_clicked

    def spinner(self, _text: str) -> _FakeContext:
        return _FakeContext()

    def form(self, _key: str, **_kwargs: Any) -> _FakeContext:
        return _FakeContext()

    def text_input(self, _label: str, **_kwargs: Any) -> str:
        return next(self._text_inputs, "")

    def selectbox(self, _label: str, _options: list[str], **_kwargs: Any) -> str:
        return self._source_type

    def slider(self, _label: str, **_kwargs: Any) -> int:
        return self._top_k

    def form_submit_button(self, _label: str, **_kwargs: Any) -> bool:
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

    def caption(self, text: str) -> None:
        self.captions.append(text)

    def markdown(self, text: str, **_kwargs: Any) -> None:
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
        documents: list[DocumentSummary] | None = None,
        documents_error: ApiClientError | None = None,
    ) -> None:
        self._documents = documents or []
        self._documents_error = documents_error
        self.toggle_calls: list[tuple[str, bool]] = []
        self.deleted: list[str] = []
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

    def list_documents(self) -> list[DocumentSummary]:
        if self._documents_error is not None:
            raise self._documents_error
        return self._documents

    def set_document_enabled(self, document_id: str, enabled: bool) -> None:
        self.toggle_calls.append((document_id, enabled))
        if self._ingest_error is not None:
            raise self._ingest_error

    def delete_document(self, document_id: str) -> None:
        self.deleted.append(document_id)
        if self._ingest_error is not None:
            raise self._ingest_error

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
    top_k = app._render_sidebar(client)  # type: ignore[arg-type]

    # Then
    assert client.file_calls == [("paper.pdf", b"%PDF-1.4")]
    assert client.url_calls == [("https://example.com/rag", "html")]
    assert len(fake_st.successes) == 2
    assert "4 chunks" in fake_st.successes[0]
    assert top_k == 5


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


def test_pass_label_and_meta_line_pluralise() -> None:
    # When / Then
    assert app._meta_line(1, 1) == "1 pass · 1 source"
    assert app._meta_line(3, 0) == "3 passes · 0 sources"
    assert app._meta_line(None, 2) == "2 sources"


def test_render_sidebar_clear_button_resets_history(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    fake_st = _FakeStreamlit(
        uploaded=_FakeUploadedFile("a.html", b"<p>"), upload_clicked=True, top_k=9
    )
    fake_st.session_state["messages"] = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(app, "st", fake_st)

    # When
    top_k = app._render_sidebar(_FakeApiClient())  # type: ignore[arg-type]

    # Then
    assert top_k == 9
    assert fake_st.session_state["messages"] == []


def test_render_chat_shows_welcome_when_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    client = _FakeApiClient()
    fake_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_chat(client, 5)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == []
    assert fake_st.buttons == list(app._SUGGESTIONS)
    assert fake_st.roles == []


def test_queue_query_stores_suggestion_and_chat_answers_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    answer = StreamEvent(
        type="answer",
        iteration=1,
        payload={"answer": "RAG is X.", "iterations_taken": 1, "citations": []},
    )
    client = _FakeApiClient(events=[answer])
    fake_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._queue_query("What is RAG?")
    app._render_chat(client, 4)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == [("What is RAG?", 4)]
    assert "queued_query" not in fake_st.session_state


def test_render_chat_blank_input_does_not_call_api(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    client = _FakeApiClient()
    fake_st = _FakeStreamlit(chat_text="   ")
    fake_st.session_state["messages"] = [{"role": "user", "content": "earlier"}]
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_chat(client, 5)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == []
    assert fake_st.roles == ["user"]


def test_render_chat_streams_steps_answer_and_citations(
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
                        "quote": "Retrieval-Augmented\nGeneration",
                    },
                    {"source_uri": "https://arxiv.org/abs/2005.11401", "quote": "Second"},
                ],
            },
        ),
    ]
    fake_st = _FakeStreamlit(chat_text="What is RAG?")
    client = _FakeApiClient(events=events)
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_chat(client, 6)  # type: ignore[arg-type]

    # Then
    assert client.ask_calls == [("What is RAG?", 6)]
    assert fake_st.last_status is not None
    assert "Retrieving… (What is RAG?) — 5 retrieved, 5 total" in fake_st.last_status.writes
    assert ("Done in 1 pass", "complete") in fake_st.last_status.updates
    assert fake_st.streamed_text.strip() == "RAG combines retrieval and generation [1]."
    assert fake_st.expanders == ["Sources (2)"]
    assert "1 pass · 2 sources" in fake_st.captions
    assert fake_st.markdowns[-2] == "**[1]** `2005.11401.pdf`\n\n> Retrieval-Augmented Generation"
    assert fake_st.markdowns[-1].startswith("**[2]** [https://arxiv.org/abs/2005.11401](")
    history = fake_st.session_state["messages"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["content"] == "RAG combines retrieval and generation [1]."


def test_render_chat_handles_empty_citations_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given — answer without citations
    no_cit_st = _FakeStreamlit(chat_text="Q")
    no_cit_client = _FakeApiClient(
        events=[
            StreamEvent(
                type="answer",
                iteration=1,
                payload={"answer": "No info.", "iterations_taken": 2, "citations": []},
            )
        ]
    )
    monkeypatch.setattr(app, "st", no_cit_st)

    # When
    app._render_chat(no_cit_client, 5)  # type: ignore[arg-type]

    # Then
    assert no_cit_st.captions == ["2 passes · 0 sources", "No citations returned."]

    # Given — mid-stream error event
    err_st = _FakeStreamlit(chat_text="Q")
    err_client = _FakeApiClient(
        events=[StreamEvent(type="error", iteration=1, payload={"detail": "Loop failed."})]
    )
    monkeypatch.setattr(app, "st", err_st)

    # When
    app._render_chat(err_client, 5)  # type: ignore[arg-type]

    # Then
    assert err_st.errors == ["Loop failed. Please try again."]
    assert err_st.session_state["messages"][-1]["error"] is True

    # Given — ApiClientError raised while connecting
    conn_st = _FakeStreamlit(chat_text="Q")
    monkeypatch.setattr(app, "st", conn_st)

    # When
    app._render_chat(_FakeApiClient(stream_error=ApiClientError("Connection refused")), 5)  # type: ignore[arg-type]

    # Then
    assert conn_st.errors == ["Connection refused Please try again."]

    # Given — stream closes without answer event
    empty_st = _FakeStreamlit(chat_text="Q")
    monkeypatch.setattr(app, "st", empty_st)

    # When
    app._render_chat(_FakeApiClient(events=[]), 5)  # type: ignore[arg-type]

    # Then
    assert empty_st.errors == ["The server closed the stream without an answer. Please try again."]


def test_render_chat_replays_stored_history_including_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit()
    fake_st.session_state["messages"] = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "content": "RAG uses DPR.",
            "iterations": 1,
            "citations": [{"source_uri": "paper.pdf", "quote": "DPR bi-encoder"}],
        },
        {"role": "assistant", "content": "Boom. Please try again.", "error": True},
    ]
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_chat(_FakeApiClient(), 5)  # type: ignore[arg-type]

    # Then
    assert fake_st.roles == ["user", "assistant", "assistant"]
    assert "RAG uses DPR." in fake_st.markdowns
    assert any("DPR bi-encoder" in markdown for markdown in fake_st.markdowns)
    assert fake_st.errors == ["Boom. Please try again."]


def test_main_configures_page_and_renders_interface(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    fake_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "ApiClient", lambda: _FakeApiClient())

    # When
    app.main()

    # Then
    assert fake_st.page_config["page_title"] == "Research Copilot"
    assert any("<style>" in markdown for markdown in fake_st.markdowns)
    assert fake_st.buttons[-len(app._SUGGESTIONS) :] == list(app._SUGGESTIONS)


_DOCS = [
    DocumentSummary("d1", "/tmp/uploads/paper.pdf", 4, True),
    DocumentSummary("d2", "https://example.com/rag", 2, False),
]


def test_render_documents_lists_each_document_with_state_in_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit()
    client = _FakeApiClient(documents=_DOCS)
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_documents(client)  # type: ignore[arg-type]

    # Then
    assert "**Documents** (2)" in fake_st.markdowns
    assert fake_st.toggle_keys == ["doc_d1_True", "doc_d2_False"]
    assert client.toggle_calls == []
    assert fake_st.warnings == []


def test_render_documents_toggle_change_updates_api_and_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit(toggles={"doc_d1_True": False})
    client = _FakeApiClient(documents=_DOCS)
    monkeypatch.setattr(app, "st", fake_st)

    # When / Then
    with pytest.raises(_Rerun):
        app._render_documents(client)  # type: ignore[arg-type]
    assert client.toggle_calls == [("d1", False)]


def test_render_documents_reports_toggle_failure_without_rerun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit(toggles={"doc_d1_True": False})
    client = _FakeApiClient(documents=_DOCS, ingest_error=ApiClientError("Server unavailable"))
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_documents(client)  # type: ignore[arg-type]

    # Then
    assert fake_st.errors == ["Server unavailable"]


def test_render_documents_handles_empty_all_disabled_and_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given / When — nothing ingested
    empty_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", empty_st)
    app._render_documents(_FakeApiClient())  # type: ignore[arg-type]

    # Then
    assert empty_st.captions == ["Nothing ingested yet. Add a file or URL above."]

    # Given / When — every document disabled
    off_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", off_st)
    off_client = _FakeApiClient(documents=[DocumentSummary("d2", "x.pdf", 1, False)])
    app._render_documents(off_client)  # type: ignore[arg-type]

    # Then
    assert off_st.warnings == ["All documents are disabled, so answers will have no context."]

    # Given / When — API unreachable
    err_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", err_st)
    err_client = _FakeApiClient(documents_error=ApiClientError("Could not reach the API server."))
    app._render_documents(err_client)  # type: ignore[arg-type]

    # Then
    assert err_st.captions == ["Could not load documents: Could not reach the API server."]


def test_render_documents_shows_three_newest_and_rest_in_expander(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    documents = [DocumentSummary(f"d{i}", f"doc{i}.pdf", 1, True) for i in range(5)]
    fake_st = _FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_documents(_FakeApiClient(documents=documents))  # type: ignore[arg-type]

    # Then
    assert fake_st.expanders == ["Show 2 older"]
    assert fake_st.toggle_keys == [f"doc_d{i}_True" for i in range(5)]


def test_render_documents_delete_button_removes_document_and_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    fake_st = _FakeStreamlit(clicked={"Delete permanently"})
    client = _FakeApiClient(documents=_DOCS)
    monkeypatch.setattr(app, "st", fake_st)

    # When / Then
    with pytest.raises(_Rerun):
        app._render_documents(client)  # type: ignore[arg-type]
    assert client.deleted == ["d1"]
    assert client.toggle_calls == []


def test_render_documents_reports_delete_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    fake_st = _FakeStreamlit(clicked={"Delete permanently"})
    client = _FakeApiClient(documents=_DOCS, ingest_error=ApiClientError("Not found"))
    monkeypatch.setattr(app, "st", fake_st)

    # When
    app._render_documents(client)  # type: ignore[arg-type]

    # Then
    assert fake_st.errors == ["Not found", "Not found"]
