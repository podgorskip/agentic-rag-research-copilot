"""Streamlit chat UI talking exclusively to the HTTP API."""

import html
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import streamlit as st

from agentic_rag_copilot.logging import setup_logging
from agentic_rag_copilot.ui._client import (
    ApiClient,
    ApiClientError,
    DocumentSummary,
    IngestResult,
    StreamEvent,
)

_MESSAGES_KEY: Final[str] = "messages"
_QUEUED_QUERY_KEY: Final[str] = "queued_query"
_STEP_LABELS: Final[dict[str, str]] = {
    "retrieve": "Retrieving…",
    "grade": "Grading context…",
    "rewrite": "Rewriting query…",
    "generate": "Generating answer…",
}
_RECENT_DOCUMENTS: Final[int] = 3
_DOCUMENT_LIST_HEIGHT: Final[int] = 240
_SUGGESTIONS: Final[tuple[str, ...]] = (
    "What is retrieval-augmented generation?",
    "What is the formula for QR decomposition?",
    "Which retriever and generator does the paper use?",
)
_STYLE: Final[str] = """
<style>
#MainMenu, footer, [data-testid="stDecoration"] { display: none; }
.block-container { max-width: 52rem; padding-top: 2.5rem; padding-bottom: 6rem; }
[data-testid="stChatMessage"] {
    border-radius: 1rem;
    padding: 0.9rem 1.1rem;
    background: transparent;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: rgba(127, 127, 127, 0.10);
}
[data-testid="stExpander"] { border-radius: 0.75rem; }
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stFormSubmitButton > button { width: 100%; }
.stButton > button, .stFormSubmitButton > button { border-radius: 0.6rem; }
.doc-name {
    font-weight: 600;
    font-size: 0.9rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.doc-name.off { opacity: 0.45; text-decoration: line-through; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    padding: 0.15rem 0.2rem;
    border-radius: 0.75rem;
}
[data-testid="stSidebar"] [data-testid="stPopover"] button {
    min-height: 2rem;
    padding: 0.1rem 0.55rem;
}
.hero { text-align: center; padding: 3rem 0 1.5rem; }
.hero h1 { font-size: 2.1rem; margin-bottom: 0.25rem; }
.hero p { opacity: 0.7; margin: 0; }
</style>
"""


def _step_label(event: StreamEvent) -> str:
    """Format a concise status line for a streamed agent step.

    Args:
        event: Streamed progress event from ``POST /ask/stream``.

    Returns:
        Human-readable progress description.
    """
    label = _STEP_LABELS.get(event.type, f"{event.type.title()}…")
    query = event.payload.get("query")
    if event.type == "retrieve":
        retrieved_count = event.payload.get("retrieved_count")
        total_chunks = event.payload.get("total_chunks")
        parts: list[str] = [label]
        if isinstance(query, str) and query:
            parts.append(f"({query})")
        if isinstance(retrieved_count, int) and isinstance(total_chunks, int):
            parts.append(f"— {retrieved_count} retrieved, {total_chunks} total")
        return " ".join(parts)
    if event.type == "rewrite" and isinstance(query, str) and query:
        return f"{label} ({query})"
    return label


def _format_source_label(source_uri: str) -> str:
    """Return a clean display label for a citation source (URL as-is, filename for local paths).

    Args:
        source_uri: Raw ``source_uri`` from a citation entry.

    Returns:
        URL or basename of a local file path.
    """
    if source_uri.startswith(("http://", "https://")):
        return source_uri
    return Path(source_uri).name or source_uri


def _chunk_text(text: str) -> Iterator[str]:
    """Yield space-preserving word chunks so ``st.write_stream`` renders text incrementally.

    Args:
        text: Answer text to emit chunk by chunk.

    Yields:
        Word tokens preserving spaces.
    """
    for word in text.split(" "):
        yield f"{word} "


def _pass_label(iterations: int) -> str:
    """Pluralise the agent pass count.

    Args:
        iterations: Number of agent passes taken.

    Returns:
        ``"1 pass"`` or ``"N passes"``.
    """
    return f"{iterations} pass" if iterations == 1 else f"{iterations} passes"


def _meta_line(iterations: object, source_count: int) -> str:
    """Summarise how an answer was produced.

    Args:
        iterations: Number of agent passes taken (ignored when not an integer).
        source_count: Number of citations attached to the answer.

    Returns:
        Short caption such as ``"1 pass · 2 sources"``.
    """
    parts: list[str] = []
    if isinstance(iterations, int):
        parts.append(_pass_label(iterations))
    parts.append(f"{source_count} source" if source_count == 1 else f"{source_count} sources")
    return " · ".join(parts)


def _ingest_summary(result: IngestResult) -> str:
    """Format the success message shown after an ingest.

    Args:
        result: Ingest response from the API.

    Returns:
        Message with the chunk count and a shortened document id.
    """
    return f"Ingested {result.chunks_created} chunks (doc: {result.document_id[:12]}…)"


def _render_upload_tab(client: ApiClient) -> None:
    """Render the file upload form.

    Args:
        client: HTTP client targeting the FastAPI backend.
    """
    uploaded: Any = st.file_uploader(
        "PDF or HTML file", type=["pdf", "html", "htm"], label_visibility="collapsed"
    )
    if st.button("Upload & ingest", disabled=uploaded is None, type="primary", key="upload_btn"):
        try:
            with st.spinner("Ingesting file…"):
                result: IngestResult = client.ingest_file(
                    str(uploaded.name),
                    bytes(uploaded.getvalue()),
                    "application/pdf"
                    if str(uploaded.name).lower().endswith(".pdf")
                    else "text/html",
                )
            st.success(_ingest_summary(result))
        except ApiClientError as exc:
            st.error(f"{exc} Check that the API server is running and try again.")


def _render_url_tab(client: ApiClient) -> None:
    """Render the URL ingestion form.

    Args:
        client: HTTP client targeting the FastAPI backend.
    """
    with st.form("ingest_url_form", border=False):
        url: str = st.text_input(
            "Document URL",
            placeholder="https://arxiv.org/pdf/2005.11401",
            autocomplete="off",
            label_visibility="collapsed",
        )
        source_type: str = st.selectbox(
            "Type", ["html", "pdf"], help="Use 'pdf' for direct PDF links such as arXiv."
        )
        submitted: bool = st.form_submit_button("Ingest URL", type="primary")
        if submitted and url.strip():
            try:
                with st.spinner("Ingesting URL…"):
                    result = client.ingest_url(url.strip(), source_type)
                st.success(_ingest_summary(result))
            except ApiClientError as exc:
                st.error(f"{exc} Check that the API server is running and try again.")


def _render_document_row(client: ApiClient, document: DocumentSummary) -> None:
    """Render one document card with an include/exclude switch and a confirmed delete button.

    Args:
        client: HTTP client targeting the FastAPI backend.
        document: Document to render.
    """
    with st.container(border=True):
        dimmed = "" if document.enabled else " off"
        st.markdown(
            f'<div class="doc-name{dimmed}" title="{html.escape(document.source_uri)}">'
            f"{html.escape(_format_source_label(document.source_uri))}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"{document.chunk_count} chunks")
        switch_col, delete_col = st.columns([4, 1], vertical_alignment="center")
        with switch_col:
            # The state is in the key so a change made elsewhere is not masked by a stale widget.
            enabled = st.toggle(
                "Use in answers",
                value=document.enabled,
                key=f"doc_{document.document_id}_{document.enabled}",
            )
        with delete_col, st.popover("🗑", help="Delete document"):
            st.caption("Removes the document and its chunks for good.")
            deleted = st.button(
                "Delete permanently", key=f"delete_{document.document_id}", type="primary"
            )

    try:
        if deleted:
            client.delete_document(document.document_id)
        elif enabled != document.enabled:
            client.set_document_enabled(document.document_id, enabled)
        else:
            return
    except ApiClientError as exc:
        st.error(str(exc))
    else:
        st.rerun()


def _render_documents(client: ApiClient) -> None:
    """Render the latest ingested documents, with the rest in a scrollable expander.

    Args:
        client: HTTP client targeting the FastAPI backend (documents arrive newest first).
    """
    try:
        documents: list[DocumentSummary] = client.list_documents()
    except ApiClientError as exc:
        st.caption(f"Could not load documents: {exc}")
        return

    st.markdown(f"**Documents** ({len(documents)})")
    if not documents:
        st.caption("Nothing ingested yet. Add a file or URL above.")
        return
    if not any(document.enabled for document in documents):
        st.warning("All documents are disabled, so answers will have no context.")

    for document in documents[:_RECENT_DOCUMENTS]:
        _render_document_row(client, document)
    older = documents[_RECENT_DOCUMENTS:]
    if older:
        with (
            st.expander(f"Show {len(older)} older"),
            st.container(height=_DOCUMENT_LIST_HEIGHT, border=False),
        ):
            for document in older:
                _render_document_row(client, document)


def _render_sidebar(client: ApiClient) -> int:
    """Render the knowledge-base sidebar (ingestion and retrieval settings).

    Args:
        client: HTTP client targeting the FastAPI backend.

    Returns:
        The selected number of chunks to retrieve (top-k).
    """
    with st.sidebar:
        st.subheader("Knowledge base")
        st.caption("Add documents the copilot can search and cite.")
        upload_tab, url_tab = st.tabs(["Upload", "From URL"])
        with upload_tab:
            _render_upload_tab(client)
        with url_tab:
            _render_url_tab(client)
        _render_documents(client)

        st.divider()
        with st.expander("Retrieval settings"):
            top_k = int(
                st.slider(
                    "Chunks to retrieve",
                    min_value=1,
                    max_value=20,
                    value=5,
                    help="More chunks give broader context but slower, noisier answers.",
                )
            )
        if st.button("Clear conversation", key="clear_btn"):
            st.session_state[_MESSAGES_KEY] = []
    return top_k


def _queue_query(query: str) -> None:
    """Store a suggested question so the next run answers it.

    Args:
        query: Suggested question text.
    """
    st.session_state[_QUEUED_QUERY_KEY] = query


def _render_welcome() -> None:
    """Render the empty-state hero with clickable example questions."""
    st.markdown(
        '<div class="hero"><h1>Research Copilot</h1>'
        "<p>Ask questions about your documents. Answers are grounded and cited.</p></div>",
        unsafe_allow_html=True,
    )
    for suggestion in _SUGGESTIONS:
        st.button(
            suggestion,
            key=f"suggestion_{suggestion}",
            on_click=_queue_query,
            args=(suggestion,),
            width="stretch",
        )


def _render_sources(message: dict[str, Any]) -> None:
    """Render the answer footer: process summary and collapsible citation list.

    Args:
        message: Assistant message holding ``citations`` and ``iterations``.
    """
    citations: list[dict[str, Any]] = list(message.get("citations") or [])
    st.caption(_meta_line(message.get("iterations"), len(citations)))
    if not citations:
        st.caption("No citations returned.")
        return
    with st.expander(f"Sources ({len(citations)})"):
        for idx, citation in enumerate(citations, start=1):
            source_uri = str(citation.get("source_uri", ""))
            label = _format_source_label(source_uri)
            title = f"[{label}]({source_uri})" if source_uri.startswith("http") else f"`{label}`"
            quote = " ".join(str(citation.get("quote", "")).split())
            st.markdown(f"**[{idx}]** {title}\n\n> {quote}")


def _render_message(message: dict[str, Any]) -> None:
    """Render one stored chat message.

    Args:
        message: Message dict with ``role`` and ``content`` (plus assistant extras).
    """
    with st.chat_message(str(message["role"])):
        if message.get("error"):
            st.error(str(message["content"]))
            return
        st.markdown(str(message["content"]))
        if message["role"] == "assistant":
            _render_sources(message)


def _error_message(detail: str) -> dict[str, Any]:
    """Build an assistant error message and display it.

    Args:
        detail: Human-readable failure description.

    Returns:
        Message dict flagged as an error so history re-renders it as one.
    """
    content = f"{detail} Please try again."
    st.error(content)
    return {"role": "assistant", "content": content, "error": True}


def _answer_query(client: ApiClient, query: str, top_k: int) -> dict[str, Any]:
    """Run the agentic loop with live progress, stream the answer and render its sources.

    Args:
        client: HTTP client targeting the FastAPI backend.
        query: User question.
        top_k: Number of chunks to retrieve.

    Returns:
        Assistant message to append to the chat history.
    """
    answer_payload: dict[str, Any] | None = None
    try:
        status: Any = st.status("Thinking…", expanded=True)
        with status:
            for event in client.ask_stream(query, top_k=top_k):
                if event.type in _STEP_LABELS:
                    label = _step_label(event)
                    status.write(label)
                    status.update(label=label)
                elif event.type == "error":
                    detail = str(event.payload.get("detail", "Streaming failed."))
                    status.update(label="Request failed", state="error")
                    return _error_message(detail)
                elif event.type == "answer":
                    answer_payload = event.payload
                    iterations = answer_payload.get("iterations_taken", event.iteration)
                    status.update(
                        label=f"Done in {_pass_label(int(iterations))}",
                        state="complete",
                        expanded=False,
                    )
    except ApiClientError as exc:
        return _error_message(str(exc))

    if answer_payload is None:
        return _error_message("The server closed the stream without an answer.")

    answer = str(answer_payload.get("answer", ""))
    message: dict[str, Any] = {
        "role": "assistant",
        "content": answer,
        "citations": list(answer_payload.get("citations") or []),
        "iterations": answer_payload.get("iterations_taken"),
    }
    st.write_stream(_chunk_text(answer))
    _render_sources(message)
    return message


def _render_chat(client: ApiClient, top_k: int) -> None:
    """Render the conversation, handle a new question and append the answer.

    Args:
        client: HTTP client targeting the FastAPI backend.
        top_k: Number of chunks to retrieve per question.
    """
    history: list[dict[str, Any]] = st.session_state.setdefault(_MESSAGES_KEY, [])
    queued = st.session_state.pop(_QUEUED_QUERY_KEY, None)
    typed = st.chat_input("Ask about your documents…")
    query = str(typed or queued or "").strip()

    if not history and not query:
        _render_welcome()
        return

    for message in history:
        _render_message(message)
    if not query:
        return

    user_message: dict[str, Any] = {"role": "user", "content": query}
    history.append(user_message)
    _render_message(user_message)
    with st.chat_message("assistant"):
        history.append(_answer_query(client, query, top_k))


def main() -> None:
    """Configure the Streamlit page and render the copilot interface."""
    setup_logging()
    st.set_page_config(page_title="Research Copilot", page_icon="🔎", layout="centered")
    st.markdown(_STYLE, unsafe_allow_html=True)
    client = ApiClient()
    top_k = _render_sidebar(client)
    _render_chat(client, top_k)


if __name__ == "__main__":  # pragma: no cover
    main()
