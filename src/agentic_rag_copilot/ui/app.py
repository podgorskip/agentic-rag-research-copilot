"""Minimalistic Streamlit UI talking exclusively to the HTTP API."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import streamlit as st

from agentic_rag_copilot.logging import setup_logging
from agentic_rag_copilot.ui._client import ApiClient, ApiClientError, IngestResult, StreamEvent

_LAST_ANSWER_KEY: Final[str] = "last_answer"
_STEP_LABELS: Final[dict[str, str]] = {
    "retrieve": "Retrieving…",
    "grade": "Grading context…",
    "rewrite": "Rewriting query…",
    "generate": "Generating answer…",
}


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


def _render_sidebar(client: ApiClient) -> None:
    """Render sidebar forms for PDF upload and URL ingestion.

    Args:
        client: HTTP client targeting the FastAPI backend.
    """
    with st.sidebar:
        st.header("Ingest Sources")

        st.subheader("Upload file")
        uploaded: Any = st.file_uploader("Choose a PDF or HTML file", type=["pdf", "html", "htm"])
        if st.button("Upload & Ingest", disabled=uploaded is None):
            try:
                with st.spinner("Ingesting file…"):
                    result: IngestResult = client.ingest_file(
                        str(uploaded.name),
                        bytes(uploaded.getvalue()),
                        "application/pdf"
                        if str(uploaded.name).lower().endswith(".pdf")
                        else "text/html",
                    )
                st.success(
                    f"Ingested {result.chunks_created} chunks (doc: {result.document_id[:12]}…)"
                )
            except ApiClientError as exc:
                st.error(f"{exc} Check that the API server is running and try again.")

        st.divider()
        st.subheader("Ingest URL")
        with st.form("ingest_url_form"):
            url: str = st.text_input(
                "Document URL",
                placeholder="https://arxiv.org/pdf/2005.11401",
                autocomplete="off",
            )
            source_type: str = st.selectbox(
                "Type", ["html", "pdf"], help="Use 'pdf' for direct PDF links such as arXiv."
            )
            submitted: bool = st.form_submit_button("Ingest URL")
            if submitted and url.strip():
                try:
                    with st.spinner("Ingesting URL…"):
                        result = client.ingest_url(url.strip(), source_type)
                    st.success(
                        f"Ingested {result.chunks_created} chunks (doc: {result.document_id[:12]}…)"
                    )
                except ApiClientError as exc:
                    st.error(f"{exc} Check that the API server is running and try again.")


def _render_query_area(client: ApiClient) -> None:
    """Render the main question box, live progress status, streamed answer, and citations.

    Args:
        client: HTTP client targeting the FastAPI backend.
    """
    with st.form("ask_form"):
        query: str = st.text_input(
            "Ask a question",
            placeholder="What is RAG?",
            autocomplete="off",
        )
        top_k: int = int(st.slider("Top-K chunks", min_value=1, max_value=20, value=5))
        submitted: bool = st.form_submit_button("Ask")

    if not submitted:
        _render_previous_answer()
        return
    if not query.strip():
        st.warning("Please enter a question.")
        return

    answer_payload: dict[str, Any] | None = None
    try:
        status: Any = st.status("Running agentic loop…", expanded=True)
        with status:
            for event in client.ask_stream(query.strip(), top_k=top_k):
                if event.type in _STEP_LABELS:
                    label = _step_label(event)
                    status.write(label)
                    status.update(label=label)
                elif event.type == "error":
                    detail = str(event.payload.get("detail", "Streaming failed."))
                    status.update(label="Request failed", state="error")
                    st.error(f"{detail} Please try again.")
                    return
                elif event.type == "answer":
                    answer_payload = event.payload
                    iterations = answer_payload.get("iterations_taken", event.iteration)
                    status.update(label=f"Completed in {iterations} pass(es)", state="complete")
    except ApiClientError as exc:
        st.error(f"{exc} Please try again.")
        return

    if answer_payload is None:
        st.error("The server closed the stream without an answer. Please try again.")
        return

    st.session_state[_LAST_ANSWER_KEY] = answer_payload
    st.write_stream(_chunk_text(str(answer_payload.get("answer", ""))))
    _render_citations(answer_payload)


def _render_citations(answer_payload: dict[str, Any]) -> None:
    """Render the citation list of an answer payload.

    Args:
        answer_payload: ``answer`` event payload from the stream.
    """
    st.subheader("Citations")
    raw_citations: Any = answer_payload.get("citations", [])
    if not raw_citations:
        st.caption("No citations returned.")
        return
    for idx, citation in enumerate(raw_citations, start=1):
        source_label = _format_source_label(str(citation.get("source_uri", "")))
        quote = str(citation.get("quote", ""))
        st.markdown(f"**[{idx}]** `{source_label}`  \n> {quote}")


def _render_previous_answer() -> None:
    """Re-display the last answer so it survives Streamlit reruns (e.g. after an ingest)."""
    previous: Any = st.session_state.get(_LAST_ANSWER_KEY)
    if previous:
        st.markdown(str(previous.get("answer", "")))
        _render_citations(previous)


def main() -> None:
    """Configure the Streamlit page and render the copilot interface."""
    setup_logging()
    st.set_page_config(page_title="Agentic RAG Research Copilot", layout="centered")
    st.title("Agentic RAG Research Copilot")
    client = ApiClient()
    _render_sidebar(client)
    _render_query_area(client)


if __name__ == "__main__":  # pragma: no cover  # pragma: no cover
    main()
