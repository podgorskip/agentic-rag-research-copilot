# pyright: reportPrivateUsage=false
import pytest

from agentic_rag_copilot.agent import AnswerSynthesizer
from agentic_rag_copilot.agent._synthesizer import (
    _chunk_excerpt,
    _renumber_inline_citations,
)
from agentic_rag_copilot.domain.exceptions import LLMError
from agentic_rag_copilot.domain.models import AgentState, Chunk, Citation, SynthesizedAnswer
from tests.mocks.agent import MockLLM


def _make_chunk(chunk_id: str, text: str, source_uri: str | None = "paper.pdf") -> Chunk:
    """Build a ``Chunk`` fixture for synthesizer unit tests.

    Args:
        chunk_id: Unique chunk identifier.
        text: Chunk text content.
        source_uri: Value stored under ``metadata["source_uri"]``; omitted when ``None``.

    Returns:
        A ``Chunk`` attached to ``doc-1``.
    """
    metadata = {} if source_uri is None else {"source_uri": source_uri}
    return Chunk(id=chunk_id, document_id="doc-1", text=text, metadata=metadata)


def _state(chunks: list[Chunk]) -> AgentState:
    return AgentState(
        original_query="Which retriever does RAG use?",
        current_query="RAG retriever DPR bi-encoder",
        retrieved_chunks=chunks,
    )


async def test_synthesize_returns_grounded_answer_and_sends_labelled_chunks() -> None:
    """Verify happy path: citations are kept, grounded identifiers overwrite LLM values."""
    # Given
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="RAG uses a DPR bi-encoder retriever [1].",
            citations=[
                Citation(
                    chunk_id="c1",
                    document_id="hallucinated-doc",
                    source_uri="https://made.up/source",
                    quote="DPR bi-encoder",
                )
            ],
        )
    )
    synthesizer = AnswerSynthesizer(llm)
    state = _state(
        [
            _make_chunk("c1", "The retriever is a DPR bi-encoder.", source_uri="rag.pdf"),
            _make_chunk("c2", "The generator is BART-large."),
        ]
    )

    # When
    result = await synthesizer.synthesize(state)

    # Then
    assert result.answer == "RAG uses a DPR bi-encoder retriever [1]."
    assert result.citations == [
        Citation(chunk_id="c1", document_id="doc-1", source_uri="rag.pdf", quote="DPR bi-encoder")
    ]
    assert state.final_answer is None
    assert len(llm.structured_calls) == 1
    prompt, response_model, system_prompt = llm.structured_calls[0]
    assert response_model is SynthesizedAnswer
    assert system_prompt is not None
    assert "[1]" in system_prompt
    assert state.original_query in prompt
    assert "[1] chunk_id=c1" in prompt
    assert "[2] chunk_id=c2" in prompt
    assert "The generator is BART-large." in prompt


async def test_synthesize_falls_back_to_document_id_when_source_uri_missing() -> None:
    """Verify citations use ``document_id`` as ``source_uri`` when chunk metadata lacks it."""
    # Given
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="BART [1].",
            citations=[Citation(chunk_id="c1", document_id="x", source_uri="y", quote="BART")],
        )
    )
    state = _state([_make_chunk("c1", "BART generator.", source_uri=None)])

    # When
    result = await AnswerSynthesizer(llm).synthesize(state)

    # Then
    assert result.citations[0].source_uri == "doc-1"


async def test_synthesize_rejects_citation_of_unknown_chunk() -> None:
    """Verify a citation whose ``chunk_id`` was never retrieved raises ``ValueError``."""
    # Given
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="RAG uses DPR [1] and FAISS [2].",
            citations=[
                Citation(chunk_id="c1", document_id="doc-1", source_uri="p", quote="DPR"),
                Citation(chunk_id="ghost", document_id="doc-1", source_uri="p", quote="FAISS"),
            ],
        )
    )
    state = _state([_make_chunk("c1", "DPR retriever.")])

    # When / Then
    with pytest.raises(ValueError, match="unknown chunk_id 'ghost'"):
        await AnswerSynthesizer(llm).synthesize(state)


async def test_synthesize_short_circuits_without_calling_llm_when_chunks_empty() -> None:
    """Verify empty context yields a no-information answer without an LLM call."""
    # Given
    llm = MockLLM(structured_response=SynthesizedAnswer(answer="should not be used"))

    # When
    result = await AnswerSynthesizer(llm).synthesize(_state([]))

    # Then
    assert result.answer.strip() != ""
    assert result.citations == []
    assert llm.structured_calls == []


async def test_synthesize_propagates_llm_error() -> None:
    """Verify ``LLMError`` from the adapter propagates unchanged."""
    # Given
    llm = MockLLM(fail_with=LLMError("Ollama unreachable"))

    # When / Then
    with pytest.raises(LLMError, match="Ollama unreachable"):
        await AnswerSynthesizer(llm).synthesize(_state([_make_chunk("c1", "text")]))


@pytest.mark.parametrize("cited_ref", ["1", "[1]"])
async def test_synthesize_resolves_one_based_index_citations_to_real_chunk_id(
    cited_ref: str,
) -> None:
    """Verify 1-based index citations (e.g. ``'1'`` or ``'[1]'``) map to the real ``chunk.id``."""
    # Given
    chunk = _make_chunk("sha256-real-chunk-id", "RAG uses DPR.", source_uri="https://arxiv.org/x")
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="RAG uses DPR [1].",
            citations=[
                Citation(
                    chunk_id=cited_ref,
                    document_id="wrong-doc",
                    source_uri="wrong-uri",
                    quote="RAG uses DPR.",
                )
            ],
        )
    )

    # When
    result = await AnswerSynthesizer(llm).synthesize(_state([chunk]))

    # Then
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == "sha256-real-chunk-id"
    assert result.citations[0].document_id == "doc-1"
    assert result.citations[0].source_uri == "https://arxiv.org/x"


async def test_synthesize_rejects_out_of_range_numeric_citation_index() -> None:
    """Verify an out-of-range numeric index still raises ``ValueError``."""
    # Given
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="Claim [99].",
            citations=[Citation(chunk_id="99", document_id="doc-1", source_uri="p", quote="q")],
        )
    )

    # When / Then
    with pytest.raises(ValueError, match="unknown chunk_id '99'"):
        await AnswerSynthesizer(llm).synthesize(_state([_make_chunk("c1", "text")]))


async def test_synthesize_recovers_inline_citations_when_llm_returns_empty_list() -> None:
    """Verify inline ``[n]`` markers populate grounded citations if the LLM leaves them empty."""
    # Given
    chunks = [
        _make_chunk("c1", "First chunk text.", source_uri="rag.pdf"),
        _make_chunk(
            "c2", "RAG combines parametric and non-parametric memory.", source_uri="rag.pdf"
        ),
    ]
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="RAG combines memory types [2] and repeats [2] and ignores [99].",
            citations=[],
        )
    )

    # When
    result = await AnswerSynthesizer(llm).synthesize(_state(chunks))

    # Then
    assert result.answer == "RAG combines memory types [1] and repeats [1] and ignores [99]."
    assert result.citations == [
        Citation(
            chunk_id="c2",
            document_id="doc-1",
            source_uri="rag.pdf",
            quote="RAG combines parametric and non-parametric memory.",
        )
    ]


async def test_synthesize_renumbers_inline_markers_to_match_citation_list_order() -> None:
    """Verify inline prompt indices like ``[2]``/``[3]`` are renumbered to ``[1]``/``[2]``."""
    # Given
    chunks = [
        _make_chunk("c1", "Unused first chunk.", source_uri="rag.pdf"),
        _make_chunk("c2", "Parametric memory.", source_uri="rag.pdf"),
        _make_chunk("c3", "Non-parametric memory.", source_uri="rag.pdf"),
    ]
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="Combines parametric [2] and non-parametric [3] memory.",
            citations=[
                Citation(chunk_id="c2", document_id="doc-1", source_uri="rag.pdf", quote="Param"),
                Citation(chunk_id="c3", document_id="doc-1", source_uri="rag.pdf", quote="Non-p"),
            ],
        )
    )

    # When
    result = await AnswerSynthesizer(llm).synthesize(_state(chunks))

    # Then
    assert result.answer == "Combines parametric [1] and non-parametric [2] memory."
    assert [c.chunk_id for c in result.citations] == ["c2", "c3"]


async def test_synthesize_returns_uncited_answer_after_exhausting_attempts() -> None:
    """Verify an answer with no groundable citations is returned unchanged after all retries."""
    # Given
    llm = MockLLM(structured_response=SynthesizedAnswer(answer="No markers here.", citations=[]))
    state = _state([_make_chunk("c1", "DPR retriever.")])

    # When
    result = await AnswerSynthesizer(llm).synthesize(state)

    # Then
    assert result.answer == "No markers here."
    assert result.citations == []


def test_renumber_inline_citations_keeps_answer_when_no_citation_maps_to_a_prompt_chunk() -> None:
    # Given
    citations = [Citation(chunk_id="other", document_id="d", source_uri="p", quote="q")]

    # When
    result = _renumber_inline_citations("See [1].", [_make_chunk("c1", "text")], citations)

    # Then
    assert result == "See [1]."


def test_chunk_excerpt_truncates_long_text_with_ellipsis() -> None:
    # Given
    text = "word " * 500

    # When
    excerpt = _chunk_excerpt(text)

    # Then
    assert excerpt.endswith("…")
    assert len(excerpt) <= len(text)
    assert "  " not in excerpt


async def test_synthesize_matches_citations_by_overlap_when_llm_gives_no_markers() -> None:
    """Verify an uncited answer is grounded in the chunk sentence it most resembles."""
    # Given
    chunks = [
        _make_chunk("c1", "Kubernetes schedules pods onto nodes.", source_uri="k8s.md"),
        _make_chunk(
            "c2",
            "Intro text. QR decomposition factors a matrix A into an orthogonal matrix Q "
            "and an upper triangular matrix R.",
            source_uri="linalg.pdf",
        ),
    ]
    llm = MockLLM(
        structured_response=SynthesizedAnswer(
            answer="QR decomposition decomposes a matrix A into an orthogonal matrix Q and an "
            "upper triangular matrix R.",
            citations=[],
        )
    )

    # When
    result = await AnswerSynthesizer(llm).synthesize(_state(chunks))

    # Then
    assert [c.chunk_id for c in result.citations] == ["c2"]
    assert result.citations[0].source_uri == "linalg.pdf"
    assert result.citations[0].quote.startswith("QR decomposition factors a matrix A")
