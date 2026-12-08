import re
from typing import Final

from agentic_rag_copilot.domain.models import AgentState, Chunk, Citation, SynthesizedAnswer
from agentic_rag_copilot.domain.protocols import LLMProtocol
from agentic_rag_copilot.logging import get_logger

_logger = get_logger(__name__)

_INLINE_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\[(\d+)\]")
_FALLBACK_QUOTE_MAX_CHARS: Final[int] = 240
_MAX_SYNTHESIS_ATTEMPTS: Final[int] = 2
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{3,}")
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+|\n+")
_OVERLAP_MIN_SHARED_WORDS: Final[int] = 3
_OVERLAP_MIN_ANSWER_COVERAGE: Final[float] = 0.3
_OVERLAP_MAX_CITATIONS: Final[int] = 2

_NO_CONTEXT_ANSWER: Final[str] = (
    "I could not find any information in the ingested sources to answer this question."
)

_SYSTEM_PROMPT: Final[str] = (
    "You are a research assistant answering questions strictly from the provided context "
    "chunks. Each chunk is labelled with a 1-based bracketed number such as [1] and a chunk_id. "
    "Write a clear, complete 2-4 sentence answer (never just a single word or title) that cites "
    "its supporting chunks inline using those bracketed numbers, e.g. "
    "'RAG combines a parametric seq2seq model with a non-parametric Wikipedia index [1].' "
    "Whenever the context contains information that answers the question, you MUST populate "
    "the citations list with at least one entry (never return an empty citations list when "
    "supporting chunks are present). For every chunk you cite, add one entry to citations with: "
    "chunk_id set to either the exact chunk_id or its 1-based number (e.g. '1'), document_id "
    "and source_uri copied from the chunk label, and quote set to a short verbatim span from "
    "that chunk's text that supports the claim. Never cite a chunk_id or number that is not "
    "listed in the context. If the context does not contain the answer, say so plainly instead "
    "of guessing."
)


class AnswerSynthesizer:
    """Generates the final cited answer from the accumulated retrieved context.

    Citations returned by the LLM are validated against ``state.retrieved_chunks``: an unknown
    ``chunk_id`` raises ``ValueError``, and each citation's ``document_id`` / ``source_uri`` are
    overwritten with the values stored on the cited chunk so they can never be hallucinated.
    """

    def __init__(self, llm: LLMProtocol) -> None:
        """Initialize the answer synthesizer.

        Args:
            llm: LLM adapter implementing ``LLMProtocol`` for structured generation.
        """
        self._llm = llm

    async def synthesize(self, state: AgentState) -> SynthesizedAnswer:
        """Synthesize a cited answer to ``state.original_query`` from ``state.retrieved_chunks``.

        Short-circuits without calling the LLM when ``state.retrieved_chunks`` is empty,
        returning an answer that states no supporting information was found. Does not mutate
        ``state``; callers own assigning ``state.final_answer``.

        Args:
            state: Agent state providing ``original_query`` and ``retrieved_chunks``.

        Returns:
            ``SynthesizedAnswer`` whose citations all reference chunks in ``retrieved_chunks``.

        Raises:
            ValueError: If the LLM cites a ``chunk_id`` not present in ``retrieved_chunks``.
            LLMError: Propagated if the underlying LLM call fails or returns invalid schema.
        """
        if not state.retrieved_chunks:
            _logger.debug("Short-circuiting answer synthesis: no retrieved chunks.")
            return SynthesizedAnswer(answer=_NO_CONTEXT_ANSWER, citations=[])

        _logger.debug(
            f"Synthesizing answer from {len(state.retrieved_chunks)} chunk(s) for query: "
            f"{state.original_query!r}"
        )
        chunks_by_id = {chunk.id: chunk for chunk in state.retrieved_chunks}
        raw = SynthesizedAnswer(answer=_NO_CONTEXT_ANSWER, citations=[])
        citations: list[Citation] = []
        for attempt in range(1, _MAX_SYNTHESIS_ATTEMPTS + 1):
            raw = await self._llm.generate_structured(
                _build_prompt(state),
                SynthesizedAnswer,
                system_prompt=_SYSTEM_PROMPT,
            )
            citations = [
                _ground_citation(citation, chunks_by_id, state.retrieved_chunks)
                for citation in raw.citations
            ]
            if not citations:
                citations = _recover_inline_citations(raw.answer, state.retrieved_chunks)
                if citations:
                    _logger.info(
                        f"Recovered {len(citations)} grounded citation(s) from inline markers."
                    )
            if citations:
                break
            _logger.warning(
                f"Synthesis attempt {attempt}/{_MAX_SYNTHESIS_ATTEMPTS} produced no citations."
            )
        if not citations and raw.answer != _NO_CONTEXT_ANSWER:
            citations = _match_citations_by_overlap(raw.answer, state.retrieved_chunks)
            if citations:
                _logger.info(
                    f"Matched {len(citations)} grounded citation(s) by answer/chunk word overlap."
                )
        answer = _renumber_inline_citations(raw.answer, state.retrieved_chunks, citations)
        return SynthesizedAnswer(answer=answer, citations=citations)


def _renumber_inline_citations(
    answer: str,
    ordered_chunks: list[Chunk],
    citations: list[Citation],
) -> str:
    """Remap inline ``[n]`` prompt chunk indices to match 1-based positions in ``citations``.

    Args:
        answer: Generated answer text containing 1-based prompt chunk references.
        ordered_chunks: Retrieved chunks in the 1-based order presented in the prompt.
        citations: Grounded citations in their final display order.

    Returns:
        Answer text whose inline ``[n]`` markers align 1-to-1 with the ``citations`` list.
    """
    if not citations:
        return answer
    prompt_index_by_chunk_id = {chunk.id: idx for idx, chunk in enumerate(ordered_chunks, start=1)}
    renumber_map: dict[int, int] = {}
    for citation_idx, citation in enumerate(citations, start=1):
        prompt_idx = prompt_index_by_chunk_id.get(citation.chunk_id)
        if prompt_idx is not None and prompt_idx not in renumber_map:
            renumber_map[prompt_idx] = citation_idx
    if not renumber_map:
        return answer

    def _replace(match: re.Match[str]) -> str:
        old_idx = int(match.group(1))
        new_idx = renumber_map.get(old_idx)
        return f"[{new_idx}]" if new_idx is not None else match.group(0)

    return _INLINE_CITATION_RE.sub(_replace, answer)


def _recover_inline_citations(answer: str, ordered_chunks: list[Chunk]) -> list[Citation]:
    """Recover grounded citations from inline ``[n]`` markers when the LLM omits ``citations``.

    Args:
        answer: Generated answer text that may contain 1-based ``[n]`` references.
        ordered_chunks: Retrieved chunks in the 1-based order presented in the prompt.

    Returns:
        Deduplicated list of grounded ``Citation`` objects in order of first appearance.
    """
    seen: set[int] = set()
    recovered: list[Citation] = []
    for match in _INLINE_CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        if idx in seen or not (1 <= idx <= len(ordered_chunks)):
            continue
        seen.add(idx)
        chunk = ordered_chunks[idx - 1]
        recovered.append(
            Citation(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                source_uri=_source_uri(chunk),
                quote=_chunk_excerpt(chunk.text),
            )
        )
    return recovered


def _content_words(text: str) -> set[str]:
    """Return the lowercase alphanumeric words of ``text`` that are at least 3 characters long."""
    return set(_WORD_RE.findall(text.lower()))


def _match_citations_by_overlap(answer: str, ordered_chunks: list[Chunk]) -> list[Citation]:
    """Ground an uncited answer by matching it to the chunk sentences it most resembles.

    Last-resort fallback for when the LLM returns neither structured citations nor inline
    ``[n]`` markers. Each chunk is scored by its best sentence: the share of the answer's
    words that sentence contains. Quotes are verbatim chunk sentences, so every citation
    stays grounded in retrieved text.

    Args:
        answer: Generated answer text without usable citation markers.
        ordered_chunks: Retrieved chunks in the 1-based order presented in the prompt.

    Returns:
        Up to ``_OVERLAP_MAX_CITATIONS`` citations, best match first; empty when no chunk
        shares enough words with the answer.
    """
    answer_words = _content_words(answer)
    if not answer_words:
        return []
    scored: list[tuple[float, Chunk, str]] = []
    for chunk in ordered_chunks:
        best_shared, best_sentence = 0, ""
        for sentence in _SENTENCE_SPLIT_RE.split(chunk.text):
            shared = len(answer_words & _content_words(sentence))
            if shared > best_shared:
                best_shared, best_sentence = shared, sentence
        coverage = best_shared / len(answer_words)
        if best_shared >= _OVERLAP_MIN_SHARED_WORDS and coverage >= _OVERLAP_MIN_ANSWER_COVERAGE:
            scored.append((coverage, chunk, best_sentence))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        Citation(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            source_uri=_source_uri(chunk),
            quote=_chunk_excerpt(sentence),
        )
        for _, chunk, sentence in scored[:_OVERLAP_MAX_CITATIONS]
    ]


def _chunk_excerpt(text: str) -> str:
    """Return a compact, single-line excerpt of a chunk for fallback citation quotes.

    Args:
        text: Raw chunk text.

    Returns:
        Whitespace-normalized excerpt capped at ``_FALLBACK_QUOTE_MAX_CHARS`` characters.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= _FALLBACK_QUOTE_MAX_CHARS:
        return collapsed
    return f"{collapsed[: _FALLBACK_QUOTE_MAX_CHARS - 1].rstrip()}…"


def _source_uri(chunk: Chunk) -> str:
    """Return the chunk's source URI from metadata, falling back to its document ID.

    Args:
        chunk: Retrieved chunk.

    Returns:
        ``chunk.metadata["source_uri"]`` if it is a non-empty string, else ``chunk.document_id``.
    """
    value = chunk.metadata.get("source_uri")
    return value if isinstance(value, str) and value else chunk.document_id


def _resolve_chunk(
    raw_chunk_id: str,
    chunks_by_id: dict[str, Chunk],
    ordered_chunks: list[Chunk],
) -> Chunk | None:
    """Resolve a cited chunk by exact ID or 1-based prompt index (e.g. ``'1'`` or ``'[1]'``).

    Args:
        raw_chunk_id: Raw ``chunk_id`` emitted by the LLM.
        chunks_by_id: Retrieved chunks keyed by ``Chunk.id``.
        ordered_chunks: Retrieved chunks in the 1-based order presented in the prompt.

    Returns:
        Matching ``Chunk``, or ``None`` if neither exact ID nor valid 1-based index matches.
    """
    cleaned = raw_chunk_id.strip()
    if cleaned in chunks_by_id:
        return chunks_by_id[cleaned]
    index_str = (
        cleaned[1:-1].strip() if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    )
    if index_str.isdigit():
        idx = int(index_str)
        if 1 <= idx <= len(ordered_chunks):
            return ordered_chunks[idx - 1]
    return None


def _ground_citation(
    citation: Citation,
    chunks_by_id: dict[str, Chunk],
    ordered_chunks: list[Chunk],
) -> Citation:
    """Validate a citation against the retrieved chunks and copy grounded identifiers.

    Accepts either an exact ``Chunk.id`` or a 1-based chunk index (``"1"`` / ``"[1]"``),
    normalizing ``chunk_id``, ``document_id``, and ``source_uri`` to the matched chunk.

    Args:
        citation: Citation emitted by the LLM.
        chunks_by_id: Retrieved chunks keyed by ``Chunk.id``.
        ordered_chunks: Retrieved chunks in the 1-based order presented in the prompt.

    Returns:
        Citation with ``chunk_id``, ``document_id``, and ``source_uri`` taken from the cited chunk.

    Raises:
        ValueError: If ``citation.chunk_id`` does not match any retrieved chunk.
    """
    chunk = _resolve_chunk(citation.chunk_id, chunks_by_id, ordered_chunks)
    if chunk is None:
        raise ValueError(
            f"LLM cited unknown chunk_id {citation.chunk_id!r}; "
            f"expected one of {sorted(chunks_by_id)}"
        )
    return citation.model_copy(
        update={
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "source_uri": _source_uri(chunk),
        }
    )


def _build_prompt(state: AgentState) -> str:
    """Build the synthesis prompt from the original question and numbered context chunks.

    Args:
        state: Agent state providing ``original_query`` and ``retrieved_chunks``.

    Returns:
        Formatted prompt with labelled chunks the LLM can cite.
    """
    formatted_chunks = "\n\n".join(
        (
            f"[{idx}] chunk_id={chunk.id} document_id={chunk.document_id} "
            f"source_uri={_source_uri(chunk)}\n{chunk.text}"
        )
        for idx, chunk in enumerate(state.retrieved_chunks, start=1)
    )
    return f"Question:\n{state.original_query}\n\nContext:\n{formatted_chunks}\n\nAnswer:"
