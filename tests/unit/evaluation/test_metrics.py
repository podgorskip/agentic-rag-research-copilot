import pytest

from agentic_rag_copilot.domain.models import Chunk
from agentic_rag_copilot.evaluation import evidence_hit_rate, mean, recall_at_k


def _chunk(text: str, chunk_id: str = "c") -> Chunk:
    return Chunk(id=chunk_id, document_id="d", text=text)


def test_evidence_hit_rate_matches_any_phrase_in_group() -> None:
    # Given
    chunks = [_chunk("A total of 21M documents.")]
    evidence = [["nothing here", "total of 21M documents"]]

    # When
    rate = evidence_hit_rate(chunks, evidence)

    # Then
    assert rate == 1.0


def test_evidence_hit_rate_normalizes_ligatures_hyphenation_and_case() -> None:
    # Given
    chunks = [_chunk("the non- parametric memory is a ﬁxed INDEX")]
    evidence = [["Non-Parametric memory"], ["fixed index"]]

    # When
    rate = evidence_hit_rate(chunks, evidence)

    # Then
    assert rate == 1.0


def test_evidence_hit_rate_counts_partial_groups() -> None:
    # Given
    chunks = [_chunk("alpha")]
    evidence = [["alpha"], ["beta"]]

    # When
    rate = evidence_hit_rate(chunks, evidence)

    # Then
    assert rate == 0.5


def test_evidence_hit_rate_is_one_without_evidence() -> None:
    # When
    rate = evidence_hit_rate([], [])

    # Then
    assert rate == 1.0


def test_recall_at_k_only_considers_the_top_k_chunks() -> None:
    # Given
    chunks = [_chunk("irrelevant", "1"), _chunk("needle", "2")]
    evidence = [["needle"]]

    # When
    at_one = recall_at_k(chunks, evidence, 1)
    at_two = recall_at_k(chunks, evidence, 2)

    # Then
    assert at_one == 0.0
    assert at_two == 1.0


def test_recall_at_k_rejects_non_positive_k() -> None:
    # When / Then
    with pytest.raises(ValueError, match="at least 1"):
        recall_at_k([], [["x"]], 0)


def test_mean_handles_empty_and_non_empty_sequences() -> None:
    # When / Then
    assert mean([]) == 0.0
    assert mean([1.0, 3.0]) == 2.0
