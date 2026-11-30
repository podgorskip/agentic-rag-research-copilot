import re
import unicodedata
from collections.abc import Sequence

from agentic_rag_copilot.domain.models import Chunk

EvidenceGroup = Sequence[str]

_NON_ALPHANUMERIC = re.compile(r"[\W_]+")


def _normalize(text: str) -> str:
    """Fold ligatures and drop case, whitespace, punctuation and hyphenation artifacts.

    Args:
        text: Raw chunk or evidence text.

    Returns:
        Lower-case alphanumeric-only string suitable for substring matching.
    """
    return _NON_ALPHANUMERIC.sub("", unicodedata.normalize("NFKC", text).casefold())


def evidence_hit_rate(chunks: Sequence[Chunk], evidence: Sequence[EvidenceGroup]) -> float:
    """Fraction of evidence groups found in at least one chunk.

    A group is a set of interchangeable phrasings of one required fact; it is hit when any of
    its phrases occurs (after normalization) in any chunk.

    Args:
        chunks: Retrieved chunks to search.
        evidence: Required facts, each given as alternative phrasings.

    Returns:
        Hit rate in ``[0, 1]``; ``1.0`` when ``evidence`` is empty.
    """
    if not evidence:
        return 1.0
    haystack = [_normalize(chunk.text) for chunk in chunks]
    hits = sum(
        any(_normalize(phrase) in text for phrase in group for text in haystack)
        for group in evidence
    )
    return hits / len(evidence)


def recall_at_k(chunks: Sequence[Chunk], evidence: Sequence[EvidenceGroup], k: int) -> float:
    """Evidence recall within the first ``k`` ranked chunks.

    Args:
        chunks: Retrieved chunks ordered best-first.
        evidence: Required facts, each given as alternative phrasings.
        k: Rank cutoff.

    Returns:
        Hit rate over ``chunks[:k]``.

    Raises:
        ValueError: If ``k`` is not positive.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    return evidence_hit_rate(chunks[:k], evidence)


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean that tolerates an empty sequence.

    Args:
        values: Numbers to average.

    Returns:
        The mean, or ``0.0`` when ``values`` is empty.
    """
    return sum(values) / len(values) if values else 0.0
