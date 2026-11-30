"""Ragas evaluation of the full agentic RAG pipeline over the Lewis et al. (2020) RAG paper."""

import argparse
import asyncio
import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import httpx
from qdrant_client import AsyncQdrantClient
from validate_retrieval import (
    _DEFAULT_COLLECTION,
    _DEFAULT_RERANKER_MODEL,
    _DEFAULT_SOURCE_URI,
    _create_langfuse_client,
    _ensure_validation_corpus,
)

from agentic_rag_copilot.adapters.embedding import OllamaEmbedder
from agentic_rag_copilot.adapters.llm import OllamaLLM
from agentic_rag_copilot.adapters.retrieval import FastEmbedReranker
from agentic_rag_copilot.adapters.vector_store import QdrantVectorStore
from agentic_rag_copilot.agent import (
    AgenticLoopService,
    AgentSettings,
    AnswerSynthesizer,
    QueryRewriter,
    RelevanceGrader,
)
from agentic_rag_copilot.domain.exceptions import LLMError
from agentic_rag_copilot.domain.models import AgentState, AskRequest, Chunk, Query
from agentic_rag_copilot.evaluation import EvidenceGroup, evidence_hit_rate, mean, recall_at_k
from agentic_rag_copilot.ingestion import IngestionSettings
from agentic_rag_copilot.logging import get_logger, setup_logging
from agentic_rag_copilot.services import RetrievalService

_logger = get_logger(__name__)

_DEFAULT_DATASET: Final[Path] = Path("eval/ragas_dataset.json")
_DEFAULT_JUDGE_MODEL: Final[str] = "qwen2.5:7b"
_DEFAULT_TOP_K: Final[int] = 6
_INITIAL_TOP_K: Final[int] = 30
_RECALL_CUTOFFS: Final[tuple[int, ...]] = (1, 3, 5, 10)
_EXIT_OK: Final[int] = 0
_EXIT_FAILURE: Final[int] = 1


@dataclass
class _GoldItem:
    category: str
    question: str
    reference: str
    evidence: list[EvidenceGroup]


@dataclass
class _Row:
    item: _GoldItem
    answer: str = ""
    contexts: list[str] = field(default_factory=list[str])
    iterations: int = 0
    retrieval_recall: dict[int, float] = field(default_factory=dict[int, float])
    loop_recall: float = 0.0
    faithfulness: float | None = None
    context_recall: float | None = None


class _RecordingSynthesizer(AnswerSynthesizer):
    """Synthesizer that remembers the chunks of the last state it answered."""

    def __init__(self, llm: OllamaLLM) -> None:
        super().__init__(llm)
        self.chunks: list[Chunk] = []

    async def synthesize(self, state: AgentState) -> Any:
        self.chunks = list(state.retrieved_chunks)
        return await super().synthesize(state)


def _load_dataset(path: Path) -> list[_GoldItem]:
    """Load gold questions from JSON.

    Args:
        path: JSON file holding a list of gold items.

    Returns:
        Parsed gold items.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        _GoldItem(
            category=entry["category"],
            question=entry["question"],
            reference=entry["reference"],
            evidence=entry["evidence"],
        )
        for entry in raw
    ]


def _score_with_ragas(rows: list[_Row], judge_model: str, ollama_url: str) -> None:
    """Fill ``faithfulness`` and ``context_recall`` on each row using Ragas.

    Args:
        rows: Rows with answer and contexts populated; mutated in place.
        judge_model: Ollama model used as the Ragas judge.
        ollama_url: Base URL of the Ollama server.
    """
    from langchain_ollama import ChatOllama
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall
    from ragas.run_config import RunConfig

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    judge = LangchainLLMWrapper(ChatOllama(model=judge_model, base_url=ollama_url, temperature=0.0))
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=row.item.question,
                response=row.answer,
                retrieved_contexts=row.contexts,
                reference=row.item.reference,
            )
            for row in rows
        ]
    )
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), LLMContextRecall()],
        llm=judge,
        run_config=RunConfig(timeout=600, max_workers=1),
        show_progress=False,
    )
    for row, scores in zip(rows, result.scores, strict=True):  # pyright: ignore[reportAttributeAccessIssue]
        row.faithfulness = _as_float(scores.get("faithfulness"))
        row.context_recall = _as_float(scores.get("context_recall"))


def _as_float(value: object) -> float | None:
    """Convert a Ragas score to ``float``, mapping missing or NaN values to ``None``.

    Args:
        value: Raw metric value.

    Returns:
        The float score, or ``None`` if unavailable.
    """
    if not isinstance(value, int | float) or value != value:
        return None
    return float(value)


def _fmt(value: float | None) -> str:
    """Format an optional score for Markdown.

    Args:
        value: Score or ``None``.

    Returns:
        Two-decimal string or ``n/a``.
    """
    return "n/a" if value is None else f"{value:.2f}"


def _average(values: Sequence[float | None]) -> float | None:
    """Average the available scores.

    Args:
        values: Scores, possibly containing ``None``.

    Returns:
        Mean of present scores, or ``None`` if there are none.
    """
    present = [v for v in values if v is not None]
    return mean(present) if present else None


def _render_report(
    rows: list[_Row], *, agent: AgentSettings, judge_model: str, top_k: int, source_uri: str
) -> str:
    """Render the evaluation as Markdown.

    Args:
        rows: Fully scored rows.
        agent: Agent settings used for generation.
        judge_model: Ragas judge model name.
        top_k: Chunks per loop pass.
        source_uri: Evaluated corpus.

    Returns:
        Markdown document.
    """
    lines = [
        "# Ragas Evaluation Output",
        "",
        f"Source: `{source_uri}` | Generator: `{agent.llm_model}` | Judge: `{judge_model}` | "
        f"`max_loop_count={agent.max_loop_count}` | `top_k={top_k}` | "
        f"`initial_top_k={_INITIAL_TOP_K}`",
        "",
        "## Aggregate",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    for k in _RECALL_CUTOFFS:
        lines.append(
            f"| retrieval recall@{k} | {mean([r.retrieval_recall[k] for r in rows]):.2f} |"
        )
    lines += [
        f"| agent-loop evidence recall | {mean([r.loop_recall for r in rows]):.2f} |",
        f"| Ragas faithfulness | {_fmt(_average([r.faithfulness for r in rows]))} |",
        f"| Ragas context_recall | {_fmt(_average([r.context_recall for r in rows]))} |",
        f"| mean passes | {mean([float(r.iterations) for r in rows]):.2f} |",
        "",
        "## By category",
        "",
        "| Category | n | recall@5 | loop recall | faithfulness | context_recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category in dict.fromkeys(r.item.category for r in rows):
        group = [r for r in rows if r.item.category == category]
        lines.append(
            f"| `{category}` | {len(group)} | "
            f"{mean([r.retrieval_recall[5] for r in group]):.2f} | "
            f"{mean([r.loop_recall for r in group]):.2f} | "
            f"{_fmt(_average([r.faithfulness for r in group]))} | "
            f"{_fmt(_average([r.context_recall for r in group]))} |"
        )
    header = " | ".join(f"R@{k}" for k in _RECALL_CUTOFFS)
    lines += [
        "",
        "## Per question",
        "",
        f"| Category | Question | {header} | Loop recall | Passes | Faithfulness | Ctx recall |",
        f"|---|---|{'---:|' * len(_RECALL_CUTOFFS)}---:|---:|---:|---:|",
    ]
    for r in rows:
        recalls = " | ".join(f"{r.retrieval_recall[k]:.2f}" for k in _RECALL_CUTOFFS)
        lines.append(
            f"| `{r.item.category}` | {r.item.question} | {recalls} | {r.loop_recall:.2f} | "
            f"{r.iterations} | {_fmt(r.faithfulness)} | {_fmt(r.context_recall)} |"
        )
    lines.append("")
    return "\n".join(lines)


async def _collect(
    items: list[_GoldItem],
    ingestion: IngestionSettings,
    agent: AgentSettings,
    *,
    collection_name: str,
    source_uri: str,
    top_k: int,
    reingest: bool,
) -> list[_Row]:
    """Retrieve and answer every gold question.

    Args:
        items: Gold questions.
        ingestion: Embedding and Qdrant settings.
        agent: Agent loop settings.
        collection_name: Qdrant collection holding the corpus.
        source_uri: Corpus source to ingest when the collection is missing.
        top_k: Chunks per loop pass.
        reingest: Whether to rebuild the collection first.

    Returns:
        One populated row per gold question.
    """
    qdrant = AsyncQdrantClient(url=ingestion.qdrant_url)
    rows: list[_Row] = []
    try:
        async with (
            httpx.AsyncClient(
                base_url=ingestion.ollama_url, timeout=ingestion.embedding_timeout_seconds
            ) as embed_client,
            httpx.AsyncClient(
                base_url=agent.ollama_url, timeout=agent.llm_timeout_seconds
            ) as llm_client,
        ):
            embedder = OllamaEmbedder(
                embed_client,
                model=ingestion.embedding_model,
                batch_size=ingestion.embedding_batch_size,
            )
            vector_store = QdrantVectorStore(qdrant, embedder, collection_name)
            await _ensure_validation_corpus(
                qdrant,
                embedder,
                vector_store,
                ingestion,
                collection_name,
                source_uri,
                reingest=reingest,
            )
            langfuse = _create_langfuse_client()
            retrieval = RetrievalService(
                embedder=embedder,
                vector_store=vector_store,
                reranker=FastEmbedReranker(model_name=_DEFAULT_RERANKER_MODEL),
                langfuse_client=langfuse,
            )
            llm = OllamaLLM(llm_client, model=agent.llm_model, think=agent.llm_think)
            for idx, item in enumerate(items, start=1):
                _logger.info(f"[{idx}/{len(items)}] ({item.category}) {item.question}")
                row = _Row(item=item)
                ranked = await retrieval.retrieve(
                    Query(text=item.question),
                    initial_top_k=_INITIAL_TOP_K,
                    final_top_k=max(_RECALL_CUTOFFS),
                )
                row.retrieval_recall = {
                    k: recall_at_k(ranked, item.evidence, k) for k in _RECALL_CUTOFFS
                }
                synthesizer = _RecordingSynthesizer(llm)
                loop = AgenticLoopService(
                    retrieval_service=retrieval,
                    grader=RelevanceGrader(llm),
                    rewriter=QueryRewriter(llm),
                    synthesizer=synthesizer,
                    settings=agent,
                    langfuse_client=langfuse,
                )
                try:
                    response = await loop.ask(AskRequest(query=item.question, top_k=top_k))
                except (LLMError, ValueError) as exc:
                    _logger.error(f"Skipping question after failure: {exc}")
                    continue
                row.answer = response.answer
                row.iterations = response.iterations_taken
                row.contexts = [chunk.text for chunk in synthesizer.chunks]
                row.loop_recall = evidence_hit_rate(synthesizer.chunks, item.evidence)
                rows.append(row)
            langfuse.flush()
    finally:
        await qdrant.close()
    return rows


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluate_ragas",
        description="Evaluate the agentic RAG pipeline with Ragas and recall@k.",
    )
    parser.add_argument("--source", default=_DEFAULT_SOURCE_URI)
    parser.add_argument("--collection", default=_DEFAULT_COLLECTION)
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--judge-model", default=_DEFAULT_JUDGE_MODEL)
    parser.add_argument("--top-k", type=int, default=_DEFAULT_TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N items.")
    parser.add_argument("--reingest", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Ragas evaluation.

    Args:
        argv: Optional command line arguments.

    Returns:
        Exit code (0 on success, 1 on failure).
    """
    setup_logging()
    args = _parse_args(argv)
    agent = AgentSettings()
    items = _load_dataset(args.dataset)[: args.limit]
    try:
        rows = asyncio.run(
            _collect(
                items,
                IngestionSettings(),
                agent,
                collection_name=args.collection,
                source_uri=args.source,
                top_k=args.top_k,
                reingest=args.reingest,
            )
        )
        _score_with_ragas(rows, args.judge_model, agent.ollama_url)
    except Exception as exc:
        _logger.error(f"Evaluation failed: {exc}")
        return _EXIT_FAILURE
    report = _render_report(
        rows,
        agent=agent,
        judge_model=args.judge_model,
        top_k=args.top_k,
        source_uri=args.source,
    )
    _logger.info(f"\n{report}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        _logger.info(f"Wrote Ragas evaluation report to {args.output}")
    return _EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
