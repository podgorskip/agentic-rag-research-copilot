# ADR-007: Evaluation with Ragas, Deterministic recall@k and a Local Judge

**Date**: 2026-11-30

## Context

Milestones 03-05 validated retrieval ranking and the agentic loop by inspecting traces. Milestone 06 needs a
repeatable, quantitative quality report covering **faithfulness** (is the answer supported by what was retrieved?)
and **recall@k** (did retrieval surface the evidence?), without paid APIs or external services beyond the local
stack (Ollama + Qdrant).

## Decision

1. **Ragas for LLM-judged metrics**: `faithfulness` and `context_recall` are computed with Ragas
   (`ragas.evaluate`) over `SingleTurnSample`s built from the agent's real final answer and the exact chunks the
   synthesizer received (captured by a recording `AnswerSynthesizer` subclass), so the score reflects what the user
   saw.
2. **Deterministic recall@k, owned by the project**: each gold question in `eval/ragas_dataset.json` lists the
   *evidence groups* (alternative verbatim phrasings of one required fact) taken from the paper. `recall@k` is the
   fraction of groups found, after normalization (NFKC, case, punctuation and PDF hyphenation removed), in the top-k
   reranked chunks. The same hit-rate is applied to the loop's accumulated chunks ("agent-loop evidence recall").
   The pure logic lives in `agentic_rag_copilot.evaluation` and is fully unit-tested. An LLM judge is a poor
   instrument for recall@k because it is slow, non-deterministic and unable to tell *rank*.
3. **Local judge, separate from the generator**: the judge defaults to `qwen2.5:7b` (more reliable JSON output
   than the `llama3.2` generator) through `langchain-ollama`, with temperature 0 and one worker to avoid timeouts
   on a single local GPU.
4. **Optional dependency, script entry point**: Ragas and LangChain-Ollama live in the `eval` extra so the
   runtime image stays small; the harness is `scripts/evaluate_ragas.py` (`just evaluate`), consistent with the
   `validate-*` scripts. A failing question is logged and skipped rather than aborting the run.
5. **Corpus reuse**: the harness evaluates the Milestone 03 corpus (Lewis et al., 2020) so results are comparable
   to earlier reports.

## Consequences

- **Benefits**: a single command yields a reproducible Markdown report; recall numbers are exact and reviewable
  (the evidence phrases are in the dataset); judge and generator can be swapped independently.
- **Trade-offs**: Ragas scores depend on the judge model and are noisy with small local models, so they should be
  compared only between runs using the same judge; evidence phrases couple the gold set to the exact PDF text; the
  12-question set is small, so category-level numbers are indicative, not statistically significant.
- **Not covered**: answer relevancy / correctness against a reference (needs embeddings and a stronger judge),
  multi-document corpora, and HTML sources.
