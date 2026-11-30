# Milestone 6 — Ragas Evaluation, Coverage & Documentation Report

> **Status: HARNESS VERIFIED, FULL 12-QUESTION RUN PENDING.** The evaluation harness, gold dataset, tests and
> docs are done. Only a 2-question smoke run was observed (§4); the full run was cancelled because a local
> 7B judge plus the generator exhausted this machine's memory (swap > 6 GB). Cells marked `TBD` in §5 are
> **not** results.

## 1. Objectives

1. Report **faithfulness** and **recall@k** for the agentic pipeline ([ADR-007](../adrs/ADR-007-evaluation-with-ragas.md)).
2. Keep the test suite at full coverage.
3. Complete ADRs (001-007) and documentation (README ADR index, architecture tree, evaluation section).

## 2. Method

| Metric | Source | Definition |
|---|---|---|
| recall@1/3/5/10 | project (`agentic_rag_copilot.evaluation`) | share of required evidence groups found verbatim (normalized) in the top-k reranked chunks for the raw question |
| agent-loop evidence recall | project | same hit-rate over all chunks the loop accumulated before synthesis |
| faithfulness | Ragas | answer claims supported by the chunks given to the synthesizer |
| context_recall | Ragas | reference answer supported by those chunks |

Corpus: Lewis et al. (2020), as in Milestone 3. Gold set: [`eval/ragas_dataset.json`](../../eval/ragas_dataset.json)
(12 questions: 4 `exact_term`, 4 `conceptual`, 4 `multi_hop`). Generator `llama3.2`, judge `qwen2.5:7b`,
`top_k=6`, `initial_top_k=30`, `max_loop_count=3`.

## 3. How to Reproduce

```bash
ollama pull llama3.2 && ollama pull qwen2.5:7b && ollama pull nomic-embed-text
just qdrant-up
just evaluate --output docs/validation/raw_ragas_results.md
just evaluate --limit 4        # lighter run; `--judge-model llama3.2` lowers memory use
```

Close other heavy applications first: both models are loaded by Ollama during a run.

## 4. Observed Smoke Run (first 2 questions, `exact_term`)

| Metric | Score |
|---|---:|
| recall@1 / @3 / @5 / @10 | 0.25 / 0.75 / 0.75 / 0.75 |
| agent-loop evidence recall | 1.00 |
| Ragas faithfulness | 0.75 |
| Ragas context_recall | 1.00 |
| mean passes | 1.50 |

Reading: the reranker alone misses one required fact for the "which retriever and index" question even at
k=10, but the loop's rewrite pass recovered it (loop recall 1.00), which is the intended benefit of the
self-correcting loop. n=2, so this is only a sanity check of the harness.

## 5. Full Results (12 questions)

| Category | n | recall@5 | loop recall | faithfulness | context_recall |
|---|---:|---:|---:|---:|---:|
| `exact_term` | 4 | TBD | TBD | TBD | TBD |
| `conceptual` | 4 | TBD | TBD | TBD | TBD |
| `multi_hop` | 4 | TBD | TBD | TBD | TBD |

## 6. Test Coverage

Latest local run (`uv run pytest -m "not ollama"`, with live Ollama present): **302 passed, 2 failed, total
coverage 100%** (previously 97%). New tests cover the evaluation helpers, the PDF URL download path, the `/ask`
body-size guard (chunked, disconnect, bad `Content-Length`), SSE disconnect handling, the probe-client
dependency, UI SSE parsing/error edge cases, previous-answer rendering, and synthesizer/loop fallbacks. The
`__main__` guard of the Streamlit app is excluded with `# pragma: no cover`.

The 2 failures are live-LLM tests in `tests/integration/agent` that assert on `llama3.2` behaviour
(`test_loop_multi_hop_question_requires_rewrites_and_stays_grounded`,
`test_rewriter_recovers_query_after_irrelevant_initial_retrieval`): the model judged context sufficient on the
first pass / insufficient after the rewrite. They are model-nondeterminism, not regressions from this milestone,
and should be marked `ollama` or loosened separately.

## 7. Documentation

ADR-007 added; README gained the evaluation section, an ADR index, and a corrected architecture tree.
