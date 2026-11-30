# Agentic RAG Research Copilot

An autonomous multi-source Q&A agent over research papers (arXiv PDFs) and documentation sites.
The system implements a **self-correcting agentic loop**: retrieves context, grades relevance,
rewrites queries when needed, and attributes every answer with precise source citations.

## Stack

| Layer | Component | Default |
|---|---|---|
| Ingestion | PDF/HTML parsing & chunking | `PyMuPDF`, `trafilatura` |
| Retrieval | Hybrid vector + keyword search + reranking | `Qdrant`, `jina-reranker-v2` |
| Agent | Query rewriting, relevance grading, self-correction | Plain Python / `LangGraph` |
| Generation | Answer synthesis with inline citations | `Ollama` (local), `OpenAI` |
| API | Async REST endpoints | `FastAPI` |
| UI | Query interface with streaming | `Streamlit` |

## Prerequisites

- [uv](https://docs.astral.sh/uv/) ≥ 0.4
- Python 3.12 (managed by uv)
- [just](https://github.com/casey/just) (optional, for task runner)
- Qdrant running locally: `docker run -p 6333:6333 qdrant/qdrant`
- Ollama running locally (or set `RAG_LLM_PROVIDER=openai`)

## One-command setup

```bash
git clone <repo-url> && cd agentic-rag-copilot
./scripts/install.sh   # apt packages, Docker, uv, just, Ollama (+ models), deps, Qdrant, config/.env
just dev               # API on :8000, Streamlit UI on :8501
just e2e               # full-stack check: ingest sample PDFs, ask + stream answers
```

Re-login after the first run if Docker was just installed, so `docker` works without `sudo`.

## Quickstart & Development Setup (manual)

1. **Install dependencies (including development and UI tools):**
```bash
uv sync --extra dev --extra ui
```

2. **Start the local Qdrant instance** (requires Docker):
```bash
just qdrant-up 
```
Qdrant is exposed on `http://localhost:6333` (REST) and `localhost:6334` (gRPC). Data is persisted in the
`qdrant_storage` Docker volume. Stop it with `just qdrant-down` and follow its logs with `just qdrant-logs`.

3. **Configure the environment (optional):** copy `config/.env.example` to `config/.env` to override ports, the Qdrant image
   version, or `RAG_QDRANT_URL`.

## Ingesting Documents

Pull the embedding model once, with Qdrant and Ollama running:

```bash
ollama pull nomic-embed-text
```

Then pass any mix of local PDF files and HTML page URLs:

```bash
uv run rag-ingest paper.pdf https://docs.example.org/guide
# or: just ingest paper.pdf https://docs.example.org/guide
```

A source that fails is reported and the rest still run. The exit code is `0` if everything was ingested, `1` if
any source failed and `2` if the configuration is invalid. Settings are listed in `config/.env.example`.

### Ingesting via the HTTP API

Start the API (`just run-api`, listening on `http://127.0.0.1:8000`), then either send a URI as JSON:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"source_uri": "https://docs.example.org/guide", "source_type": "html"}'
```

or upload a PDF as multipart form data (the file must be 50 MiB or smaller by default):

```bash
curl -X POST http://127.0.0.1:8000/ingest -F 'file=@paper.pdf;type=application/pdf'
```

Both return `201` with `{"document_id": ..., "chunks_created": ...}`. Ingesting the same file twice keeps the same `document_id` and does not duplicate chunks.

## Validating Retrieval Quality

With Qdrant and Ollama running (`nomic-embed-text` pulled), you can run the standalone retrieval benchmark against Lewis et al. (2020) (*arXiv:2005.11401*, cached under `.cache/validation/`):

```bash
just validate-retrieval --output docs/validation/raw_results.md
```

This compares **Dense-only**, **Hybrid (Dense + BM25)**, and **Hybrid + Reranked** rankings across 12 curated queries (`exact_term`, `conceptual`, `multi_hop`). See [`docs/validation/milestone_3_retrieval_quality.md`](docs/validation/milestone_3_retrieval_quality.md) for the Milestone 3 evaluation report and parameter choices.

## Validating the LLM Adapter

The `OllamaLLM` adapter has unit tests that mock the HTTP transport and run without any external
service. A separate integration suite exercises it against a **real** local Ollama instance:

```bash
ollama pull llama3.2  # or set RAG_LLM_MODEL to a model you already have pulled
uv run pytest tests/integration/adapters/llm -v
```

These tests are skipped automatically (not failed) when Ollama isn't reachable at
`RAG_OLLAMA_URL`, so the rest of the suite stays green on machines without it installed.

## Validating the Agentic Loop

`AgenticLoopService` (`agent/_loop.py`) runs the self-correcting Retrieve -> Grade -> Rewrite
loop and then synthesizes a cited answer. With Qdrant and Ollama running (`nomic-embed-text` and
the `RAG_LLM_MODEL` model pulled):

```bash
ollama pull llama3.2
# End-to-end integration tests (in-memory Qdrant; needs .cache/validation/2005.11401.pdf,
# which `just validate-retrieval` downloads on first run)
uv run pytest tests/integration/agent -v
# Per-query rewrite cycles, grader verdicts and citations for the multi_hop queries
just validate-agent --category multi_hop --reingest --output docs/validation/raw_agent_results.md
```

`--reingest` is only needed once, so that chunks carry `source_uri` metadata used by citations.
`RAG_MAX_LOOP_COUNT` caps the number of rewrites (a request makes at most `max_loop_count + 1`
retrieve/grade passes). See [`docs/validation/milestone_4_agentic_loop.md`](docs/validation/milestone_4_agentic_loop.md)
and [ADR-005](docs/adrs/ADR-005-agentic-loop.md).

## Evaluating Answer Quality (Ragas)

With Qdrant and Ollama running (`llama3.2` and the judge `qwen2.5:7b` pulled), score the whole pipeline on the 12 gold
questions in [`eval/ragas_dataset.json`](eval/ragas_dataset.json):

```bash
ollama pull qwen2.5:7b
just evaluate --output docs/validation/raw_ragas_results.md   # uses the optional `eval` extra
```

It reports deterministic **recall@k** (1/3/5/10), the agent loop's evidence recall, and Ragas **faithfulness** and
**context recall**. See [`docs/validation/milestone_6_ragas_evaluation.md`](docs/validation/milestone_6_ragas_evaluation.md)
and [ADR-007](docs/adrs/ADR-007-evaluation-with-ragas.md).

## API & UI

Run Qdrant, the FastAPI backend, and the Streamlit UI together in one command (ensure Ollama is running with `nomic-embed-text` and `RAG_LLM_MODEL` pulled):

```bash
just dev
```

Or run each component separately:

```bash
# 1. Start Qdrant
just qdrant-up

# 2. Start the HTTP API (http://127.0.0.1:8000, Swagger UI at /docs)
just run-api

# 3. Start the Streamlit UI (talks strictly over HTTP; override URL via RAG_API_URL)
just ui
```

Example `curl` calls for ingestion, JSON Q&A, and Server-Sent Events streaming:

```bash
# Ingest a PDF via multipart upload
curl -X POST http://127.0.0.1:8000/ingest -F 'file=@e2e/data/paper-01.pdf;type=application/pdf'

# Ask and wait for the complete JSON response
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "What is Retrieval-Augmented Generation?", "top_k": 5}'

# Stream step-by-step progress events + cited answer over SSE
curl -N -X POST http://127.0.0.1:8000/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "What is Retrieval-Augmented Generation?", "top_k": 5}'
```

Dedicated test runners in `justfile`:

```bash
just test-unit         # Fast unit tests only
just test-integration  # Deterministic integration tests (no live Ollama required)
just test-e2e          # End-to-end /ingest -> /ask/stream API tests
just test-ollama       # Live-Ollama integration and E2E tests (-m ollama)
```

See [ADR-006](docs/adrs/ADR-006-api-and-streaming.md) and [`docs/validation/milestone_5_api_ui.md`](docs/validation/milestone_5_api_ui.md).

## Code Quality, Typechecking & Testing

The repository enforces strict engineering standards in CI:

* **Strict Typing:** Checked via `pyright` in strict mode.
* **Linting & Formatting:** Managed via `ruff`.
* **Testing & Coverage Gate:** `pytest` with mocked LLM/adapter unit tests and an **80%+ minimum test coverage gate** (the suite currently sits at ~100%).

### Manual Commands

```bash
# Auto-fix lint issues and format code
uv run ruff check --fix .
uv run ruff format .

# Run strict static type checking
uv run pyright

# Run unit & integration test suite with 80%+ coverage gate
uv run pytest
```

## Architecture Overview

The codebase follows Domain-Driven Design (`Domain` → `Adapters` → `API`), where external integrations are abstracted behind Python `Protocol` interfaces:

```text
src/agentic_rag_copilot/
├── domain/          # Pure business models (Pydantic) & Protocol interfaces
│   ├── models/      # Entities (Document, Chunk, Query, Citation), AgentState, API schemas
│   └── protocols/   # Abstract contracts (LLM, VectorStore, Embedder, Reranker, Loaders)
├── adapters/        # Concrete implementations (Qdrant, Ollama, FastEmbed, PyMuPDF, trafilatura)
├── ingestion/       # Ingestion pipeline, settings and `rag-ingest` CLI
├── services/        # RetrievalService: hybrid search + cross-encoder reranking
├── agent/           # Self-correcting loop (Rewrite -> Retrieve -> Grade -> Generate)
├── api/             # FastAPI app (/health, /ingest, /ask, /ask/stream)
├── ui/              # Streamlit UI, HTTP-only via ApiClient
└── evaluation/      # recall@k / evidence hit-rate helpers used by the Ragas harness
```

### Architecture Decision Records

| ADR | Topic |
|---|---|
| [ADR-001](docs/adrs/ADR-001-project-setup.md) | Project setup and tooling |
| [ADR-002](docs/adrs/ADR-002-core-models-and-protocols.md) | Core models and protocols |
| [ADR-003](docs/adrs/ADR-003-embeddings-and-ingestion-pipeline.md) | Embeddings and ingestion pipeline |
| [ADR-004](docs/adrs/ADR-004-hybrid-search-and-reranking.md) | Hybrid search and reranking |
| [ADR-005](docs/adrs/ADR-005-agentic-loop.md) | Agentic loop |
| [ADR-006](docs/adrs/ADR-006-api-and-streaming.md) | HTTP API, SSE streaming, error contract |
| [ADR-007](docs/adrs/ADR-007-evaluation-with-ragas.md) | Ragas evaluation and recall@k |

Validation reports live in [`docs/validation/`](docs/validation/) (milestones 3-6); coding conventions in
[`docs/quality-assurance.md`](docs/quality-assurance.md).

## Pre-Commit & PR Checklist

Before opening a Pull Request, ensure all items pass locally:

* [ ] **Dependencies synced:** `uv sync --extra dev`
* [ ] **Format & Lint:** `uv run ruff check --fix . && uv run ruff format --check .` passes with zero warnings.
* [ ] **Strict Types:** `uv run pyright` reports `0 errors, 0 warnings`.
* [ ] **Unit Tests & Coverage:** `uv run pytest` passes and total coverage remains **≥ 80%**.
* [ ] **Architecture Boundaries:** Domain modules (`src/agentic_rag_copilot/domain/`) do not import any third-party adapter SDKs.
* [ ] **Documentation:** Any significant architectural trade-offs are documented under `docs/adrs/`.
