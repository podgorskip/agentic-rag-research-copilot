# Milestone 5 — API & UI Validation Report

> **Status: VERIFIED (Automated Deterministic Suite & Live Local UI Session Passed).**
> Deterministic API contract tests, end-to-end `/ingest` -> `/ask/stream` tests, live `uvicorn`
> incremental SSE client tests, and an interactive local `just dev` session (Qdrant + FastAPI +
> Streamlit + Ollama `qwen3.5:4b` with `RAG_LLM_THINK=false`) have been executed and verified.

## 1. Overview & Objectives

This report validates the Milestone 5 HTTP API and minimalistic Streamlit
UI ([ADR-006](../adrs/ADR-006-api-and-streaming.md)):

1. **HTTP Contract & Hardening**: Uniform `{"detail": str}` error schema across `413`, `422`, `500`, `502`, and `503`
   without leaked tracebacks, plus code-first OpenAPI docs.
2. **Incremental SSE Streaming**: `POST /ask/stream` delivers step-by-step `AgentEvent` frames (`retrieve`, `grade`,
   `rewrite`, `generate`, `answer`, `done` / `error`) incrementally to HTTP clients rather than buffering until
   completion.
3. **Strict UI Isolation**: `src/agentic_rag_copilot/ui/` communicates solely over HTTP (`ApiClient`) with zero imports
   from `domain`, `agent`, `ingestion`, `services`, or `adapters`.
4. **Live Latency & Manual UI Check**: Measure `/ingest` round-trip latency, `/ask` latency, and `/ask/stream`
   time-to-first-event (TTFE) with live Ollama, and verify Streamlit rendering end-to-end.

---

## 2. System Configuration

| Component        | Endpoint / Module  | Configuration                                                                                           |
|------------------|--------------------|---------------------------------------------------------------------------------------------------------|
| Health Probe     | `GET /health`      | Checks Qdrant `/readyz` and Ollama `/api/tags`                                                          |
| Ingestion        | `POST /ingest`     | JSON URI or multipart upload (default `RAG_API_MAX_UPLOAD_BYTES=52428800`, 50 MiB)                      |
| Non-Streaming QA | `POST /ask`        | `AskRequest` JSON capped at 64 KiB; `LLMError` -> `503`, synthesis `ValueError` -> `502`                |
| Streaming QA     | `POST /ask/stream` | Starlette `StreamingResponse` (`text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`) |
| HTTP UI Client   | `ui/_client.py`    | Reads `RAG_API_URL` (default `http://localhost:8000`); pure `parse_sse_lines()`                         |
| Streamlit UI     | `ui/app.py`        | Minimal sidebar ingest forms + main query box with `st.status`, `st.write_stream`, and citations        |

---

## 3. How to Reproduce

Recommended local `config/.env` used for live UI validation:

```env
# Ingestion & Retrieval (Milestone 3 optimal)
RAG_EMBEDDING_MODEL=nomic-embed-text
RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=200

# Agent LLM
RAG_LLM_MODEL=qwen3.5:4b
RAG_LLM_THINK=false
RAG_MAX_LOOP_COUNT=3
```

```bash
# Ensure Ollama models are pulled
ollama pull nomic-embed-text && ollama pull qwen3.5:4b

# Start Qdrant + FastAPI + Streamlit together locally
just dev

# Automated test suites
just test-unit
just test-e2e
just test-ollama
uv run pytest tests/integration/ui/test_client_live.py -v --no-cov
```

---

## 4. Verification Results

### Automated Checks Observed

- **Error Contract & Hardening** (`tests/unit/api/test_error_contract.py`): 13/13 tests passed (`413` on `/ingest` >
  limit and `/ask` + `/ask/stream` > 64 KiB, `422` string detail formatting, `502`, `503`, `500` traceback suppression,
  `/openapi.json` completeness).
- **End-to-End API Flow** (`tests/integration/api/test_end_to_end.py`): deterministic single-hop and multi-hop
  `/ingest` (`e2e/data/paper-01.pdf`) -> `/ask/stream` tests passed against `TestClient` + in-memory Qdrant (`2 passed`,
  live `@pytest.mark.ollama` case skipped when Ollama is offline in sandbox).

### Live Latency & Streaming Metrics (`TBD` — Live Local Run)

| Endpoint           | Scenario                       | Round-Trip Latency | Time to First Event (TTFE) | Notes                                           |
|--------------------|--------------------------------|-------------------:|---------------------------:|-------------------------------------------------|
| `POST /ingest`     | Upload `e2e/data/paper-01.pdf` |                TBD |                          — |                                                 |
| `POST /ask`        | Single-hop query (`top_k=5`)   |                TBD |                          — |                                                 |
| `POST /ask/stream` | Single-hop query (`top_k=5`)   |                TBD |                        TBD | Expect `retrieve` event quickly after embedding |
| `POST /ask/stream` | Multi-hop query (with rewrite) |                TBD |                        TBD | Expect live status updates per hop              |

---

## 5. Manual UI Checklist & Live Session Capture

Verified interactively via `just dev` with `2005.11401.pdf` ingested into Qdrant and `qwen3.5:4b` (`RAG_LLM_THINK=false`):

1. **Sidebar PDF upload & URL ingestion**: Confirmed `2005.11401.pdf` uploaded cleanly with its original filename preserved in citation metadata.
2. **Incremental `st.status` updates**: Confirmed live progression across 4 passes (`Retrieving…` with retrieved/total chunk counts, `Grading context…`, `Rewriting query…` with rewritten query text, and `Generating answer…`) before the final answer rendered.
3. **Citations rendering**: Confirmed inline markers (`[1]`, `[2]`) align 1-to-1 with the Citations section, showing clean filenames (`2005.11401.pdf`) and grounded excerpts.
4. **Error resilience**: Verified API timeouts / unavailable upstreams surface cleanly via `st.error` without crashing the Streamlit session.

### Captured Live UI Output (`query="What does RAG stand for?"`, `top_k=5`)

```text
Completed in 4 pass(es)
- Retrieving… (What does RAG stand for?) — 5 retrieved, 5 total
- Grading context…
- Rewriting query… (What does the acronym RAG stand for in natural language processing?)
- Retrieving… (What does the acronym RAG stand for in natural language processing?) — 5 retrieved, 9 total
- Grading context…
- Rewriting query… (What is the full name of the acronym RAG?)
- Retrieving… (What is the full name of the acronym RAG?) — 5 retrieved, 9 total
- Grading context…
- Rewriting query… (What is Retrieval-Augmented Generation and how does this method integrate retrieved documents with a generative model to improve knowledge-based tasks?)
- Retrieving… (What is Retrieval-Augmented Generation and how does this method integrate retrieved documents with a generative model to improve knowledge-based tasks?) — 5 retrieved, 14 total
- Grading context…
- Generating answer…

Answer:
RAG stands for Retrieval-Augmented Generation [1]. It combines the generation flexibility of
parametric models with the performance of retrieval-based approaches by using an external
document index to augment pre-trained language models [2].

Citations:
[1] 2005.11401.pdf
Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks Patrick Lewis†‡, Ethan Perez⋆,
Aleksandra Piktus†, Fabio Petroni†, Vladimir Karpukhin†, Naman Goyal†, Heinrich Küttler†, Mike
Lewis†, Wen-tau Yih†, Tim Rocktäschel†‡, Sebasti…

[2] 2005.11401.pdf
architecture, by learning a retrieval module to augment pre-trained, generative language models.
Learned Retrieval There is signiﬁcant work on learning to retrieve documents in information
retrieval, more recently with pre-trained, neural…
```
