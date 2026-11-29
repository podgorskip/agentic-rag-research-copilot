# ADR-006: HTTP API, SSE Streaming & Error Handling Contract

**Date**: 2026-11-29

## Context

Milestone 05 exposes `IngestionPipeline` and `AgenticLoopService` over HTTP for both non-streaming clients and the
Streamlit UI. We needed a clean design for service lifecycle, unidirectional streaming, request size limits, and uniform
error responses without leaking internal details or stack traces.

## Decision

1. **App Factory + Lifespan DI (`create_app`)**:
    - `create_app(...)` constructs the FastAPI app with zero import-time side effects, initializes shared
      adapters/services once in `lifespan`, stores them on `app.state`, injects them via `Depends(...)` in
      `api/_dependencies.py`, and closes owned clients on shutdown.
    - Optional keyword-only leaf adapter overrides (`qdrant_client`, `embedder`, `llm`, `reranker`) allow integration
      tests to exercise the real wiring deterministically without external services.

2. **SSE over WebSockets**:
    - `POST /ask/stream` uses Starlette's `StreamingResponse` (`text/event-stream`, `Cache-Control: no-cache`,
      `X-Accel-Buffering: no`) because progress streaming is strictly server-to-client, requires no extra dependencies,
      works over standard `POST`, and closes the underlying async generator on client disconnect.

3. **Single State Machine (`ask` + `ask_stream`)**:
    - `AgenticLoopService._stream_events` is the single Rewrite -> Retrieve -> Grade -> Generate state machine.
      `ask_stream()` emits `AgentEvent` frames (and a terminal `error` event on failure); `ask()` consumes the same
      generator and re-raises on failure.

4. **Uniform `{"detail": str}` Error Contract & Request Caps**:
    - Every error response returns `ErrorResponse` (`{"detail": str}`) with tracebacks suppressed.
    - Request size caps: `RAG_API_MAX_UPLOAD_BYTES` (default 50 MiB) on `/ingest` multipart uploads; a fixed 64 KiB cap
      via pure ASGI middleware on `POST /ask` and `POST /ask/stream`.
    - OpenAPI schemas are generated code-first from FastAPI route decorators and Pydantic models.

| Route              | Success                                                                          | Error Statuses                                                                                                |
|--------------------|----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| `GET /health`      | `200` (`{"status": "ok", "qdrant": bool, "ollama": bool}`)                       | `500`                                                                                                         |
| `POST /ingest`     | `201` (`IngestResponse`)                                                         | `413` (> `max_upload_bytes`), `422` (validation / `IngestionError`), `503` (backend unavailable), `500`       |
| `POST /ask`        | `200` (`AskResponse`)                                                            | `413` (> 64 KiB), `422` (validation), `502` (invalid synthesis), `503` (`LLMError` / `EmbeddingError`), `500` |
| `POST /ask/stream` | `200` (`text/event-stream`: `AgentEvent` frames + `done`, or `error` then close) | `413` (> 64 KiB), `422` (validation), `500`                                                                   |

## Consequences

- **Benefits**: Single loop state machine, code-first OpenAPI docs without drift, and a strict `{"detail": str}`
  contract so the UI never receives tracebacks.
- **Trade-offs**: Normalizing FastAPI's `422` list into a single string favors UI simplicity over structured field
  paths; mid-stream `/ask/stream` errors arrive as `event: error` frames after `200` headers are flushed.
