#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

QDRANT_URL="${RAG_QDRANT_URL:-http://localhost:6333}"
OLLAMA_URL="${RAG_OLLAMA_URL:-http://localhost:11434}"
API_PORT="${E2E_API_PORT:-8765}"

curl -fsS "$QDRANT_URL/collections" >/dev/null || { echo "Qdrant not reachable at $QDRANT_URL (run: just qdrant-up)" >&2; exit 1; }
curl -fsS "$OLLAMA_URL/api/tags" >/dev/null || { echo "Ollama not reachable at $OLLAMA_URL (run: ollama serve)" >&2; exit 1; }

export RAG_QDRANT_COLLECTION="e2e_$$"
export RAG_API_PORT="$API_PORT"
export RAG_API_URL="http://127.0.0.1:$API_PORT"

mkdir -p e2e/output
uv run uvicorn agentic_rag_copilot.api:create_app --factory --port "$API_PORT" >e2e/output/api.log 2>&1 &
api_pid=$!
cleanup() {
    kill "$api_pid" 2>/dev/null || true
    curl -fsS -X DELETE "$QDRANT_URL/collections/$RAG_QDRANT_COLLECTION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 60); do
    curl -fsS "$RAG_API_URL/health" >/dev/null 2>&1 && break
    kill -0 "$api_pid" 2>/dev/null || { echo "API died; see e2e/output/api.log" >&2; exit 1; }
    sleep 1
done

uv run python e2e/e2e_api.py --output e2e/output/report.md
