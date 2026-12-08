set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# Show available commands
default:
    @just --list

# Install Python and project dependencies
install:
    uv python install
    uv sync --extra dev --extra ui

# Run type checking with pyright
typecheck:
    uv run pyright

# Run tests with pytest
test:
    uv run pytest

# Run unit tests only
test-unit:
    uv run pytest tests/unit --no-cov

# Run integration tests (excluding live Ollama tests)
test-integration:
    uv run pytest tests/integration -m "not ollama" --no-cov

# Run deterministic end-to-end API tests
test-e2e:
    uv run pytest tests/integration/api/test_end_to_end.py -m "not ollama" -v --no-cov

# Run tests that require a live local Ollama server
test-ollama:
    uv run pytest -m ollama -v --no-cov

# Lint code with ruff
lint:
    uv run ruff check src tests

# Format code with ruff
format:
    uv run ruff format src tests

# Check code formatting without modifying
format-check:
    uv run ruff format --check src tests

# Run all checks (lint, format-check, typecheck, test)
check: lint format-check typecheck test

# Run the HTTP API (FastAPI) with auto-reload for development
run-api:
    uv run uvicorn agentic_rag_copilot.api:create_app --factory --reload

# Run the Streamlit UI (uses the optional 'ui' dependency group)
ui:
    cd src/agentic_rag_copilot/ui && uv run --extra ui streamlit run app.py

# Start Qdrant, FastAPI backend, and Streamlit UI together locally
[windows]
dev: qdrant-up
    $api = Start-Process -FilePath uv -ArgumentList 'run','uvicorn','agentic_rag_copilot.api:create_app','--factory','--reload' -NoNewWindow -PassThru; \
    try { Push-Location src/agentic_rag_copilot/ui; uv run --extra ui streamlit run app.py } \
    finally { Pop-Location; if ($api -and -not $api.HasExited) { taskkill /T /F /PID $api.Id 2>$null | Out-Null } }

# Start Qdrant, FastAPI backend, and Streamlit UI together locally
[unix]
dev: qdrant-up
    #!/usr/bin/env sh
    set -eu
    uv run uvicorn agentic_rag_copilot.api:create_app --factory --reload &
    api_pid=$!
    trap 'kill "$api_pid" 2>/dev/null || true' EXIT INT TERM
    cd src/agentic_rag_copilot/ui
    uv run --extra ui streamlit run app.py

# Ingest sources using rag-ingest
ingest +sources:
    uv run rag-ingest {{sources}}

# Compare Dense vs. Hybrid vs. Reranked retrieval quality
validate-retrieval *args:
    uv run python scripts/validate_retrieval.py {{args}}

# Run the agentic loop over the validation queries (e.g. --category multi_hop)
validate-agent *args:
    uv run python scripts/validate_agentic_loop.py {{args}}

# Full-stack e2e: API + Qdrant + Ollama, ingest sample PDFs, ask and stream answers
e2e:
    ./e2e/run.sh

# Retrieval-only benchmark (PDFs + Wikipedia pages)
e2e-retrieval:
    ./e2e/run_retrieval.sh

# Start Qdrant vector database
qdrant-up:
    docker compose up -d --wait qdrant

# Stop Qdrant vector database
qdrant-down:
    docker compose down

# View Qdrant logs
qdrant-logs:
    docker compose logs -f qdrant

# Ragas evaluation (faithfulness, context recall, recall@k) of the agentic pipeline
evaluate *args:
    uv run --extra eval python scripts/evaluate_ragas.py {{args}}
