#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

EMBEDDING_MODEL="${RAG_EMBEDDING_MODEL:-nomic-embed-text}"
LLM_MODEL="${RAG_LLM_MODEL:-llama3.2}"
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

log() { printf '\n==> %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

if ! grep -qi ubuntu /etc/os-release 2>/dev/null; then
    echo "This script targets Ubuntu; see README for manual setup on other systems." >&2
    exit 1
fi

log "Installing system packages"
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends ca-certificates curl git build-essential zstd

if ! have docker; then
    log "Installing Docker"
    curl -fsSL https://get.docker.com | $SUDO sh
fi
if ! docker info >/dev/null 2>&1; then
    $SUDO usermod -aG docker "$USER" || true
    DOCKER="$SUDO docker"
    echo "Added $USER to the 'docker' group; log out and back in to use docker without sudo."
else
    DOCKER="docker"
fi

if ! have uv; then
    log "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if ! have just; then
    log "Installing just"
    mkdir -p "$HOME/.local/bin"
    curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to "$HOME/.local/bin"
fi

if ! have ollama; then
    log "Installing Ollama"
    curl -fsSL https://ollama.com/install.sh | sh
fi
if ! curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
    log "Starting Ollama"
    if have systemctl && systemctl is-system-running >/dev/null 2>&1; then
        $SUDO systemctl enable --now ollama
    else
        nohup ollama serve >/tmp/ollama.log 2>&1 &
    fi
    for _ in $(seq 1 30); do
        curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1 && break
        sleep 1
    done
fi

log "Pulling models ($EMBEDDING_MODEL, $LLM_MODEL)"
ollama pull "$EMBEDDING_MODEL"
ollama pull "$LLM_MODEL"

log "Installing Python dependencies"
uv python install
uv sync --extra dev --extra ui

if [ ! -f config/.env ]; then
    cp config/.env.example config/.env
fi

log "Starting Qdrant"
$DOCKER compose up -d --wait qdrant

log "Pre-downloading the reranker model"
uv run python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder as T; list(T(model_name='jinaai/jina-reranker-v2-base-multilingual').rerank(query='warmup', documents=['warmup']))"

cat <<MSG

Setup complete. Start everything with:
    just dev        # API on :8000 and UI on :8501
Then run the end-to-end check with:
    just e2e
(If Docker was just installed, re-login first so 'docker' works without sudo.)
MSG
