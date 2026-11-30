#!/usr/bin/env bash
# Retrieval-only benchmark over the sample PDFs and three Wikipedia pages (no API involved).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv run python e2e/e2e_ingestion.py \
    e2e/data/paper-01.pdf e2e/data/paper-02.pdf e2e/data/paper-03.pdf \
    "https://en.wikipedia.org/wiki/Python_(programming_language)" \
    "https://en.wikipedia.org/wiki/Inheritance_(object-oriented_programming)" \
    "https://en.wikipedia.org/wiki/ChatGPT" \
    --collection e2e_ingestion \
    --reingest \
    --queries-file e2e/queries.json \
    --output e2e/output/report_retrieval.md
