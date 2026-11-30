"""Full-stack e2e check against a running API: ingest PDFs over HTTP, then ask and stream answers.

Exits non-zero on the first broken expectation so it can gate CI or a release.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Final

import httpx

from agentic_rag_copilot.ui._client import ApiClient, ApiClientError

_DATA_DIR: Final[Path] = Path(__file__).parent / "data"
_QUESTIONS: Final[tuple[str, ...]] = (
    "What does the study say about maintainability in Python programming?",
    "How is ChatGPT used to help students learn Python?",
)
_STEPS: Final[frozenset[str]] = frozenset({"retrieve", "grade", "rewrite", "generate"})


class E2EFailure(AssertionError):
    """An e2e expectation did not hold."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise E2EFailure(message)


def _run(base_url: str) -> list[str]:
    client = ApiClient(base_url, timeout=600.0)
    report = ["# API e2e report", ""]

    health = httpx.get(f"{base_url}/health", timeout=10.0)
    _check(health.is_success, f"/health returned {health.status_code}: {health.text}")

    for pdf in sorted(_DATA_DIR.glob("*.pdf")):
        first = client.ingest_file(pdf.name, pdf.read_bytes())
        again = client.ingest_file(pdf.name, pdf.read_bytes())
        _check(first.chunks_created > 0, f"{pdf.name}: no chunks created")
        _check(first.document_id == again.document_id, f"{pdf.name}: re-ingest changed document id")
        report.append(f"- ingested `{pdf.name}`: {first.chunks_created} chunks")

    bad = httpx.post(f"{base_url}/ingest", json={"source_uri": "x", "source_type": "nope"})
    _check(bad.status_code == 422, f"invalid ingest should be 422, got {bad.status_code}")
    empty = httpx.post(f"{base_url}/ask", json={"query": ""})
    _check(empty.status_code == 422, f"empty query should be 422, got {empty.status_code}")

    report.append("")
    for question in _QUESTIONS:
        start = time.perf_counter()
        events = list(client.ask_stream(question, top_k=5))
        elapsed = time.perf_counter() - start
        types = [e.type for e in events]
        _check("error" not in types, f"stream reported an error for {question!r}: {events}")
        _check(types[-1] == "answer", f"stream for {question!r} did not end in 'answer': {types}")
        _check(any(t in _STEPS for t in types[:-1]), f"no progress events for {question!r}")
        answer = events[-1].payload
        _check(bool(str(answer.get("answer", "")).strip()), f"empty answer for {question!r}")
        _check(bool(answer.get("citations")), f"no citations for {question!r}")
        names = {Path(str(c["source_uri"])).name for c in answer["citations"]}
        _check(names <= {p.name for p in _DATA_DIR.glob("*.pdf")}, f"unknown sources: {names}")
        report.append(
            f"## {question}\n\n{answer['answer']}\n\n_{elapsed:.1f}s, sources: {sorted(names)}_\n"
        )

    return report


def main() -> int:
    """Run the e2e scenario.

    Returns:
        0 when every expectation holds, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("RAG_API_URL", "http://127.0.0.1:8765"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = _run(args.base_url.rstrip("/"))
    except (E2EFailure, ApiClientError, httpx.HTTPError) as exc:
        print(f"E2E FAILED: {exc}", file=sys.stderr)
        return 1
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print("E2E PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
