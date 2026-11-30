# pyright: reportPrivateUsage=false
"""Unit tests for the streaming body-size guard on ``POST /ask`` and ``/ask/stream``."""

from typing import Any

from starlette.types import Message

from agentic_rag_copilot.api._app import (
    _AskBodyLimitMiddleware,
    _parse_content_length,
)

_Message = Message


async def _noop_app(scope: Any, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 204, "headers": []})
    await send({"type": "http.response.body", "body": b""})


def _scope(headers: list[tuple[bytes, bytes]] | None = None) -> dict[str, Any]:
    return {"type": "http", "method": "POST", "path": "/ask", "headers": headers or []}


async def _drive(middleware: _AskBodyLimitMiddleware, incoming: list[_Message]) -> list[_Message]:
    sent: list[_Message] = []
    queue = list(incoming)

    async def receive() -> _Message:
        return queue.pop(0)

    async def send(message: _Message) -> None:
        sent.append(message)

    await middleware(_scope(), receive, send)
    return sent


async def test_chunked_body_over_limit_is_rejected_with_413() -> None:
    # Given
    middleware = _AskBodyLimitMiddleware(_noop_app, max_bytes=5)
    incoming: list[_Message] = [
        {"type": "http.request", "body": b"abc", "more_body": True},
        {"type": "http.request", "body": b"def", "more_body": False},
    ]

    # When
    sent = await _drive(middleware, incoming)

    # Then
    assert sent[0]["status"] == 413


async def test_non_request_message_is_forwarded_downstream() -> None:
    # Given
    middleware = _AskBodyLimitMiddleware(_noop_app, max_bytes=5)

    # When
    sent = await _drive(middleware, [{"type": "http.disconnect"}])

    # Then
    assert sent[0]["status"] == 204


async def test_body_within_limit_is_replayed_downstream() -> None:
    # Given
    received: list[_Message] = []

    async def capturing_app(scope: Any, receive: Any, send: Any) -> None:
        received.append(await receive())
        received.append(await receive())

    middleware = _AskBodyLimitMiddleware(capturing_app, max_bytes=10)
    incoming: list[_Message] = [
        {"type": "http.request", "body": b"ab", "more_body": True},
        {"type": "http.request", "body": b"cd", "more_body": False},
        {"type": "http.disconnect"},
    ]
    queue = list(incoming)

    async def receive() -> _Message:
        return queue.pop(0)

    async def send(message: _Message) -> None:
        return None

    # When
    await middleware(_scope(), receive, send)

    # Then
    assert received[0] == {"type": "http.request", "body": b"abcd", "more_body": False}
    assert received[1] == {"type": "http.disconnect"}


def test_parse_content_length_ignores_invalid_values() -> None:
    # When / Then
    assert _parse_content_length([(b"content-length", b"abc")]) == 0
    assert _parse_content_length([(b"content-length", b"-4")]) == 0
    assert _parse_content_length([(b"content-length", b"\xff")]) == 0
    assert _parse_content_length([(b"content-length", b"12")]) == 12
    assert _parse_content_length([]) == 0
