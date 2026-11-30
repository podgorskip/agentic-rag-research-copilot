"""Edge-case tests for the UI ``ApiClient`` and its SSE parser."""

import httpx
import pytest

from agentic_rag_copilot.ui import ApiClient, ApiClientError, StreamEvent, parse_sse_lines


def test_stream_event_payload_defaults_to_empty_dict() -> None:
    # When
    event = StreamEvent(type="retrieve", iteration=1)

    # Then
    assert event.payload == {}


def test_parse_sse_lines_flushes_trailing_frame_without_blank_line() -> None:
    # Given
    lines = ["event: retrieve\n", 'data: {"type": "retrieve", "iteration": 1, "payload": {}}\n']

    # When
    events = list(parse_sse_lines(lines))

    # Then
    assert [event.type for event in events] == ["retrieve"]


def test_parse_sse_lines_stops_at_trailing_done_without_blank_line() -> None:
    # Given
    lines = ["event: done\n", "data: {}\n"]

    # When
    events = list(parse_sse_lines(lines))

    # Then
    assert events == []


def test_parse_sse_lines_rejects_malformed_json() -> None:
    # When / Then
    with pytest.raises(ApiClientError, match="invalid event payload"):
        list(parse_sse_lines(["data: {not json\n", "\n"]))


def test_parse_sse_lines_rejects_non_object_payload() -> None:
    # When / Then
    with pytest.raises(ApiClientError, match="unexpected event payload shape"):
        list(parse_sse_lines(["data: [1, 2]\n", "\n"]))


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, content=b"<html>boom</html>"),
        httpx.Response(500, json=["not", "a", "dict"]),
        httpx.Response(500, json={"detail": "   "}),
    ],
)
def test_api_client_falls_back_to_generic_message_for_unparseable_errors(
    response: httpx.Response,
) -> None:
    # Given
    client = ApiClient("http://api.test", transport=httpx.MockTransport(lambda _: response))

    # When / Then
    with pytest.raises(ApiClientError, match="HTTP 500") as exc:
        client.ingest_url("https://example.org", "html")
    assert exc.value.status_code == 500


def test_api_client_maps_ingest_connection_error() -> None:
    # Given
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = ApiClient("http://api.test", transport=httpx.MockTransport(handler))

    # When / Then
    with pytest.raises(ApiClientError, match="Could not reach the API server"):
        client.ingest_url("https://example.org", "html")
