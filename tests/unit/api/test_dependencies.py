"""Unit tests for FastAPI dependency accessors."""

from types import SimpleNamespace
from typing import Any

from agentic_rag_copilot.api._dependencies import get_document_catalog, get_probe_client


def test_get_probe_client_returns_client_stored_on_app_state() -> None:
    # Given
    probe = object()
    request: Any = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(probe_client=probe)))

    # When
    result = get_probe_client(request)

    # Then
    assert result is probe


def test_get_document_catalog_returns_catalog_stored_on_app_state() -> None:
    # Given
    catalog = object()
    request: Any = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(document_catalog=catalog))
    )

    # When / Then
    assert get_document_catalog(request) is catalog
