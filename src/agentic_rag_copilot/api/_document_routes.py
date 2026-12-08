"""``/documents``: list, toggle and delete ingested sources."""

from typing import Any, Final

from fastapi import APIRouter, HTTPException, Response

from agentic_rag_copilot.domain.models import DocumentInfo, DocumentUpdate, ErrorResponse
from agentic_rag_copilot.logging import get_logger

from ._dependencies import DocumentCatalogDep

_logger = get_logger(__name__)

router = APIRouter()

_UNAVAILABLE_DETAIL: Final[str] = "The document store is unavailable"

_DOCUMENT_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    503: {"model": ErrorResponse, "description": "The vector store is unavailable."},
}


@router.get(
    "/documents",
    response_model=list[DocumentInfo],
    summary="List ingested documents and whether each takes part in retrieval",
    tags=["Documents"],
    responses=_DOCUMENT_RESPONSES,
)
async def list_documents(catalog: DocumentCatalogDep) -> list[DocumentInfo]:
    """Return every ingested document with its chunk count and enabled state.

    Args:
        catalog: Injected document catalog.

    Returns:
        Documents, most recently ingested first.

    Raises:
        HTTPException: 503 when the vector store cannot be read.
    """
    try:
        return await catalog.list_documents()
    except ValueError as exc:
        _logger.error(f"GET /documents failed: {exc}")
        raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL) from exc


@router.patch(
    "/documents/{document_id}",
    status_code=204,
    summary="Include or exclude a document from retrieval",
    tags=["Documents"],
    responses={
        404: {"model": ErrorResponse, "description": "No document with this ID is ingested."},
        **_DOCUMENT_RESPONSES,
    },
)
async def update_document(
    document_id: str, payload: DocumentUpdate, catalog: DocumentCatalogDep
) -> Response:
    """Enable or disable a document; disabled documents are skipped by every search.

    Args:
        document_id: Identifier of the document to update.
        payload: Desired enabled state.
        catalog: Injected document catalog.

    Returns:
        An empty 204 response.

    Raises:
        HTTPException: 404 for an unknown document, 503 when the vector store fails.
    """
    try:
        updated = await catalog.set_document_enabled(document_id, payload.enabled)
    except ValueError as exc:
        _logger.error(f"PATCH /documents/{document_id[:12]} failed: {exc}")
        raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL) from exc
    if updated == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    _logger.info(f"PATCH /documents/{document_id[:12]} enabled={payload.enabled} chunks={updated}")
    return Response(status_code=204)


@router.delete(
    "/documents/{document_id}",
    status_code=204,
    summary="Permanently delete a document and its chunks",
    tags=["Documents"],
    responses={
        404: {"model": ErrorResponse, "description": "No document with this ID is ingested."},
        **_DOCUMENT_RESPONSES,
    },
)
async def delete_document(document_id: str, catalog: DocumentCatalogDep) -> Response:
    """Remove a document and every one of its chunks from the vector store.

    Args:
        document_id: Identifier of the document to delete.
        catalog: Injected document catalog.

    Returns:
        An empty 204 response.

    Raises:
        HTTPException: 404 for an unknown document, 503 when the vector store fails.
    """
    try:
        deleted = await catalog.delete_document(document_id)
    except ValueError as exc:
        _logger.error(f"DELETE /documents/{document_id[:12]} failed: {exc}")
        raise HTTPException(status_code=503, detail=_UNAVAILABLE_DETAIL) from exc
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    _logger.info(f"DELETE /documents/{document_id[:12]} chunks={deleted}")
    return Response(status_code=204)
