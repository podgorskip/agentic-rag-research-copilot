from unittest.mock import MagicMock, patch

import pytest

from agentic_rag_copilot.adapters.ingestion import PyMuPDFLoader
from agentic_rag_copilot.domain.models import SourceType
from agentic_rag_copilot.domain.protocols import DocumentLoaderProtocol


def test_pdf_loader_implements_protocol() -> None:
    """Verify that PyMuPDFLoader implements the DocumentLoaderProtocol interface."""
    # When
    loader = PyMuPDFLoader()

    # Then
    assert isinstance(loader, DocumentLoaderProtocol)


@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.Path.exists")
async def test_load_raises_file_not_found(mock_exists: MagicMock) -> None:
    """Test that loading a non-existent PDF file raises FileNotFoundError."""
    # Given
    mock_exists.return_value = False
    loader = PyMuPDFLoader()

    # When / Then
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        await loader.load("dummy_missing.pdf")


@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.pymupdf.open")
@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.Path.exists")
async def test_load_valid_pdf_extracts_content(
    mock_exists: MagicMock, mock_pymupdf_open: MagicMock
) -> None:
    """Test that a valid PDF file is loaded and content is extracted correctly."""
    # Given
    mock_exists.return_value = True

    mock_doc = MagicMock()
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Mocked PDF content."

    mock_doc.__iter__.return_value = [mock_page]
    mock_doc.page_count = 1
    mock_doc.metadata = {"author": "John Doe", "title": "Test Paper"}

    mock_pymupdf_open.return_value.__enter__.return_value = mock_doc

    loader = PyMuPDFLoader()

    # When
    document = await loader.load("dummy.pdf")

    # Then
    assert document.source_type == SourceType.PDF
    assert document.raw_content == "Mocked PDF content."
    assert document.metadata["page_count"] == 1
    assert document.metadata["author"] == "John Doe"
    assert len(document.id) == 64


@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.pymupdf.open")
@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.Path.exists")
async def test_load_raises_value_error_on_library_exception(
    mock_exists: MagicMock, mock_pymupdf_open: MagicMock
) -> None:
    """Test that PyMuPDF library exceptions are caught and converted to ValueError."""
    # Given
    mock_exists.return_value = True
    mock_pymupdf_open.side_effect = Exception("Internal PyMuPDF Error")
    loader = PyMuPDFLoader()

    # When / Then
    with pytest.raises(ValueError, match=r"Failed to parse PDF dummy\.pdf: Internal PyMuPDF Error"):
        await loader.load("dummy.pdf")


@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.pymupdf.open")
@patch("agentic_rag_copilot.adapters.ingestion._pdf_loader.urllib.request.urlopen")
async def test_load_remote_pdf_downloads_bytes_and_parses_them(
    mock_urlopen: MagicMock, mock_pymupdf_open: MagicMock
) -> None:
    """Test that an HTTP(S) source is fetched with a browser User-Agent and parsed from memory."""
    # Given
    mock_urlopen.return_value.__enter__.return_value.read.return_value = b"%PDF-bytes"
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Remote PDF text."
    mock_doc = MagicMock()
    mock_doc.__iter__.return_value = [mock_page]
    mock_doc.page_count = 1
    mock_doc.metadata = None
    mock_pymupdf_open.return_value.__enter__.return_value = mock_doc

    # When
    document = await PyMuPDFLoader().load("https://example.org/paper.pdf")

    # Then
    request = mock_urlopen.call_args.args[0]
    assert request.full_url == "https://example.org/paper.pdf"
    assert request.get_header("User-agent") == "Mozilla/5.0"
    mock_pymupdf_open.assert_called_once_with(stream=b"%PDF-bytes", filetype="pdf")
    assert document.raw_content == "Remote PDF text."
    assert document.metadata["author"] == ""
