"""Convert PDF / Markdown assets into page segments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from markitdown import MarkItDown
from pdfminer.high_level import extract_text
from pdfminer.pdfpage import PDFPage


@dataclass
class DocumentPage:
    text: str
    page: int | None = None


class AssetExtractor:
    """Extract text from theory PDFs and coaching-style markdown."""

    SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

    def __init__(self) -> None:
        self._converter = MarkItDown()

    def extract(self, path: Path) -> list[DocumentPage]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._extract_pdf(path)
        if suffix in {".md", ".txt"}:
            return self._extract_plain(path)
        raise ValueError(f"Unsupported asset type '{suffix}' for {path.name}")

    def _convert(self, path: Path) -> str:
        result = self._converter.convert(str(path))
        text = getattr(result, "text_content", None)
        if text is None:
            text = getattr(result, "markdown", "")
        return (text or "").strip()

    def _extract_plain(self, path: Path) -> list[DocumentPage]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        return [DocumentPage(text=text, page=None)]

    def _extract_pdf(self, path: Path) -> list[DocumentPage]:
        segments: list[DocumentPage] = []
        try:
            markdown = self._convert(path)
            pages = [part.strip() for part in re.split(r"\f", markdown)]
            segments = [
                DocumentPage(text=page, page=number)
                for number, page in enumerate(pages, start=1)
                if page
            ]
            if len(segments) > 1:
                return segments
        except Exception:
            segments = []
        paged = self._pdfminer_pages(path)
        if len(paged) > 1:
            return paged
        if segments:
            return segments
        return paged

    def _pdfminer_pages(self, path: Path) -> list[DocumentPage]:
        with path.open("rb") as handle:
            page_count = sum(1 for _ in PDFPage.get_pages(handle))
        segments: list[DocumentPage] = []
        for index in range(page_count):
            text = extract_text(str(path), page_numbers=[index]) or ""
            text = text.replace("\f", "").strip()
            if text:
                segments.append(DocumentPage(text=text, page=index + 1))
        return segments
