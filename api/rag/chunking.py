"""Clean source text and split it into token-sized chunks."""

from __future__ import annotations

import re

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from api.settings import settings

_PAGE_HEADER = re.compile(r"(?m)^.*Pág\.\s*\d+.*\n?")
_EXTRA_BREAKS = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[^\S\n]+")


class Chunkener:
    def __init__(
        self,
        model_encoding: str = settings.model_encoding,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding(model_encoding)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self.calculate_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def clean_text(self, text: str) -> str:
        text = _PAGE_HEADER.sub("", text)
        text = text.replace("■", "")
        text = _EXTRA_BREAKS.sub("\n\n", text)
        text = _MULTI_SPACE.sub(" ", text)
        return text.strip()

    def calculate_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def process_document(self, raw_text: str) -> list[str]:
        cleaned = self.clean_text(raw_text)
        if not cleaned:
            return []
        return self.splitter.split_text(cleaned)
