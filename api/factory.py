"""Factories for LLM and embeddings clients."""

from __future__ import annotations

import logging
import os

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from api.llm import AnthropicClient, BaseLLMClient, GeminiClient, OpenAIClient
from api.schemas import LLMConfig, LLMProvider
from api.settings import settings

logger = logging.getLogger(__name__)


class LLMFactory:
    @staticmethod
    def create_client(config: LLMConfig) -> BaseLLMClient:
        mapping: dict[LLMProvider, type[BaseLLMClient]] = {
            LLMProvider.OPENAI: OpenAIClient,
            LLMProvider.ANTHROPIC: AnthropicClient,
            LLMProvider.GEMINI: GeminiClient,
        }
        cls = mapping[config.provider]
        return cls(
            model=config.model,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
        )


def get_embeddings() -> Embeddings:
    """OpenAI embeddings used for Chroma upsert and query."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENAI_API_KEY is required for embeddings")
    logger.info("Building OpenAIEmbeddings (model=%s)", settings.openai_embedding_model)
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        openai_api_key=SecretStr(key).get_secret_value(),
    )
