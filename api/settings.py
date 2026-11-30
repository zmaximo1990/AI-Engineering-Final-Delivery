"""Runtime settings loaded from the environment and the project ``.env`` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent

_PROVIDERS = {"openai", "anthropic", "gemini"}
_OBSERVABILITY_PROVIDERS = {"langsmith", "phoenix"}


class Settings(BaseSettings):
    """Process settings. Empty environment values fall back to the field default."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    project_dir: Path = PROJECT_DIR
    data_dir: Path = PROJECT_DIR / "data"
    trace_log_path: Path = PROJECT_DIR / "api" / "trace.log"

    default_max_tokens: int = 2048
    default_temperature: float = 0.0
    default_provider: str = Field(default="openai", validation_alias="LLM_PROVIDER")

    database_url: str = Field(
        default="postgresql+asyncpg://pda:pda@localhost:5433/pda_teacher",
        validation_alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://localhost:6381/0", validation_alias="REDIS_URL")

    chroma_host: str = Field(default="localhost", validation_alias="CHROMA_HOST")
    chroma_port: int = Field(default=8001, validation_alias="CHROMA_PORT")
    chroma_collection: str = Field(default="pda_theory", validation_alias="CHROMA_COLLECTION")

    observability_provider: str = Field(
        default="langsmith",
        validation_alias="OBSERVABILITY_PROVIDER",
    )
    langchain_project: str = Field(default="end-delivery", validation_alias="LANGCHAIN_PROJECT")
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        validation_alias="PHOENIX_COLLECTOR_ENDPOINT",
    )

    rag_index_coaching_styles: bool = Field(
        default=False,
        validation_alias="RAG_INDEX_COACHING_STYLES",
    )
    use_fulltext_search: bool = Field(
        default=True,
        validation_alias="USE_FULLTEXT_SEARCH",
    )
    name_fuzzy_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        validation_alias="NAME_FUZZY_THRESHOLD",
    )
    style_mapper_max_playbooks: int = Field(
        default=3,
        validation_alias="STYLE_MAPPER_MAX_PLAYBOOKS",
    )

    chunk_size: int = 500
    chunk_overlap: int = 50
    model_encoding: str = "cl100k_base"
    hybrid_k: int = 5
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 100
    embedding_dimension: int = 1536

    recursion_limit: int = 40
    specialist_recursion_limit: int = 12
    max_supervisor_steps: int = 8
    max_specialist_runs: int = 2
    artifact_excerpt_chars: int = 4000
    job_ttl_seconds: int = 86400

    @model_validator(mode="before")
    @classmethod
    def _blank_as_unset(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        cleaned: dict[object, object] = {}
        for key, value in data.items():
            if isinstance(value, str):
                value = value.strip()
                if value == "":
                    continue
            cleaned[key] = value
        return cleaned

    @field_validator("default_provider", mode="before")
    @classmethod
    def _provider(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        lowered = value.strip().lower()
        if lowered not in _PROVIDERS:
            allowed = ", ".join(sorted(_PROVIDERS))
            raise ValueError(f"LLM_PROVIDER must be one of: {allowed}")
        return lowered

    @field_validator("observability_provider", mode="before")
    @classmethod
    def _observability_provider(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        lowered = value.strip().lower()
        if lowered not in _OBSERVABILITY_PROVIDERS:
            allowed = ", ".join(sorted(_OBSERVABILITY_PROVIDERS))
            raise ValueError(f"OBSERVABILITY_PROVIDER must be one of: {allowed}")
        return lowered

    @field_validator("data_dir", "trace_log_path", mode="before")
    @classmethod
    def _resolve_project_path(cls, value: object) -> Path:
        path = value if isinstance(value, Path) else Path(str(value).strip())
        if not path.is_absolute():
            path = PROJECT_DIR / path
        return path

    @field_validator("style_mapper_max_playbooks")
    @classmethod
    def _playbooks_floor(cls, value: int) -> int:
        return max(1, value)

    @field_validator("job_ttl_seconds")
    @classmethod
    def _job_ttl_floor(cls, value: int) -> int:
        return max(60, value)

    @field_validator("recursion_limit")
    @classmethod
    def _recursion_floor(cls, value: int) -> int:
        return max(8, value)

    @field_validator("max_supervisor_steps")
    @classmethod
    def _supervisor_steps_floor(cls, value: int) -> int:
        return max(4, value)

    @field_validator("max_specialist_runs")
    @classmethod
    def _specialist_runs_floor(cls, value: int) -> int:
        return max(1, value)

    @property
    def checkpoint_database_url(self) -> str:
        """psycopg URI for the LangGraph checkpointer, with TCP keepalives.

        Keepalives let the client notice a half-open socket after Postgres
        restarts. The checkpointer pool still validates the connection on
        checkout; these parameters only shorten detection.
        """
        url = self.database_url
        if url.startswith("postgresql+asyncpg://"):
            url = "postgresql://" + url.removeprefix("postgresql+asyncpg://")
        elif url.startswith("postgres+asyncpg://"):
            url = "postgresql://" + url.removeprefix("postgres+asyncpg://")
        if "keepalives=" in url:
            return url
        separator = "&" if "?" in url else "?"
        return (
            f"{url}{separator}"
            "keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        )

    @property
    def theory_dir(self) -> Path:
        return self.data_dir / "theory"

    @property
    def rubrics_dir(self) -> Path:
        return self.data_dir / "rubrics"

    @property
    def coaching_styles_dir(self) -> Path:
        return self.data_dir / "coaching_styles"

    @property
    def pdas_dir(self) -> Path:
        return self.data_dir / "pdas"

    @property
    def users_csv(self) -> Path:
        return self.data_dir / "users.csv"

    @property
    def challenges_csv(self) -> Path:
        return self.data_dir / "challenges.csv"

    @property
    def responses_csv(self) -> Path:
        return self.data_dir / "responses.csv"

    @property
    def responses_dir(self) -> Path:
        return self.data_dir / "responses"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()


settings = get_settings()
