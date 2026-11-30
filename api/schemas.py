"""Pydantic schemas for API, tools, and graph structured outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from api.settings import settings


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class LLMConfig(BaseModel):
    """Provider, model, and sampling settings for one run."""

    provider: LLMProvider
    model: str | None = None
    max_tokens: int = Field(default=settings.default_max_tokens, gt=0)
    temperature: float = Field(default=settings.default_temperature, ge=0.0, le=2.0)


class Intent(str, Enum):
    SEMANTIC_QUERY = "semantic_query"
    TOOL_QUERY = "tool_query"
    GRADE_RESPONSE = "grade_response"


class IntentClassification(BaseModel):
    """Structured intent classifier output."""

    intent: Intent
    reason: str = Field(..., min_length=1)


class SupervisorDecision(BaseModel):
    """Routing decision from the grade-path supervisor."""

    next_agent: Literal["retriever", "style_mapper", "validator"]
    instruction: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class AxisReading(BaseModel):
    """Score and band for one REPNA axis. Closed so OpenAI structured output accepts it."""

    model_config = ConfigDict(extra="forbid")

    value: int = Field(..., ge=0, le=100)
    band: Literal["bajo", "situacional", "alto"]


class ToneAxes(BaseModel):
    """Natural REPNA profile. Fixed keys: free-form dicts are rejected by OpenAI."""

    model_config = ConfigDict(extra="forbid")

    R: AxisReading
    E: AxisReading
    P: AxisReading
    N: AxisReading
    A: AxisReading


class ToneBrief(BaseModel):
    """Tone instructions for the teacher agent."""

    model_config = ConfigDict(extra="forbid")

    style_ids: list[str]
    summary: str = Field(..., min_length=1)
    axes: ToneAxes


class TeacherDraft(BaseModel):
    """Draft appreciation produced by the teacher."""

    body: str = Field(..., min_length=1)
    score: int = Field(..., ge=1, le=10)


class ContextVerdict(BaseModel):
    """Whether retrieved context states the fact a semantic query asks for."""

    model_config = ConfigDict(extra="forbid")

    asked_fact_present: bool
    evidence_quote: str


class ApproveBody(BaseModel):
    approved: bool = True


class TaskCreate(BaseModel):
    question: str = Field(..., min_length=1)


class TaskCreated(BaseModel):
    job_id: str
    status: str


class TaskView(BaseModel):
    job_id: str
    status: str
    question: str = ""
    result: str = ""
    error: str = ""
    interrupt: str = ""
    created_at: str = ""
    updated_at: str = ""


class HealthResponse(BaseModel):
    status: str
    postgres: bool
    redis: bool
    chroma: bool
    observability: str = ""


class ToolError(BaseModel):
    error: str
    detail: str = ""


class UserOut(BaseModel):
    id: int
    name: str
    email: str
    pda: str = ""


class ChallengeOut(BaseModel):
    id: int
    name: str
    description: str
    rubric: str


class ChallengeResponseOut(BaseModel):
    id: int
    body: str
    challenge_id: int
    user_id: int
    challenge: ChallengeOut | None = None
    user: UserOut | None = None


class CoachingStyleOut(BaseModel):
    id: int
    style_id: str
    title: str
    body: str
    style_tags: list[str] = Field(default_factory=list)
    applies_when: str = ""
    axes_json: dict[str, Any] | None = None


class KnowledgeHit(BaseModel):
    content: str
    source: str = ""
    doc_type: str = ""
    score: float | None = None


class SearchKnowledgeResult(BaseModel):
    hits: list[KnowledgeHit] = Field(default_factory=list)
    query: str = ""
