"""Map PDA REPNA axes to CoachingStyle playbooks and synthesize ToneBrief."""

from __future__ import annotations

import logging
import re
from typing import Callable, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import public_error
from api.db import session_scope
from api import repository as repo
from api.schemas import AxisReading, CoachingStyleOut, ToneAxes, ToneBrief
from api.settings import settings
from api.state import TeacherState

logger = logging.getLogger(__name__)

# Perfil Natural line: R 3 (bajo) · E 3 (bajo) · P 94 (alto) · N 100 (alto) · A 10 (bajo...
_NATURAL_AXES = re.compile(
    r"R\s*(\d+)\s*\([^)]*\)\s*[·.]\s*E\s*(\d+)\s*\([^)]*\)\s*[·.]\s*"
    r"P\s*(\d+)\s*\([^)]*\)\s*[·.]\s*N\s*(\d+)\s*\([^)]*\)\s*[·.]\s*A\s*(\d+)",
    re.IGNORECASE,
)
_AXIS_LINE = re.compile(
    r"(?:Perfil\s+Natural[^\n]*\n)?[^\n]*R\s*[:=]?\s*(\d+).*?E\s*[:=]?\s*(\d+).*?"
    r"P\s*[:=]?\s*(\d+).*?N\s*[:=]?\s*(\d+).*?A\s*[:=]?\s*(\d+)",
    re.IGNORECASE | re.DOTALL,
)

AXIS_KEYS = ("R", "E", "P", "N", "A")
AXIS_NAMES = {
    "R": "riesgo",
    "E": "extroversion",
    "P": "paciencia",
    "N": "normas",
    "A": "autocontrol",
}


def band(value: int) -> Literal["bajo", "situacional", "alto"]:
    if value <= 33:
        return "bajo"
    if value <= 66:
        return "situacional"
    return "alto"


def parse_repna(pda_text: str) -> dict[str, int]:
    """Deterministic REPNA parse; empty dict if not found."""
    text = pda_text or ""
    match = _NATURAL_AXES.search(text)
    if not match:
        # Prefer the Perfil Natural section if present.
        natural = text
        if "Perfil Natural" in text:
            natural = text.split("Perfil Natural", 1)[1].split("Perfil Adaptado", 1)[0]
        match = _NATURAL_AXES.search(natural) or _AXIS_LINE.search(natural)
    if not match:
        return {}
    values = [int(match.group(i)) for i in range(1, 6)]
    return dict(zip(AXIS_KEYS, values, strict=True))


def _score_style(style: CoachingStyleOut, axes: dict[str, int]) -> int:
    """Higher score = better match for this PDA."""
    score = 0
    style_id = style.style_id.lower()
    tags = {t.lower() for t in style.style_tags}
    bands = {k: band(v) for k, v in axes.items()}

    # Combined profile playbook preferred when it matches high P/N, low R/E.
    if style_id == "perfil_receptivo_analitico_estable":
        if bands.get("R") == "bajo" and bands.get("E") == "bajo" and bands.get("P") == "alto" and bands.get("N") == "alto":
            return 100
        return 0

    for axis, name in AXIS_NAMES.items():
        level = bands.get(axis)
        if not level or level == "situacional":
            continue
        token = f"{name}_{level}"
        if style_id == token or token in tags:
            # Autocontrol is a modulator: slightly lower base priority.
            score += 40 if axis == "A" else 50
        if f"{name}_{level}" in (style.applies_when or "").lower():
            score += 5

    if style_id == "ajustes_por_indicadores_situacionales":
        score += 10
    return score


def select_playbooks(
    styles: list[CoachingStyleOut],
    axes: dict[str, int],
    limit: int,
) -> list[CoachingStyleOut]:
    ranked = sorted(styles, key=lambda s: _score_style(s, axes), reverse=True)
    selected: list[CoachingStyleOut] = []
    for style in ranked:
        if _score_style(style, axes) <= 0:
            continue
        selected.append(style)
        if len(selected) >= limit:
            break
    if not selected and styles:
        # Fallback: indicador playbook + any high-axis playbook.
        for style in styles:
            if style.style_id == "ajustes_por_indicadores_situacionales":
                selected.append(style)
                break
        for style in ranked:
            if style not in selected:
                selected.append(style)
            if len(selected) >= limit:
                break
    return selected[:limit]


def _template_brief(axes: dict[str, int], playbooks: list[CoachingStyleOut]) -> ToneBrief:
    bands = {k: band(v) for k, v in axes.items()}
    lines = [
        "Tone brief for PDA feedback:",
        f"Axes (Natural): {', '.join(f'{k}={axes.get(k)} ({bands.get(k)})' for k in AXIS_KEYS if k in axes)}",
        f"Playbooks: {', '.join(p.style_id for p in playbooks)}",
        "",
        "Instructions:",
    ]
    for pb in playbooks:
        lines.append(f"### {pb.title or pb.style_id}")
        # Keep playbook body truncated for the teacher system block.
        body = (pb.body or "").strip()
        if len(body) > 1200:
            body = body[:1197] + "..."
        lines.append(body)
        lines.append("")
    lines.append(
        "Avoid emotional overload if Autocontrol is high; be warmer if Autocontrol is low. "
        "Be precise and structured when Normas is high; be concise when Riesgo is high."
    )
    return ToneBrief(
        style_ids=[p.style_id for p in playbooks],
        summary="\n".join(lines).strip(),
        axes=ToneAxes(
            R=AxisReading(value=axes["R"], band=band(axes["R"])),
            E=AxisReading(value=axes["E"], band=band(axes["E"])),
            P=AxisReading(value=axes["P"], band=band(axes["P"])),
            N=AxisReading(value=axes["N"], band=band(axes["N"])),
            A=AxisReading(value=axes["A"], band=band(axes["A"])),
        ),
    )


def make_style_mapper_node(get_model: Callable[[], BaseChatModel]):
    async def style_mapper_node(state: TeacherState) -> dict:
        runs = int(state.get("style_mapper_runs") or 0) + 1
        pda = state.get("user_pda") or ""
        axes = parse_repna(pda)
        if not axes:
            # LLM fallback documented for odd PDA formats.
            try:
                from pydantic import BaseModel, Field

                class AxesOut(BaseModel):
                    R: int = Field(ge=0, le=100)
                    E: int = Field(ge=0, le=100)
                    P: int = Field(ge=0, le=100)
                    N: int = Field(ge=0, le=100)
                    A: int = Field(ge=0, le=100)

                parsed = await get_model().with_structured_output(AxesOut).ainvoke(
                    [
                        SystemMessage(
                            content="Extract Perfil Natural REPNA integers 0-100 from the PDA text."
                        ),
                        HumanMessage(content=pda[:6000] or "No PDA text"),
                    ]
                )
                axes = {
                    "R": int(parsed.R),
                    "E": int(parsed.E),
                    "P": int(parsed.P),
                    "N": int(parsed.N),
                    "A": int(parsed.A),
                }
            except Exception as exc:
                logger.exception("REPNA LLM fallback failed")
                return {
                    "style_mapper_runs": runs,
                    "last_error": public_error(exc),
                    "contributions": [
                        {
                            "agent": "style_mapper",
                            "kind": "error",
                            "content": f"Could not parse REPNA: {public_error(exc)}",
                        }
                    ],
                }

        async with session_scope() as session:
            styles = await repo.list_coaching_styles(session)
        playbooks = select_playbooks(styles, axes, settings.style_mapper_max_playbooks)
        brief = _template_brief(axes, playbooks)

        # Optional short LLM polish of the summary while keeping style_ids/axes.
        try:
            polished = await get_model().with_structured_output(ToneBrief).ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Polish the tone brief summary for a teacher LLM. "
                            "Keep style_ids unchanged. Keep axes unchanged. "
                            "Summary must include tone, length, how to point errors, and what to avoid."
                        )
                    ),
                    HumanMessage(content=brief.model_dump_json()),
                ]
            )
            if isinstance(polished, ToneBrief):
                brief = ToneBrief(
                    style_ids=brief.style_ids,
                    summary=polished.summary.strip() or brief.summary,
                    axes=brief.axes,
                )
            else:
                validated = ToneBrief.model_validate(polished)
                brief = ToneBrief(
                    style_ids=brief.style_ids,
                    summary=validated.summary.strip() or brief.summary,
                    axes=brief.axes,
                )
        except Exception:
            logger.exception("ToneBrief polish failed; using template")

        return {
            "style_mapper_runs": runs,
            "tone_brief": brief.model_dump(),
            "contributions": [
                {
                    "agent": "style_mapper",
                    "kind": "style",
                    "content": f"styles={brief.style_ids} axes={brief.axes}",
                }
            ],
        }

    return style_mapper_node
