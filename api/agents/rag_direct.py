"""Direct RAG path for semantic_query (no supervisor)."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import public_error, user_question
from api.rag.retriever import search_knowledge
from api.schemas import ContextVerdict, KnowledgeHit
from api.state import TeacherState

logger = logging.getLogger(__name__)

ABSTENTION_ES = "Esa información no está en la documentación disponible."
ABSTENTION_EN = "That information is not in the available documents."

VERDICT_PROMPT = """\
You decide whether retrieved context states the specific fact a question asks for.

Set asked_fact_present to true only when evidence_quote is a verbatim span copied from the context and that span states the asked attribute.
Use the shortest span that states it. Do not quote a nearby passage or the whole context.

A nearby fact does not count:
- how long a form takes is not a percentile cutoff
- a graduation or doctorate year is not a birth year
- a statement that an instrument does not measure something is not a numeric score or coefficient
- naming a standard is not a certificate number

If the asked fact is absent, set asked_fact_present to false and evidence_quote to an empty string.
"""

ANSWER_PROMPT = """\
You are a PDA Analyst mentor. Answer using ONLY the evidence quote.
Do not introduce a year, amount, phone number, or percentile that is not written in the quote.
Reply in the user's language.
"""

_KNOWN_AXES = frozenset(
    {"riesgo", "extroversion", "paciencia", "normas", "autocontrol"}
)
_AXIS_NAME = re.compile(r"eje de\s+([a-z]+)")
_WS = re.compile(r"\s+")
_YEAR = re.compile(r"\b(?:1[7-9]\d{2}|20\d{2})\b")
_MONEY = re.compile(
    r"(?:(?:USD|EUR|dólares|dolares|euros|\$)\s*\d[\d.,]*|\d[\d.,]*\s*(?:USD|EUR|dólares|dolares|euros))",
    re.IGNORECASE,
)
_PHONE = re.compile(r"\+?\d(?:[\s().-]*\d){6,}")
_PERCENTILE = re.compile(
    r"percentil(?:e)?\s*(?:de\s+corte\s*)?(?:es\s*|de\s*)?(\d{1,3})",
    re.IGNORECASE,
)
_SPANISH = re.compile(r"[¿¡]|[^\x00-\x7F]")


def abstention_phrase(question: str) -> str:
    """Fixed refusal in the language of the question."""
    if _SPANISH.search(question):
        return ABSTENTION_ES
    return ABSTENTION_EN


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return stripped.casefold()


def _normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def asks_unknown_axis(question: str) -> bool:
    """True when the question names a PDA axis outside Riesgo, Extroversión, Paciencia, Normas, and Autocontrol."""
    names = _AXIS_NAME.findall(_fold(question))
    if not names:
        return False
    return any(name not in _KNOWN_AXES for name in names)


def quote_in_context(quote: str, context: str) -> bool:
    """True when the quote is a whitespace-normalized substring of the context."""
    needle = _normalize_ws(quote)
    if not needle:
        return False
    return needle.casefold() in _normalize_ws(context).casefold()


def _has_term_near_digit(text: str, term: str, window: int = 40) -> bool:
    """True when a digit sits within ``window`` characters of ``term``."""
    for match in re.finditer(term, text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        if re.search(r"\d", text[start:end]):
            return True
    return False


def _terms_near(text: str, left: str, right: str, window: int = 80) -> bool:
    """True when matches of ``left`` and ``right`` fall within ``window`` characters."""
    for match in re.finditer(left, text):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        if re.search(right, text[start:end]):
            return True
    return False


def _birth_year_in_quote(folded_quote: str, window: int = 40) -> bool:
    """True when a four-digit year sits next to a birth word, not a later degree year."""
    for match in re.finditer(r"nac|born", folded_quote):
        start = max(0, match.start() - window)
        end = min(len(folded_quote), match.end() + window)
        if re.search(r"\b(?:1[7-9]\d{2}|20\d{2})\b", folded_quote[start:end]):
            return True
    return False


def quote_supports(question: str, quote: str) -> bool:
    """True when the quote contains the attribute the question asks for.

    Questions that do not ask for one of the closed attributes are left to the
    verdict. An unknown axis never supports an answer. A digit counts only when
    it sits next to the asked term, so a nearby coefficient or page number does
    not support a price, salary, IQ, phone, or certificate.
    """
    if asks_unknown_axis(question):
        return False
    folded_question = _fold(question)
    folded_quote = _fold(quote)

    if re.search(r"precio|licencia|price|license", folded_question):
        if not _has_term_near_digit(
            folded_quote, r"precio|licencia|price|license"
        ):
            return False
    if re.search(r"salario|salary|wage", folded_question):
        if not _has_term_near_digit(folded_quote, r"salario|salary|wage"):
            return False
    if re.search(r"intelectual|\bci\b|\biq\b", folded_question):
        if not _has_term_near_digit(folded_quote, r"intelectual|\bci\b|\biq\b"):
            return False
    elif re.search(r"coeficiente|coefficient", folded_question):
        if not _has_term_near_digit(folded_quote, r"coeficiente|coefficient"):
            return False
    if _asks_birth_year(folded_question) and not _birth_year_in_quote(folded_quote):
        return False
    if re.search(r"percentil|percentile", folded_question):
        if not re.search(r"percentil|percentile", folded_quote):
            return False
        if re.search(r"minuto|minute", folded_question) and not _terms_near(
            folded_quote, r"percentil|percentile", r"minuto|minute"
        ):
            return False
    if re.search(r"telefono|phone", folded_question):
        if not _has_term_near_digit(folded_quote, r"\btel|phone"):
            return False
    if re.search(r"\biso\b", folded_question):
        if not _has_term_near_digit(folded_quote, r"\biso\b"):
            return False
    elif re.search(r"certificado|certificate", folded_question):
        if not _has_term_near_digit(folded_quote, r"certificado|certificate"):
            return False
    return True


def _asks_birth_year(folded_question: str) -> bool:
    if re.search(r"(?:ano|fecha).{0,40}nac|nac.{0,40}(?:ano|fecha)", folded_question):
        return True
    return (
        re.search(
            r"birth year|year\b.{0,30}\bborn|\bborn\b.{0,30}\byear\b",
            folded_question,
        )
        is not None
    )


def answer_adds_unsupported_literals(answer: str, quote: str) -> bool:
    """True when the answer adds a year, amount, phone, or percentile absent from the quote."""
    quote_digits = _digits(quote)
    for year in _YEAR.findall(answer):
        if year not in quote:
            return True
    for match in _MONEY.finditer(answer):
        digits = _digits(match.group(0))
        if digits and digits not in quote_digits:
            return True
    for match in _PHONE.finditer(answer):
        digits = _digits(match.group(0))
        if digits and digits not in quote_digits:
            return True
    for match in _PERCENTILE.finditer(answer):
        if match.group(1) not in quote:
            return True
    return False


def _message_text(message: object) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(str(block))
        content = "".join(parts)
    return str(content).strip()


def _format_context(hits: list[KnowledgeHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        header = f"[{hit.doc_type}] {hit.source}".strip()
        blocks.append(f"{header}\n{hit.content}")
    return "\n\n---\n\n".join(blocks)


async def _verdict(question: str, context: str, model: BaseChatModel) -> ContextVerdict:
    decision = await model.with_structured_output(ContextVerdict).ainvoke(
        [
            SystemMessage(content=VERDICT_PROMPT),
            HumanMessage(content=f"Question:\n{question}\n\nRetrieved context:\n{context}"),
        ]
    )
    if isinstance(decision, ContextVerdict):
        return decision
    return ContextVerdict.model_validate(decision)


async def answer_semantic_query(
    question: str,
    model: BaseChatModel,
    k: int | None = None,
) -> str:
    """Answer from hybrid retrieval, or abstain when no quote states the asked fact."""
    refusal = abstention_phrase(question)
    result = await search_knowledge(question, k=k)
    context = _format_context(result.hits)
    if not context or asks_unknown_axis(question):
        return refusal

    verdict = await _verdict(question, context, model)
    quote = verdict.evidence_quote.strip()
    if (
        not verdict.asked_fact_present
        or not quote_in_context(quote, context)
        or not quote_supports(question, quote)
    ):
        return refusal

    message = await model.ainvoke(
        [
            SystemMessage(content=ANSWER_PROMPT),
            HumanMessage(content=f"Question:\n{question}\n\nEvidence quote:\n{quote}"),
        ]
    )
    text = _message_text(message)
    if not text or answer_adds_unsupported_literals(text, quote):
        return refusal
    return text


def make_rag_direct_node(get_model: Callable[[], BaseChatModel]):
    async def rag_direct(state: TeacherState) -> dict:
        question = user_question(state)
        try:
            text = await answer_semantic_query(question, get_model())
        except Exception as exc:
            logger.exception("RAG direct failed")
            text = f"Could not answer from the knowledge base: {public_error(exc)}"

        return {
            "final_answer": text,
            "task_completed": True,
            "contributions": [
                {
                    "agent": "rag_direct",
                    "kind": "rag",
                    "content": text[:2000],
                }
            ],
        }

    return rag_direct
