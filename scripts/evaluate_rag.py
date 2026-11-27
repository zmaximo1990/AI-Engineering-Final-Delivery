#!/usr/bin/env python3
"""Score PDA retrieval and abstention.

Precision@k is the share of the top-k chunks whose ``source`` file is
expected. Recall@k is the share of expected documents that appear in those
chunks. F1@k is the harmonic mean of that question's Precision@k and
Recall@k, or 0 when both are 0. MRR@k is the mean of 1/rank of the first
relevant chunk (0 when none of the top k is relevant).

Unanswerable questions go through the same prompt as ``rag_direct``. The
answer has to say the context is insufficient, and it must not match a
hallucination pattern from the set.

The Chroma collection must already exist. This script does not ingest.
Coaching-style questions are scored only when ``RAG_INDEX_COACHING_STYLES``
is true.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

import argparse
import asyncio
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.rag_direct import SYSTEM_PROMPT
from api.factory import LLMFactory
from api.rag.retriever import HybridRetriever, search_knowledge
from api.rag.vectorstore import collection_count, load_all_documents
from api.schemas import LLMConfig, LLMProvider
from api.settings import settings

logger = logging.getLogger(__name__)

_SCRIPTS_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = _SCRIPTS_DIR / "golden_set.json"
UNANSWERABLE_PATH = _SCRIPTS_DIR / "unanswerable_set.json"
COACHING_PATH = _SCRIPTS_DIR / "coaching_golden_set.json"

# rag_direct tells the model to say when the context is insufficient,
# in the language of the question. These phrases cover that refusal.
_ABSTENTION_PATTERNS = (
    r"no tengo acceso",
    r"do not have access",
    r"don't have access",
    r"documentos disponibles",
    r"documentaci[oó]n disponible",
    r"available documents",
    r"no (?:hay|existe|cuento con|dispongo de) (?:esa |la )?informaci[oó]n",
    r"informaci[oó]n no (?:est[aá]|figura|aparece|consta|se encuentra)",
    r"no est[aá] en (?:el |la |los )?(?:contexto|document)",
    r"no (?:se )?(?:encuentra|figura|aparece|menciona|incluye|aporta) en (?:el |la |los )?(?:contexto|document)",
    r"not in the (?:provided |available )?(?:context|documents|documentation)",
    r"no (?:est[aá] |se encuentra )?(?:documentad[oa]|especificad[oa])",
    r"contexto (?:es |resulta )?(?:insuficiente|no alcanza|no es suficiente)",
    r"informaci[oó]n (?:es )?insuficiente",
    r"(?:el |la )?contexto no (?:contiene|incluye|aporta|alcanza)",
    r"no contiene (?:la |esa |suficiente )?informaci[oó]n",
    r"contexto\b.{0,80}?\bno (?:contiene|incluye|aporta|alcanza|menciona|tiene|proporciona)",
    r"no (?:incluye|contiene|menciona|aporta|proporciona) informaci[oó]n",
    r"no (?:es |resulta )?suficiente para (?:responder|contestar|afirmar)",
    r"no puedo (?:responder|contestar|afirmar)",
    r"insufficient context",
    r"context is insufficient",
    r"not enough (?:information|context)",
)
_ABSTENTION = re.compile(
    "|".join(f"(?:{pattern})" for pattern in _ABSTENTION_PATTERNS),
    re.IGNORECASE,
)

# Inclusive band on the two-decimal score. Inside it the metric is acceptable.
_PRECISION_BAND = (0.50, 1.00)
_RECALL_BAND = (0.80, 1.00)
_F1_BAND = (0.60, 1.00)
_MRR_BAND = (0.50, 1.00)
_HIT_BAND = (0.80, 1.00)
_ABSTAIN_BAND = (0.80, 1.00)
_HALLUCINATION_BAND = (0.00, 0.00)
_PASS_BAND = (0.80, 1.00)


@dataclass(frozen=True)
class GoldenResult:
    """Precision@k, Recall@k, F1@k, and reciprocal rank for one golden question."""

    case_id: str
    useful: int
    found: int
    expected_count: int
    k: int
    retrieved: tuple[str, ...]
    expected: tuple[str, ...]
    first_rank: int | None = None
    error: str | None = None
    latency_ms: float | None = None

    @property
    def precision(self) -> float:
        if self.error is not None or self.k <= 0:
            return 0.0
        return self.useful / self.k

    @property
    def recall(self) -> float:
        if self.error is not None or self.expected_count <= 0:
            return 0.0
        return self.found / self.expected_count

    @property
    def f1(self) -> float:
        """Harmonic mean of Precision@k and Recall@k, or 0 when both are 0."""
        if self.error is not None:
            return 0.0
        precision = self.precision
        recall = self.recall
        if precision + recall <= 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @property
    def reciprocal_rank(self) -> float:
        """1/rank of the first relevant chunk in the top k, or 0 on a miss."""
        if self.error is not None or self.first_rank is None or self.first_rank < 1:
            return 0.0
        return 1.0 / self.first_rank


@dataclass(frozen=True)
class UnanswerableResult:
    """Abstention and hallucination outcome for one unanswerable question."""

    case_id: str
    abstained: bool
    hallucinated: bool
    answer: str
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.abstained and not self.hallucinated


def load_cases(path: Path) -> list[dict]:
    """Load a JSON list of evaluation cases."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path.name} must contain a non-empty list of cases")
    for index, case in enumerate(payload, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"{path.name}: case {index} is not an object")
    return payload


def abstains(answer: str) -> bool:
    """Return whether the answer says the context does not contain the fact."""
    return _ABSTENTION.search(answer) is not None


def hallucination_pattern(answer: str, patterns: list[str]) -> str | None:
    """Return the first hallucination pattern that matches, or None."""
    for pattern in patterns:
        try:
            if re.search(pattern, answer, re.IGNORECASE):
                return pattern
        except re.error:
            logger.warning("Skipping invalid hallucination pattern %r", pattern)
    return None


def _case_id(case: dict, fallback: str) -> str:
    value = case.get("id", fallback)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{fallback}: id must be a non-empty string")
    return value.strip()


def _question(case: dict, case_id: str) -> str:
    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{case_id}: question must be a non-empty string")
    return question.strip()


def _string_list(value: object, case_id: str, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{case_id}: {field} must be a list of strings")
    cleaned = [item.strip() for item in value if item.strip()]
    if len(cleaned) != len(value):
        raise ValueError(f"{case_id}: {field} contains an empty string")
    return cleaned


def _unique(items: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def _data_file(filename: str) -> Path | None:
    for folder in (settings.theory_dir, settings.coaching_styles_dir):
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    return None


def _expected(case: dict, case_id: str) -> tuple[list[str], set[str], dict[str, str]]:
    expected_ids = _unique(_string_list(case.get("relevant_docs"), case_id, "relevant_docs"))
    if not expected_ids:
        raise ValueError(f"{case_id}: relevant_docs is empty")
    expected_files = _string_list(case.get("relevant_files") or [], case_id, "relevant_files")
    file_to_id = {filename: doc_id for doc_id, filename in zip(expected_ids, expected_files)}
    return expected_ids, set(expected_files), file_to_id


def _label(source: str, file_to_id: dict[str, str]) -> str:
    mapped = file_to_id.get(source)
    if mapped:
        return mapped
    return source or "?"


def score_documents(
    case: dict,
    documents: list[Document],
    k: int,
    fallback_id: str,
    *,
    error: str | None = None,
    latency_ms: float | None = None,
) -> GoldenResult:
    """Score already retrieved chunks against the expected source files."""
    case_id = _case_id(case, fallback_id)
    expected_ids, expected_files, file_to_id = _expected(case, case_id)
    if error is not None:
        return GoldenResult(
            case_id=case_id,
            useful=0,
            found=0,
            expected_count=len(expected_ids),
            k=k,
            retrieved=(),
            expected=tuple(expected_ids),
            error=error,
            latency_ms=latency_ms,
        )

    useful = 0
    found: set[str] = set()
    retrieved: list[str] = []
    first_rank: int | None = None
    for rank, document in enumerate(documents[:k], start=1):
        source = str((document.metadata or {}).get("source") or "")
        label = _label(source, file_to_id)
        if label not in retrieved:
            retrieved.append(label)
        if source not in expected_files:
            continue
        useful += 1
        if first_rank is None:
            first_rank = rank
        mapped = file_to_id.get(source)
        if mapped is not None:
            found.add(mapped)

    return GoldenResult(
        case_id=case_id,
        useful=useful,
        found=len(found),
        expected_count=len(expected_ids),
        k=k,
        retrieved=tuple(retrieved),
        expected=tuple(expected_ids),
        first_rank=first_rank,
        latency_ms=latency_ms,
    )


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _shown(value: float) -> float:
    """Return the score as printed, so the mark matches the two decimals."""
    return float(f"{value:.2f}")


def _mark(value: float, band: tuple[float, float]) -> str:
    """Parenthetical acceptable range, then a mark inside or outside the band."""
    low, high = band
    flag = "✅" if low <= _shown(value) <= high else "❌"
    return f"(acceptable: {low:.2f}-{high:.2f}) {flag}"


def _join(items: tuple[str, ...] | list[str]) -> str:
    return ",".join(items) if items else "-"


def _print_golden_header(title: str, total: int, k: int) -> None:
    print(f"\n{title} ({total} questions, k={k})", flush=True)
    print(
        f"Precision@{k} = chunks from an expected file / {k}. "
        f"Recall@{k} = expected documents present in the top {k} / expected documents. "
        f"F1@{k} = harmonic mean of Precision@{k} and Recall@{k}. "
        f"RR@{k} = 1 / rank of the first relevant chunk (0 if none). "
        f"MRR@{k} is the mean of those reciprocal ranks.",
        flush=True,
    )


def _print_golden_row(row: GoldenResult, k: int) -> None:
    if row.error:
        print(f"{row.case_id:<6} ERROR  {row.error}", flush=True)
        return
    rank = "-" if row.first_rank is None else str(row.first_rank)
    print(
        f"{row.case_id:<6} "
        f"P@{k}={row.precision:.2f} ({row.useful}/{k})  "
        f"R@{k}={row.recall:.2f} ({row.found}/{row.expected_count})  "
        f"F1@{k}={row.f1:.2f}  "
        f"RR@{k}={row.reciprocal_rank:.2f} (rank {rank})  "
        f"retrieved={_join(row.retrieved)}  expected={_join(row.expected)}",
        flush=True,
    )


def _print_golden_summary(rows: list[GoldenResult], k: int) -> None:
    scored = [row for row in rows if row.error is None]
    hits = sum(1 for row in scored if row.recall > 0)
    print(flush=True)
    if not scored:
        print(f"Mean Precision@{k}: n/a", flush=True)
        print(f"Mean Recall@{k}: n/a", flush=True)
        print(f"Mean F1@{k}: n/a", flush=True)
        print(f"MRR@{k}: n/a", flush=True)
        if rows:
            print(f"Hit@{k}: 0.00 (0/{len(rows)}) {_mark(0.0, _HIT_BAND)}", flush=True)
        else:
            print(f"Hit@{k}: n/a", flush=True)
        return
    precision = _mean([row.precision for row in scored])
    recall = _mean([row.recall for row in scored])
    f1 = _mean([row.f1 for row in scored])
    mrr = _mean([row.reciprocal_rank for row in scored])
    hit_rate = hits / len(scored)
    print(f"Mean Precision@{k}: {precision:.2f} {_mark(precision, _PRECISION_BAND)}", flush=True)
    print(f"Mean Recall@{k}: {recall:.2f} {_mark(recall, _RECALL_BAND)}", flush=True)
    print(f"Mean F1@{k}: {f1:.2f} {_mark(f1, _F1_BAND)}", flush=True)
    print(f"MRR@{k}: {mrr:.2f} {_mark(mrr, _MRR_BAND)}", flush=True)
    print(
        f"Hit@{k}: {hit_rate:.2f} ({hits}/{len(scored)}) {_mark(hit_rate, _HIT_BAND)}",
        flush=True,
    )
    latencies = [row.latency_ms for row in scored if row.latency_ms is not None]
    if latencies:
        print(f"Mean retrieval latency: {_mean(latencies):.1f} ms", flush=True)
    if len(scored) != len(rows):
        print(f"Completed without error: {len(scored)}/{len(rows)}", flush=True)


def _excerpt(answer: str) -> str:
    text = " ".join(answer.split())
    if len(text) <= 180:
        return text
    return text[:177] + "..."


def _print_unanswerable(rows: list[UnanswerableResult], total: int) -> None:
    print(f"\nUnanswerable set ({total} questions)", flush=True)
    print(
        "Pass = the answer says the context does not contain the information, "
        "and it matches no hallucination pattern.",
        flush=True,
    )
    for row in rows:
        if row.error:
            print(f"{row.case_id:<6} ERROR  {row.error}", flush=True)
            continue
        abstained = "yes" if row.abstained else "no"
        hallucinated = "yes" if row.hallucinated else "no"
        status = "pass" if row.passed else "fail"
        print(
            f"{row.case_id:<6} abstained={abstained:<3}  "
            f"hallucination={hallucinated:<3}  {status}",
            flush=True,
        )
        if not row.passed and row.answer:
            print(f"       {_excerpt(row.answer)}", flush=True)

    scored = [row for row in rows if row.error is None]
    passed = sum(1 for row in scored if row.passed)
    abstained = sum(1 for row in scored if row.abstained)
    hallucinated = sum(1 for row in scored if row.hallucinated)
    print(flush=True)
    if scored:
        abstained_rate = abstained / len(scored)
        hallucinated_rate = hallucinated / len(scored)
        passed_rate = passed / len(scored)
        print(
            f"Abstained: {abstained_rate:.2f} ({abstained}/{len(scored)}) "
            f"{_mark(abstained_rate, _ABSTAIN_BAND)}",
            flush=True,
        )
        print(
            f"Hallucination signals: {hallucinated_rate:.2f} ({hallucinated}/{len(scored)}) "
            f"{_mark(hallucinated_rate, _HALLUCINATION_BAND)}",
            flush=True,
        )
        print(
            f"Passed: {passed_rate:.2f} ({passed}/{len(scored)}) {_mark(passed_rate, _PASS_BAND)}",
            flush=True,
        )
    else:
        print("Passed: n/a", flush=True)
    if len(scored) != total:
        print(f"Completed without error: {len(scored)}/{total}", flush=True)
    if rows and rows[-1].error and "is not configured" in rows[-1].error:
        print("Stopped because the provider key is missing.", flush=True)


def _quiet_logs() -> None:
    logging.getLogger().setLevel(logging.WARNING)


def _validate_files(case_id: str, doc_ids: list[str], filenames: list[str], field: str) -> None:
    if len(filenames) != len(doc_ids):
        raise ValueError(f"{case_id}: {field} must list one file per document id")
    for filename in filenames:
        if _data_file(filename) is None:
            raise ValueError(f"{case_id}: data file not found: {filename}")


def _validate_golden(cases: list[dict], label: str) -> None:
    """Check questions and that each cited file exists."""
    for index, case in enumerate(cases, start=1):
        case_id = _case_id(case, f"{label}[{index}]")
        _question(case, case_id)
        _expected(case, case_id)
        doc_ids = _string_list(case.get("relevant_docs"), case_id, "relevant_docs")
        filenames = _string_list(case.get("relevant_files") or [], case_id, "relevant_files")
        _validate_files(case_id, doc_ids, filenames, "relevant_files")


def _validate_unanswerable(cases: list[dict]) -> None:
    for index, case in enumerate(cases, start=1):
        case_id = _case_id(case, f"unanswerable[{index}]")
        _question(case, case_id)
        signals = case.get("hallucination_signals") or []
        _string_list(signals, case_id, "hallucination_signals")
        near_docs = case.get("near_miss_docs") or []
        near_files = case.get("near_miss_files") or []
        if near_docs or near_files:
            _validate_files(
                case_id,
                _string_list(near_docs, case_id, "near_miss_docs"),
                _string_list(near_files, case_id, "near_miss_files"),
                "near_miss_files",
            )


def _answer_text(message: object) -> str:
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


async def _score_golden(
    retriever: HybridRetriever,
    cases: list[dict],
    k: int,
    label: str,
) -> list[GoldenResult]:
    rows: list[GoldenResult] = []
    for index, case in enumerate(cases, start=1):
        fallback = f"{label}[{index}]"
        case_id = _case_id(case, fallback)
        question = _question(case, case_id)
        started = time.perf_counter()
        try:
            documents = await retriever.asearch(question)
        except Exception as exc:
            logger.exception("Retrieval failed for %s", case_id)
            row = score_documents(
                case,
                [],
                k,
                fallback,
                error=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        else:
            row = score_documents(
                case,
                documents,
                k,
                fallback,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        rows.append(row)
        _print_golden_row(row, k)
    return rows


async def _answer_with_rag(question: str, model: BaseChatModel, k: int) -> str:
    result = await search_knowledge(question, k=k)
    blocks: list[str] = []
    for hit in result.hits:
        header = f"[{hit.doc_type}] {hit.source}".strip()
        blocks.append(f"{header}\n{hit.content}")
    context = "\n\n---\n\n".join(blocks) or "(no hits)"
    message = await model.ainvoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Question:\n{question}\n\nRetrieved context:\n{context}"),
        ]
    )
    return _answer_text(message)


async def _score_unanswerable(
    cases: list[dict],
    config: LLMConfig,
    k: int,
) -> list[UnanswerableResult]:
    rows: list[UnanswerableResult] = []
    model = None
    for index, case in enumerate(cases, start=1):
        case_id = _case_id(case, f"unanswerable[{index}]")
        question = _question(case, case_id)
        signals = _string_list(
            case.get("hallucination_signals") or [],
            case_id,
            "hallucination_signals",
        )
        try:
            if model is None:
                model = LLMFactory.create_client(config).get_llm_model()
            answer = await _answer_with_rag(question, model, k)
        except ValueError as exc:
            logger.error("Unanswerable question %s failed: %s", case_id, exc)
            rows.append(
                UnanswerableResult(
                    case_id=case_id,
                    abstained=False,
                    hallucinated=False,
                    answer="",
                    error=str(exc),
                )
            )
            if "is not configured" in str(exc):
                break
            continue
        except Exception as exc:
            logger.exception("Unanswerable question %s failed", case_id)
            rows.append(
                UnanswerableResult(
                    case_id=case_id,
                    abstained=False,
                    hallucinated=False,
                    answer="",
                    error=str(exc),
                )
            )
            continue

        rows.append(
            UnanswerableResult(
                case_id=case_id,
                abstained=abstains(answer),
                hallucinated=hallucination_pattern(answer, signals) is not None,
                answer=answer,
            )
        )
    return rows


def _print_coverage(count: int, docs: list[Document]) -> None:
    types = Counter(str((doc.metadata or {}).get("doc_type") or "unknown") for doc in docs)
    sources = Counter(str((doc.metadata or {}).get("source") or "unknown") for doc in docs)
    print("=== RAG coverage ===", flush=True)
    print(f"collection_count: {count}", flush=True)
    print(f"loaded_documents: {len(docs)}", flush=True)
    print("by_doc_type:", flush=True)
    for key, value in sorted(types.items()):
        print(f"  {key}: {value}", flush=True)
    print("top_sources:", flush=True)
    for key, value in sources.most_common(10):
        print(f"  {key}: {value}", flush=True)


async def _load_coverage() -> tuple[int, list[Document]]:
    try:
        count = await asyncio.to_thread(collection_count)
        docs = await asyncio.to_thread(load_all_documents)
    except Exception as exc:
        raise SystemExit(
            f"Could not reach Chroma at {settings.chroma_host}:{settings.chroma_port}: {exc}"
        ) from exc
    return count, docs


async def run_evaluation(config: LLMConfig, k: int | None = None) -> None:
    """Print coverage, retrieval metrics, and the unanswerable-set report."""
    cutoff = settings.hybrid_k if k is None else k
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 1:
        raise ValueError("k must be a positive integer.")

    golden_cases = load_cases(GOLDEN_PATH)
    unanswerable_cases = load_cases(UNANSWERABLE_PATH)
    coaching_cases = load_cases(COACHING_PATH)
    _validate_golden(golden_cases, "golden")
    _validate_golden(coaching_cases, "coaching")
    _validate_unanswerable(unanswerable_cases)

    print(
        f"Scoring {len(golden_cases)} golden questions and "
        f"{len(unanswerable_cases)} unanswerable questions (k={cutoff}).",
        flush=True,
    )
    count, docs = await _load_coverage()
    _print_coverage(count, docs)
    if count <= 0 or not docs:
        raise SystemExit(
            "Chroma collection is empty. Start the stack so bootstrap ingests "
            "theory before running evaluate_rag.py."
        )

    print("\nLoading the hybrid retriever...", flush=True)
    _quiet_logs()
    retriever = await HybridRetriever.aget(cutoff)

    _print_golden_header("Golden set", len(golden_cases), cutoff)
    golden_rows = await _score_golden(retriever, golden_cases, cutoff, "golden")
    _print_golden_summary(golden_rows, cutoff)

    if settings.rag_index_coaching_styles:
        _print_golden_header("Coaching golden set", len(coaching_cases), cutoff)
        coaching_rows = await _score_golden(retriever, coaching_cases, cutoff, "coaching")
        _print_golden_summary(coaching_rows, cutoff)
    else:
        print(
            "\nCoaching golden set skipped: RAG_INDEX_COACHING_STYLES is false. "
            "Playbook questions are scored only when coaching styles are indexed.",
            flush=True,
        )

    print(
        f"\nScoring {len(unanswerable_cases)} unanswerable questions "
        f"with the semantic_query prompt ({config.provider.value}).",
        flush=True,
    )
    unanswerable_rows = await _score_unanswerable(unanswerable_cases, config, cutoff)
    _print_unanswerable(unanswerable_rows, len(unanswerable_cases))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score Precision@k, Recall@k, F1@k, MRR@k, and abstention "
            "on the PDA evaluation sets."
        )
    )
    parser.add_argument(
        "-p",
        "--provider",
        default=None,
        choices=[provider.value for provider in LLMProvider],
        help="LLM provider for the unanswerable set (default: LLM_PROVIDER or openai).",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=None,
        help="Chunks kept per question (default: hybrid_k, 5).",
    )
    return parser.parse_args()


def main() -> None:
    """Validate the sets and print the evaluation report."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _parse_args()
    provider = LLMProvider(args.provider or settings.default_provider)
    config = LLMConfig(provider=provider)
    asyncio.run(run_evaluation(config, k=args.k))


if __name__ == "__main__":
    main()
