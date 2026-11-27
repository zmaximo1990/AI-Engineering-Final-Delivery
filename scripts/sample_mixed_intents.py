#!/usr/bin/env python3
"""Five mixed-intent requests against a running PDA mentor API."""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

import httpx


QUESTIONS = [
    (
        "semantic_query",
        "¿Qué es el eje de Normas en el modelo PDA y cómo se interpreta un nivel alto?",
    ),
    (
        "semantic_query",
        "¿Cómo dar feedback a normas altas?",
    ),
    (
        "tool_query",
        "Listá los estudiantes con PDA y las respuestas sin appreciation.",
    ),
    (
        "grade_response",
        "Calificá la ChallengeResponse con id 1. Generá una Appreciation.",
    ),
    (
        "grade_response",
        "Corregí la respuesta id 2 del alumno según la rúbrica del desafío.",
    ),
]


async def wait_job(
    client: httpx.AsyncClient,
    job_id: str,
    *,
    timeout: float,
    auto_approve: bool,
) -> dict[str, Any]:
    started = time.monotonic()
    while True:
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"job {job_id} timed out after {timeout}s")
        resp = await client.get(f"/tasks/{job_id}")
        resp.raise_for_status()
        payload = resp.json()
        status = payload.get("status")
        if status == "AWAITING_APPROVAL" and auto_approve:
            approve = await client.post(
                f"/tasks/{job_id}/approve",
                json={"approved": True},
            )
            approve.raise_for_status()
            await asyncio.sleep(0.5)
            continue
        if status in {"DONE", "FAILED"}:
            return payload
        await asyncio.sleep(1.0)


async def run_one(
    client: httpx.AsyncClient,
    intent: str,
    question: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    t0 = time.monotonic()
    created = await client.post("/tasks", json={"question": question})
    created.raise_for_status()
    job_id = created.json()["job_id"]
    result = await wait_job(client, job_id, timeout=timeout, auto_approve=True)
    elapsed = time.monotonic() - t0
    return {
        "intent": intent,
        "job_id": job_id,
        "status": result.get("status"),
        "elapsed_s": round(elapsed, 2),
        "error": result.get("error") or "",
        "result_preview": (result.get("result") or "")[:240],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Sample mixed intents for endDelivery")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(base_url=args.base_url, timeout=60.0) as client:
        health = await client.get("/health")
        print("health:", health.status_code, health.text)
        for intent, question in QUESTIONS:
            print(f"\n→ [{intent}] {question}")
            try:
                row = await run_one(client, intent, question, timeout=args.timeout)
            except Exception as exc:
                row = {
                    "intent": intent,
                    "job_id": "",
                    "status": "ERROR",
                    "elapsed_s": 0,
                    "error": str(exc),
                    "result_preview": "",
                }
            rows.append(row)
            print(
                f"  job_id={row['job_id']} status={row['status']} "
                f"elapsed={row['elapsed_s']}s error={row['error']!r}"
            )
            if row["result_preview"]:
                print(f"  preview={row['result_preview']!r}")

    ok = sum(1 for r in rows if r["status"] == "DONE")
    fail = len(rows) - ok
    print(f"\nSummary: ok={ok} fail={fail} total={len(rows)}")
    print(
        "Note: semantic_query about feedback a normas altas is richer when "
        "RAG_INDEX_COACHING_STYLES=true and the corpus was re-ingested."
    )


if __name__ == "__main__":
    asyncio.run(main())
