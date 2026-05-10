"""
Core scientific reasoning orchestrator (spec3): RAG + local Ollama + static fallback.

Backend priority (default ``auto``):
1. Ollama (local Gemma 4 / compatible chat model)
2. Static fallback paragraph
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.gemma_explainer import FALLBACK, build_prompt
from src.model_config import DEFAULT_OLLAMA_MODEL
from src.ollama_client import ollama_available, ollama_chat

SYSTEM_RAG = """You are Gemma 4, the scientific reasoning engine for GreenFlux (Photosynthetic Decision Systems).
Use ONLY general biological knowledge plus the RETRIEVED CONTEXT and USER DATA below.
If evidence is insufficient, say what is uncertain. Do not invent numeric measurements.
Address any user of the app (not a judging panel): start with Hi or Hello; never mention judges or hackathon evaluators."""

SYSTEM_BASE = """You are Gemma 4, the scientific reasoning engine for GreenFlux (Photosynthetic Decision Systems).
Ground answers in algal physiology, stress ecology, and transcriptomics concepts.
If data are insufficient, state uncertainty explicitly.
Address any user of the app (not a judging panel): start with Hi or Hello; never mention judges or hackathon evaluators."""


def format_rag_block(retrieved: list[tuple[str, str, float]]) -> str:
    lines = []
    for cid, body, score in retrieved:
        lines.append(f"--- [{cid}] (relevance={score:.3f}) ---\n{body}")
    return "\n\n".join(lines) if lines else "(no retrieval hits)"


def _maybe_log_reasoning_audit(
    task: str,
    chunk_ids: list[str],
    route: str,
    model: str | None,
) -> None:
    """Append one JSON line to ``logs/reasoning_audit.jsonl`` when ``GREENFLUX_LOG_REASONING=1``."""
    if os.getenv("GREENFLUX_LOG_REASONING", "").strip().lower() not in ("1", "true", "yes"):
        return

    log_path = Path("logs/reasoning_audit.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    task_bytes = task.encode("utf-8", errors="replace")[:8000]
    h = hashlib.sha256(task_bytes).hexdigest()[:16]
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "task_hash": h,
        "chunk_ids": chunk_ids,
        "route": route,
        "model": model,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def scientific_explain(
    task: str,
    context: str,
    *,
    backend: str = "auto",
    use_rag: bool = True,
    rag_top_k: int = 4,
    ollama_model: str | None = None,
) -> str:
    """
    ``backend``: ``auto`` \| ``ollama`` \| ``fallback``.

    Legacy ``cloud`` is treated like ``auto`` (local Ollama only; no remote API).

    ``use_rag``: augment prompt with TF-IDF chunks from ``data/knowledge/*.md``.
    """
    backend = (backend or "auto").lower().strip()
    if backend == "cloud":
        backend = "auto"

    prompt_core = build_prompt(task, context)

    retrieved: list[tuple[str, str, float]] = []
    if use_rag:
        try:
            from src.rag.knowledge_store import get_knowledge_store

            store = get_knowledge_store()
            q = f"{task}\n{context}"[:8000]
            retrieved = store.retrieve(q, top_k=rag_top_k)
        except Exception:
            retrieved = []

    chunk_ids = [cid for cid, _, _ in retrieved]
    rag_block = format_rag_block(retrieved)
    augmented = (
        f"{prompt_core}\n\n## RETRIEVED CONTEXT\n{rag_block}"
        if use_rag
        else prompt_core
    )

    def finish(text: str, route: str, model: str | None = None) -> str:
        _maybe_log_reasoning_audit(task, chunk_ids, route, model)
        return text

    resolved_ollama = (
        (ollama_model or os.getenv("GREENFLUX_OLLAMA_MODEL") or "").strip()
        or DEFAULT_OLLAMA_MODEL
    )
    ollama_use_model = ollama_model or os.getenv("GREENFLUX_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL

    def try_ollama() -> str | None:
        if not ollama_available():
            if backend == "ollama":
                return (
                    "Ollama selected but not reachable at `OLLAMA_HOST`. "
                    f"Start Ollama and pull Gemma 4, e.g. `ollama pull {DEFAULT_OLLAMA_MODEL}`."
                )
            return None
        try:
            return ollama_chat(
                augmented,
                model=ollama_use_model,
                system=SYSTEM_RAG if use_rag else SYSTEM_BASE,
                temperature=float(os.getenv("GREENFLUX_REASONING_TEMP", "0.35")),
            )
        except Exception as e:
            return f"[Ollama error] {e}\n\n{FALLBACK.strip()}"

    if backend == "fallback":
        return finish(FALLBACK.strip(), route="fallback", model=None)

    if backend == "ollama":
        out = try_ollama()
        if out is None:
            return finish(FALLBACK.strip(), route="ollama_skip", model=resolved_ollama)
        return finish(out, route="ollama", model=resolved_ollama)

    # auto
    out = try_ollama()
    if out is not None:
        return finish(out, route="ollama", model=resolved_ollama)

    return finish(FALLBACK.strip(), route="fallback_chain", model=None)
