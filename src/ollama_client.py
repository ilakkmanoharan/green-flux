"""Local Gemma 4 / open models via Ollama HTTP API (Gemma 4 Good — local-first track)."""

from __future__ import annotations

import json
import os
from typing import Any

import requests

from src.model_config import DEFAULT_OLLAMA_MODEL

DEFAULT_BASE = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.getenv("GREENFLUX_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def ollama_base_url() -> str:
    return os.getenv("OLLAMA_HOST", DEFAULT_BASE).rstrip("/")


def ollama_tags() -> dict[str, Any] | None:
    """Return parsed JSON from GET /api/tags, or None if Ollama is unreachable."""
    try:
        r = requests.get(f"{ollama_base_url()}/api/tags", timeout=3)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def ollama_available() -> bool:
    return ollama_tags() is not None


def ollama_chat(
    prompt: str,
    *,
    model: str | None = None,
    system: str | None = None,
    temperature: float = 0.35,
    num_predict: int = 1024,
) -> str:
    """
    Non-streaming chat completion via ``POST /api/chat``.

    Compatible with Gemma 4 on Ollama, e.g. ``ollama pull gemma4:e4b``.
    """
    model = model or os.getenv("GREENFLUX_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }

    r = requests.post(
        f"{ollama_base_url()}/api/chat",
        json=payload,
        timeout=600,
    )
    r.raise_for_status()
    data = r.json()
    msg = data.get("message") or {}
    content = (msg.get("content") or "").strip()
    thinking = (msg.get("thinking") or "").strip()
    # Gemma 4 (and similar) sometimes emit only `thinking` with empty `content`
    if content:
        return content
    if thinking:
        return thinking

    err = data.get("error")
    if err:
        raise RuntimeError(str(err))
    raise RuntimeError(json.dumps(data)[:1500])
