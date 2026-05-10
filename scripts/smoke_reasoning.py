#!/usr/bin/env python3
"""Quick check: Ollama up + one non-empty chat round-trip (Gemma 4 Good verification)."""

from __future__ import annotations

import os
import sys

# Ensure project root on path when run as scripts/smoke_reasoning.py
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.model_config import DEFAULT_OLLAMA_MODEL
from src.ollama_client import ollama_available, ollama_base_url, ollama_chat


def main() -> int:
    host = ollama_base_url()
    model = os.getenv("GREENFLUX_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    print(f"OLLAMA_HOST (effective base): {host}")
    print(f"GREENFLUX_OLLAMA_MODEL: {model}")

    if not ollama_available():
        print("SKIP: Ollama not reachable — start Ollama and pull Gemma 4, e.g. ollama pull gemma4:e4b")
        return 0

    text = ollama_chat(
        "Reply with exactly one word: OK",
        model=model,
        system="You are a concise assistant.",
        temperature=0.1,
        num_predict=32,
    )
    assert text and len(text.strip()) > 0, "empty response from Ollama"
    print("SMOKE OK:", repr(text[:200]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
