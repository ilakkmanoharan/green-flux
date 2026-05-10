"""
Gemma 4 Good — single source of truth for default model IDs.

Ollama tags: verify at https://ollama.com/library/gemma4 (e.g. e4b = default “most” build).
Override with environment variable ``GREENFLUX_OLLAMA_MODEL`` at runtime.
"""

from __future__ import annotations

# Ollama: ``ollama pull gemma4:e4b`` (see library for e2b / 26b / 31b variants)
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"

REASONING_STACK_LABEL = "Gemma 4 (Ollama) + RAG"
