"""
Structured multi-step reasoning outline (spec3 — agentic scientific reasoning).

Produces a hypothesis → evidence → conclusion scaffold without requiring tool calls.
Full agent loops can extend this with Ollama function-calling later.
"""

from __future__ import annotations

from src.scientific_reasoning import scientific_explain


def run_reasoning_chain(
    observations: str,
    *,
    backend: str = "auto",
    use_rag: bool = True,
) -> str:
    """Single augmented prompt that asks the model to emit labeled reasoning sections."""
    task = """Produce a structured scientific analysis with sections:

### Hypothesis
What physiological state is most likely?

### Evidence
Reference environmental cues, stress indices, and pathway direction if mentioned.

### Adaptation logic
Explain growth vs stress vs storage tradeoffs.

### Uncertainty
What additional measurements would reduce ambiguity?

Keep sections concise (bullet lists allowed)."""

    return scientific_explain(task, observations, backend=backend, use_rag=use_rag)
