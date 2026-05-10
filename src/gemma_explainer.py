"""Shared prompts and static fallback for GreenFlux reasoning (local Ollama only)."""

from __future__ import annotations

import os

from src.model_config import DEFAULT_OLLAMA_MODEL


def build_prompt(task, context):
    return f"""
You are Gemma 4, acting as a scientific reasoning assistant for GreenFlux:
a Photosynthetic Decision Systems web app.

The app studies algae and Chlorella as primitive life systems that respond to
environmental stress through growth changes, pathway shifts, metabolic rerouting,
and biofuel-relevant lipid accumulation.

Task:
{task}

Selected data / context:
{context}

Explain clearly:
1. What stress response may be happening?
2. Which pathways may be changing?
3. What adaptation logic does this suggest?
4. Is this growth mode, stress mode, dormancy mode, recovery mode, or lipid storage mode?
5. Why does this matter for understanding life adaptation or biofuel production?

Audience and tone: you are speaking to everyone using the app — scientists, students, and curious readers — not a judging panel. Begin your answer with **Hi** or **Hello** (and optionally “GreenFlux users” or similar). Do **not** mention judges, hackathon evaluators, or scoring.

Keep the explanation scientifically grounded but clear for a broad audience.
"""


FALLBACK = f"""
No local reasoning backend available.

**Ollama** — install [Ollama](https://ollama.com/), run `ollama pull {DEFAULT_OLLAMA_MODEL}`, and ensure `OLLAMA_HOST` is reachable (default http://127.0.0.1:11434).

Fallback interpretation: algae under elevated environmental stress often reduce
division rates and reallocate carbon toward maintenance, protective pathways, and
sometimes neutral lipid storage. High nutrient limitation or salinity typically
suppresses photosynthetic efficiency while upregulating glycolysis and lipid
assembly routes — consistent with a shift from rapid growth toward survival and
storage-oriented metabolism.
"""


def explain_with_gemma(task, context):
    """Delegates to :func:`src.scientific_reasoning.scientific_explain` (Ollama → fallback)."""
    from src.scientific_reasoning import scientific_explain

    use_rag = os.getenv("GREENFLUX_USE_RAG", "1").strip() not in ("0", "false", "no")
    _m = os.getenv("GREENFLUX_OLLAMA_MODEL")
    ollama_resolved = _m.strip() if _m and _m.strip() else None
    return scientific_explain(
        task,
        context,
        backend=os.getenv("GREENFLUX_REASONING_BACKEND", "auto"),
        use_rag=use_rag,
        ollama_model=ollama_resolved,
    )
