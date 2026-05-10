# Gemma 4 capabilities used in GreenFlux

Facts only (for judges and reproducibility). See `src/model_config.py` for live defaults.

| Capability | Used in GreenFlux? | Where / notes |
| ---------- | ------------------ | ------------- |
| Local inference (Ollama) | Yes | `src/ollama_client.py`, `src/scientific_reasoning.py`; default model tag `gemma4:e4b` |
| RAG grounding | Yes | `src/rag/knowledge_store.py`, chunks under `data/knowledge/` |
| Native **function calling** | No | Orchestration is app-side: Streamlit builds context; the model receives a single merged text prompt. |
| **Multimodal** (image/chart bytes to model) | No | Plotly charts are **not** encoded into the model; prompts use structured **text** summaries and numeric/table context from the UI. |

Future work (not required for the current UI): optional multimodal Gemma 4 path gated by env flag — see `private/hackathan/spec-eval2-repo-fixes.md` §4.
