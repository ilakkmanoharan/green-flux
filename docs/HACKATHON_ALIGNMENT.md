# Gemma 4 Good — hackathon alignment (GreenFlux)

GreenFlux is positioned as **local-first scientific intelligence** for photosynthetic stress adaptation, not “dashboard + chatbot.”

## Ollama track

- Default reasoning path: **Ollama** at `OLLAMA_HOST` with **Gemma 4**, default tag **`gemma4:e4b`** (balanced quality/size on typical workstations). Use **`gemma4:e2b`** for lighter edge hardware or larger **`gemma4:26b` / `gemma4:31b`** when GPU RAM allows — see the [Ollama Gemma 4 library](https://ollama.com/library/gemma4).
- Works offline after models are pulled; suitable for field-education and privacy-sensitive labs.
- Implementation: `src/ollama_client.py`, `src/scientific_reasoning.py`, defaults in `src/model_config.py`.

## Unsloth track

- Training specification: [`training/UNSLOTH_PIPELINE.md`](../training/UNSLOTH_PIPELINE.md).
- Instruction schema: [`instruction_dataset.schema.json`](../training/instruction_dataset.schema.json).
- Target artifact: **GreenFlux-Gemma** → GGUF → `ollama create`.
- **Weights:** not published from this repo yet — pipeline and schema only until a public checkpoint is released.

## Impact — Health & Sciences / Global Resilience

- Microalgae as biosensors of environmental stress; bridges physiology, omics, and biofuel relevance.
- Field/low-connectivity deployment story via offline Ollama.

## Safety & trust

- **RAG** from `data/knowledge/` grounds explanations in curated snippets.
- Explicit uncertainty prompts in system strings (`src/scientific_reasoning.py`).
- Reproducibility: pinned models + retrieval chunk IDs in prompts + optional `GREENFLUX_LOG_REASONING` audit file + static fallback when Ollama is offline.

## Technical depth

- Stack: Streamlit + pandas/plotly + sklearn + optional GEO/Kaggle/ATP3 pipelines + TF-IDF retrieval + Ollama HTTP API.
