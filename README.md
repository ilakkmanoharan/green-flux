# GreenFlux

**Photosynthetic Decision Systems** — interactive algae / *Chlorella* stress adaptation explorer with **local-first Gemma 4 reasoning** (Ollama), retrieval-augmented prompts, dashboards, transcriptomics views, and what-if simulation.

## Gemma 4 in this project

1. **Problem → pipeline:** Environmental and omics-style data live in the Streamlit UI. User questions and numeric/table context are merged into a prompt. **TF-IDF retrieval** over curated markdown in `data/knowledge/` augments the prompt for grounded biology. The prompt is sent to **Gemma 4 on Ollama** (`OLLAMA_HOST`) when the daemon is up and the model is pulled. If Ollama is unavailable, a **static scientific fallback** paragraph is shown (no cloud LLM API).

2. **Model identifiers**
   - **Local (Ollama):** `GREENFLUX_OLLAMA_MODEL` — default **`gemma4:e4b`** (see [Ollama Gemma 4 library](https://ollama.com/library/gemma4); other tags include `gemma4:e2b`, `gemma4:26b`, `gemma4:31b`).

3. **File map**

| File | Role |
| ---- | ---- |
| [`src/scientific_reasoning.py`](src/scientific_reasoning.py) | RAG assembly, backend routing, optional `GREENFLUX_LOG_REASONING` audit lines |
| [`src/ollama_client.py`](src/ollama_client.py) | Ollama HTTP `/api/chat` |
| [`src/rag/knowledge_store.py`](src/rag/knowledge_store.py) | TF-IDF retrieval over `data/knowledge/` |
| [`src/gemma_explainer.py`](src/gemma_explainer.py) | Shared prompt template and fallback copy |

4. **Reproduction:** Install [Ollama](https://ollama.com/), run `ollama pull gemma4:e4b`, then `streamlit run app.py`. Sidebar → **Reasoning backend: Auto** uses Ollama when `http://127.0.0.1:11434` is up. Confirm the **Ollama model** field matches the tag you pulled.

See [`docs/GEMMA4_CAPABILITIES.md`](docs/GEMMA4_CAPABILITIES.md) for an honest feature matrix (RAG, tools, multimodal). Fine-tuning is documented in [`training/UNSLOTH_PIPELINE.md`](training/UNSLOTH_PIPELINE.md); **published weights are not included in this repo yet** — pipeline only until a public artifact ships.

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 scripts/prepare_demo_data.py
streamlit run app.py
```

### Local Gemma 4 (recommended)

1. Install [Ollama](https://ollama.com/).  
2. Pull Gemma 4, e.g. `ollama pull gemma4:e4b`.  
3. Start the app; sidebar → **Reasoning backend: Auto** uses Ollama when `http://127.0.0.1:11434` is up.

### Growth datasets (CSV → parquet)

- Processed growth tables live under **`data/processed/`** as **`algae_growth*.parquet`** (the default demo is `algae_growth.parquet`; transcriptomics use separate files such as `chlorella_deg.parquet`).
- In the app sidebar, **Active growth dataset** picks which of those parquet files drives **Growth Explorer** and other growth tabs.
- To add another table: open **Data Playground**, upload a CSV, set **Dataset id**, and click **Save to data/processed** — this writes `algae_growth_<id>.parquet` and selects it automatically. Use **Reload processed data** if a file changed on disk outside the app.

Copy [.env.example](.env.example) to `.env` and adjust if needed.

Environment variables:

| Variable | Purpose |
| -------- | ------- |
| `OLLAMA_HOST` | Ollama API base (default `http://127.0.0.1:11434`) |
| `GREENFLUX_OLLAMA_MODEL` | Ollama tag (default `gemma4:e4b`) |
| `GREENFLUX_REASONING_BACKEND` | `auto` \| `ollama` \| `fallback` (`cloud` in old configs is treated like `auto`) |
| `GREENFLUX_USE_RAG` | `1` / `0` — retrieval from `data/knowledge/` |
| `GREENFLUX_LOG_REASONING` | Set `1` to append audit JSON lines to `logs/reasoning_audit.jsonl` |

### Architecture (high level)

```text
Streamlit UI → dashboards + user context
            → TF-IDF retrieval (data/knowledge/*.md)
            → scientific_reasoning.scientific_explain()
                 → Ollama (local Gemma 4)
                 → static fallback
```

See [`docs/HACKATHON_ALIGNMENT.md`](docs/HACKATHON_ALIGNMENT.md) and [`training/UNSLOTH_PIPELINE.md`](training/UNSLOTH_PIPELINE.md) for Unsloth / Ollama track details.

### Smoke check (optional)

With Ollama running and the model pulled:

```bash
python3 scripts/smoke_reasoning.py
```

## Repository layout (core)

| Path | Role |
| ---- | ---- |
| `app.py` | Streamlit application |
| `src/model_config.py` | Default Gemma 4 Ollama tag |
| `src/scientific_reasoning.py` | Core reasoning orchestrator |
| `src/ollama_client.py` | Ollama HTTP client |
| `src/rag/knowledge_store.py` | Lightweight retrieval |
| `src/agents/scientific_agent.py` | Structured reasoning chain |
| `data/knowledge/` | Curated markdown chunks for RAG |
| `training/` | Unsloth / instruction dataset specs |

## Data pipeline

Raw downloads and processed parquets are documented in the main project docs; run `python3 src/data_download.py atp3` etc. as needed.
