# GreenFlux-Gemma — Unsloth fine-tuning pipeline (spec3)

This document specifies how to produce **GreenFlux-Gemma**: a domain-adapted biological reasoning model aligned with the Gemma 4 Good hackathon **Unsloth** track.

## 1. Objective

Fine-tune a Gemma-class decoder (via Unsloth + Hugging Face + LoRA) on instruction pairs covering:

- stress response interpretation  
- pathway reasoning  
- transcriptomics explanation  
- adaptation / metabolic rerouting logic  
- biofuel tradeoffs  

Export weights for **local inference** (GGUF / Ollama).

## 2. Instruction dataset schema

See [`instruction_dataset.schema.json`](instruction_dataset.schema.json). Minimal JSONL row:

```json
{"instruction": "Interpret high salinity with photosynthesis genes downregulated.", "input": "LFC photosynthesis -2.1; lipid synthesis +1.4", "output": "...", "metadata": {"task": "pathway_reasoning", "source": "synthetic"}}
```

### Synthetic generation

1. Sample stress scenarios from `data/knowledge/*.md` + pathway keywords in `src/pathway_logic.py`.  
2. Use **cloud Gemma / Gemini** or human authors to write gold `output` paragraphs (never train on uncorrected hallucinations).  
3. Optionally mine **GEO DE tables** (`data/raw/geo/`) for real gene symbols + fold-changes and ask the teacher model to narrate mechanisms.

## 3. Notebook architecture (recommended layout)

1. **Environment:** CUDA GPU, Python ≥3.10, `pip install unsloth transformers datasets trl bitsandbytes`.  
2. **Load base:** use a **Gemma 4** Hugging Face checkpoint when published (e.g. `google/gemma-4-…-it` — confirm exact repo id on HF before training). Legacy example for smaller GPUs: `google/gemma-2-9b-it-bnb-4bit` — swap for Gemma 4 for Gemma 4 Good submissions.  
3. **LoRA:** `r=16`, `lora_alpha=32`, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`.  
4. **Formatting:** wrap samples in ChatML or Gemma chat template expected by TRL `SFTTrainer`.  
5. **Training:** `max_seq_length=4096`, batch via gradient accumulation, `learning_rate=2e-4`, cosine schedule, 1–3 epochs on ~5k–20k rows (scale with GPU).  
6. **Eval:** held-out perplexity + rubric scoring (biologist checklist: mechanism, uncertainty, no fabricated numbers).  

## 4. Quantization & export

1. Merge LoRA adapters into base weights (Unsloth helpers).  
2. Export **GGUF** via `llama.cpp` conversion scripts or Unsloth export utilities.  
3. **Ollama:** create `Modelfile`:

```dockerfile
FROM ./greenflux-gemma.gguf
TEMPLATE """..."""
PARAMETER temperature 0.35
```

Then `ollama create greenflux-gemma -f Modelfile` and `ollama run greenflux-gemma`.

## 5. Inference benchmarking

- Latency / tokens per second on target hardware (Apple Silicon vs NVIDIA).  
- Compare zero-shot base Gemma vs GreenFlux-Gemma on fixed rubric prompts.  

## 6. Safety & trust

- Retrieval grounding (`data/knowledge`) at inference time reduces hallucination.  
- Log prompt + retrieved chunk IDs + model hash for reproducibility.  
- Confidence: optional secondary head or ask model to self-rate uncertainty (calibrate separately).

## 7. Hackathon alignment summary

| Track | How this pipeline helps |
| ----- | ------------------------ |
| **Unsloth** | LoRA fine-tuning + GGUF + Ollama export |
| **Ollama** | Same artifacts run locally without cloud |
| **Safety & Trust** | Grounding + evaluation rubric + reproducible exports |
| **Health & Sciences** | Algal stress physiology domain adaptation |
