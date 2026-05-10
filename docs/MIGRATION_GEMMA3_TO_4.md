# Migrating defaults from Gemma 3 to Gemma 4

Historical note: earlier prototypes referenced `gemma3:12b` and related API ids. **GreenFlux now defaults to Gemma 4** via `src/model_config.py` (`DEFAULT_OLLAMA_MODEL`).

To run an older Ollama tag locally, set:

```bash
export GREENFLUX_OLLAMA_MODEL=gemma3:12b
```

This does not change hackathon positioning — submissions should standardize on **Gemma 4** per competition rules.
