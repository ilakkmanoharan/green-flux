# GreenFlux — Kaggle-ready notebooks

These notebooks mirror the **data pipeline**, **public downloads**, and **sklearn training** paths used by the Streamlit app (`scripts/prepare_demo_data.py`, `src/data_pipeline.py`, `src/modeling.py`).

| Notebook | Purpose |
| -------- | ------- |
| [`01_greenflux_pipeline_overview.ipynb`](01_greenflux_pipeline_overview.ipynb) | Resolve repo paths on Kaggle or locally, optionally stage the **Research on Algae Growth** CSVs, run `build_full_stack()`, plot a quick chart, export parquet. |
| [`02_download_public_data.ipynb`](02_download_public_data.ipynb) | Download **ATP3 UFS-3** OpenEI CSVs over HTTPS; optional GEO fetch *(commented out — slow)*; rebuild stacks. |
| [`03_sklearn_training_export.ipynb`](03_sklearn_training_export.ipynb) | Train RandomForest baselines (`growth`, `decision_state`, `lipid`) and save parquet under the artifact directory. |

Shared helper: [`gf_kaggle_utils.py`](gf_kaggle_utils.py) (path detection, Kaggle Input staging, output folder).

Regenerate `.ipynb` files after editing cell templates:

```bash
python3 notebooks/_write_ipynb.py
```

---

## Running on Kaggle

### 1. Provide this repository

Pick **one**:

- **Dataset (recommended):** Zip this repo (or use Kaggle’s GitHub dataset import). Name the dataset **`green-flux`** so it appears as `/kaggle/input/green-flux/` with `src/` at that root. If Kaggle adds a suffix like `green-flux-master`, rename the folder inside the archive or set **`GREENFLUX_REPO_ROOT`** in Kaggle → Settings → Environment (absolute path to the folder that contains `src/`).

  Read-only Input trees cannot receive downloads or `models/*.pkl`. On first run, `gf_kaggle_utils.materialize_writable_repo()` copies the repo from `/kaggle/input/...` into **`/kaggle/working/green-flux-repo`** and the notebooks `chdir` there.

- **Git clone:** In the optional cell of notebook `01`, clone your fork into `/kaggle/working/green-flux` (already writable — no extra copy).

### 2. Attach public data (optional)

- [**Research on Algae Growth**](https://www.kaggle.com/datasets/rukenmissonnier/research-on-algae-growth-in-the-laboratory) — attach as an additional Input. Notebook `01` copies CSV/ZIP into `data/raw/kaggle_algae_growth/` when the dataset slug contains both `algae` and `growth`.

### 3. Dependencies

Notebooks install packages via `%pip install` (pandas, pyarrow, sklearn, plotly, `GEOparse`, `kagglehub`, etc.). Streamlit is **not** required for these kernels.

### 4. Outputs

On Kaggle, artifacts go to **`/kaggle/working/greenflux_outputs/`** (parquet and any models written under `models/` relative to the repo working directory). Download from the Output tab.

---

## Running locally

From the repository root:

```bash
python3 -m pip install -r requirements.txt
jupyter lab notebooks/01_greenflux_pipeline_overview.ipynb
```

Ensure the kernel’s working directory is the repo root *or* `/kaggle/working/green-flux`-style layout so `src/` imports resolve (notebook `01` changes into the detected root automatically).

---

## Relation to `training/notebooks/`

The [`training/notebooks/`](../training/notebooks/) folder is reserved for **Unsloth / LoRA** training per [`training/UNSLOTH_PIPELINE.md`](../training/UNSLOTH_PIPELINE.md). The notebooks **here** focus on **EDA-style pipelines and baselines** suitable for public Kaggle Kernels.
