#!/usr/bin/env python3
"""Generate Kaggle-ready Jupyter notebooks (nbformat v4). Run from repo root optional."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    # Split into logical lines for nicer JSON diff
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1] + "\n"] if parts[-1] != "" else [])


def write_nb(name: str, cells: list[dict]) -> None:
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": META, "cells": cells}
    path = HERE / name
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("Wrote", path)


BOOTSTRAP = '''import os
import sys
from pathlib import Path

# --- Locate GreenFlux repository (writable copy on Kaggle Input — see gf_kaggle_utils) ---
_REPO_CANDIDATES = [
    Path("/kaggle/working/green-flux"),
    Path("/kaggle/working/green-flux-repo"),
    Path("/kaggle/input/green-flux"),
    Path("/kaggle/input/greenflux"),
    Path.cwd(),
]
REPO = next((p for p in _REPO_CANDIDATES if (p / "src" / "data_pipeline.py").is_file()), None)
if REPO is None:
    raise FileNotFoundError(
        "GreenFlux sources not found. On Kaggle: add this repo as an Input dataset named "
        "`green-flux`, or clone your fork to `/kaggle/working/green-flux`."
    )
REPO = REPO.resolve()

NOTEBOOK_UTILS = REPO / "notebooks"
for p in (REPO, NOTEBOOK_UTILS):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gf_kaggle_utils as gf

REPO = gf.materialize_writable_repo(REPO)
os.chdir(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ROOT = REPO
print("GreenFlux root:", ROOT)
'''

PIP_CELL = '''# Core deps for pipelines + plots (Streamlit not required in notebooks)
%pip install -q pandas numpy pyarrow scikit-learn plotly scipy requests openpyxl duckdb joblib "GEOparse>=2.0" kagglehub
'''

NB01 = [
    md(
        """# GreenFlux — End-to-end data pipeline

This notebook mirrors **`scripts/prepare_demo_data.py`**: it builds the **growth** table (stress features, decision states, biofuel proxies) and the **transcriptomics / DEG-style** table used by the Streamlit app.

## Run on Kaggle

1. **Add this repository** as a [Kaggle Dataset](https://www.kaggle.com/docs/datasets) named **`green-flux`** (zip the repo or import from GitHub), **or** clone your fork into `/kaggle/working/green-flux` in the optional cell below.
2. *(Recommended)* Attach [**Research on Algae Growth**](https://www.kaggle.com/datasets/rukenmissonnier/research-on-algae-growth-in-the-laboratory). The helper copies CSV/ZIP into `data/raw/kaggle_algae_growth/` so `build_growth_table()` prefers it over ATP3 / synthetic demo data.
3. *(Optional)* Attach the [**ATP3 UFS-3**](https://catalog.data.gov/dataset/unified-field-study-3-ufs-3) CSV bundle via notebook `02` if you want OpenEI Chlorella pond data without manual upload.

Artifacts (parquet previews) are written under **`/kaggle/working/greenflux_outputs`** on Kaggle, or `data/processed/` locally.
"""
    ),
    md("## Optional: clone on Kaggle\nIf you did not attach the repo as an Input dataset, uncomment and run once."),
    code(
        '''# !git clone --depth 1 https://github.com/<your-org>/green-flux.git /kaggle/working/green-flux
'''
    ),
    code(PIP_CELL),
    code(
        BOOTSTRAP
        + """
_dest = gf.copy_kaggle_algae_growth_dataset(ROOT)
print("Kaggle algae growth staging:", _dest)
"""
    ),
    code(
        '''from src.data_pipeline import build_full_stack

growth, deg = build_full_stack()
print("growth rows:", len(growth), "| deg rows:", len(deg))
print("growth source:", growth["dataset_source"].iloc[0] if "dataset_source" in growth.columns else "?")
'''
    ),
    code(
        '''import pandas as pd
pd.set_option("display.max_columns", 40)
display(growth.head(3))
display(deg.head(3))
'''
    ),
    code(
        '''import plotly.express as px

col_x = "overall_stress_index" if "overall_stress_index" in growth.columns else None
col_y = "growth_rate" if "growth_rate" in growth.columns else None
if col_x and col_y:
    fig = px.scatter(growth, x=col_x, y=col_y, color="decision_state" if "decision_state" in growth.columns else None, title="Growth vs overall stress")
    fig.show()
else:
    print("Missing columns for scatter — inspect growth.columns:", list(growth.columns)[:25])
'''
    ),
    code(
        '''import pandas as pd

out_dir = gf.artifact_dir(ROOT)
growth_path = out_dir / "nb_algae_growth.parquet"
deg_path = out_dir / "nb_chlorella_deg.parquet"
growth.to_parquet(growth_path, index=False)
deg.to_parquet(deg_path, index=False)
print("Wrote:", growth_path)
print("Wrote:", deg_path)
'''
    ),
]

NB02 = [
    md(
        """# Download public layers (ATP3 UFS-3 + optional GEO)

Pulls open data described in `src/data_download.py`:

- **ATP3 UFS-3** Chlorella CSVs via HTTPS (no API key).
- **GEO** SOFT + supplementary files for recommended series *(slow; large downloads)* — disabled by default.

Run **Notebook 01** first if you have not installed packages / resolved `ROOT`. You can also paste the bootstrap cell from 01 here.
"""
    ),
    code(PIP_CELL),
    code(BOOTSTRAP),
    code(
        '''from src.data_download import download_atp3_ufs3_chlorella_bundle

raw_atp3 = download_atp3_ufs3_chlorella_bundle(ROOT / "data" / "raw" / "atp3_ufs3")
print("ATP3 bundle:", raw_atp3)
'''
    ),
    md(
        """### Optional GEO transcriptomics (heavy)

Uncomment to fetch GSE146789 / GSE105427 SOFT + supplementary spreadsheets. Requires stable network and disk space."""
    ),
    code(
        '''# Warning: long-running; only enable when you need real GEO tables for DEG.

# from src.data_download import download_recommended_geo_for_greenflux
# download_recommended_geo_for_greenflux()

print("GEO download skipped by default.")
'''
    ),
    code(
        '''from src.data_pipeline import build_full_stack

growth2, deg2 = build_full_stack()
print(len(growth2), len(deg2))
'''
    ),
]

NB03 = [
    md(
        """# Train sklearn baselines + export parquet

Uses **`src.modeling`** RandomForest models on the engineered growth frame — same training path as `scripts/prepare_demo_data.py`.

Prerequisite: run Notebook **01** (or ensure `build_full_stack()` runs successfully).
"""
    ),
    code(PIP_CELL),
    code(BOOTSTRAP),
    code(
        '''from src.data_pipeline import build_full_stack
from src import modeling

growth, _deg = build_full_stack()

gm, gs = modeling.train_growth_model(growth)
dm, da = modeling.train_decision_state_model(growth)
lm, ls = modeling.train_lipid_model(growth)

print("growth R2:", gs)
print("decision acc:", da)
print("lipid R2:", ls)

out_dir = gf.artifact_dir(ROOT)
growth.to_parquet(out_dir / "nb_train_growth.parquet", index=False)
print("Saved parquet to", out_dir)
'''
    ),
]


def main() -> None:
    write_nb("01_greenflux_pipeline_overview.ipynb", NB01)
    write_nb("02_download_public_data.ipynb", NB02)
    write_nb("03_sklearn_training_export.ipynb", NB03)


if __name__ == "__main__":
    main()
