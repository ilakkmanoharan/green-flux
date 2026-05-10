#!/usr/bin/env python3
"""Write ``data/processed/*.parquet`` and train sklearn models.

Uses ``src.data_pipeline.build_full_stack()``:

1. Prefers ``data/raw/kaggle_algae_growth`` (Kaggle Research on Algae Growth).
2. Else ``data/raw/atp3_ufs3`` (ATP3 UFS-3 OpenEI bundle — see dataset-1.md).
3. Else synthetic demo.

Transcriptomics: GEO supplementary CSV under ``data/raw/geo/<GSE*>`` if present,
otherwise synthetic DEG demo.

Run downloads first, e.g.::

    python -m src.data_download atp3
    python -m src.data_download geo   # SOFT metadata; add supplementary CSVs manually if needed
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import modeling
from src.data_pipeline import build_full_stack


def main():
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    growth, deg = build_full_stack()

    growth_path = processed / "algae_growth.parquet"
    growth.to_parquet(growth_path, index=False)
    print(f"Wrote {len(growth)} rows -> {growth_path} ({growth['dataset_source'].iloc[0]})")

    gm, gs = modeling.train_growth_model(growth)
    dm, da = modeling.train_decision_state_model(growth)
    lm, ls = modeling.train_lipid_model(growth)
    print(
        "Models:",
        f"growth R2={gs}" if gm else "growth skipped",
        f"decision acc={da}" if dm else "decision skipped",
        f"lipid R2={ls}" if lm else "lipid skipped",
    )

    deg_path = processed / "chlorella_deg.parquet"
    deg.to_parquet(deg_path, index=False)
    print(f"Wrote {len(deg)} rows -> {deg_path}")


if __name__ == "__main__":
    main()
