"""Load raw downloaded data (see ``private/specifications/dataset-1.md``) or fall back to demo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_cleaning import (
    find_csv_files,
    refine_deg_dataframe,
    refine_growth_dataframe,
)
from src.demo_data import build_demo_deg, build_demo_growth
from src.feature_engineering import add_biofuel_proxies, add_decision_state, add_stress_features
from src.pathway_logic import add_pathway_annotations

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _largest_csv(folder: Path) -> Path | None:
    files = find_csv_files(folder)
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_size)


def _deg_supplementary_priority(path: Path) -> int:
    """Prefer DESeq2 / DEA spreadsheets over generic supplementary tables."""
    n = path.name.lower()
    score = 0
    if "deseq" in n:
        score += 120
    if "dea" in n and "result" in n:
        score += 110
    if "dea" in n:
        score += 80
    if "deg" in n:
        score += 60
    if "diff" in n:
        score += 40
    if n.endswith(".xlsx"):
        score += 25
    if n.endswith(".csv"):
        score += 18
    return score


def try_load_deg_from_geo_folder(geo_acc_dir: Path) -> pd.DataFrame | None:
    """Pick up any supplementary CSV/Excel that looks like a DEG table."""
    candidates = (
        list(geo_acc_dir.rglob("*.csv"))
        + list(geo_acc_dir.rglob("*.xlsx"))
        + list(geo_acc_dir.rglob("*.tsv.gz"))
    )
    candidates.sort(key=lambda p: (_deg_supplementary_priority(p), p.stat().st_size), reverse=True)
    for path in candidates:
        try:
            if path.suffix.lower() == ".xlsx":
                df = pd.read_excel(path)
            elif str(path).endswith(".tsv.gz"):
                df = pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)
            else:
                df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        low = [c.lower() for c in df.columns]

        def _looks_like_deg_column(c: str) -> bool:
            if "variation" in c:
                return False
            return (
                "log2" in c
                or "logfc" in c
                or "fold_change" in c
                or ("lfc" in c and "variation" not in c)
            )

        if any(_looks_like_deg_column(c) for c in low):
            out = refine_deg_dataframe(df, f"geo_{geo_acc_dir.name}")
            if "log2_fold_change" in out.columns:
                return out
    return None


def build_transcriptomics_table() -> pd.DataFrame:
    """Prefer GEO supplementary tables under ``data/raw/geo/<GSE*/``; else synthetic demo."""
    geo_root = RAW / "geo"
    if geo_root.exists():
        preferred = ["GSE146789", "GSE105427"]

        def _geo_sort_key(p: Path) -> tuple[int, str]:
            acc = p.name.upper()
            if acc in preferred:
                return (preferred.index(acc), acc)
            return (len(preferred), acc)

        subs = [
            p
            for p in geo_root.iterdir()
            if p.is_dir() and p.name.upper().startswith("GSE")
        ]
        subs.sort(key=_geo_sort_key)

        for sub in subs:
            loaded = try_load_deg_from_geo_folder(sub)
            if loaded is not None and len(loaded) > 5:
                return add_pathway_annotations(loaded)

    deg = build_demo_deg()
    deg = refine_deg_dataframe(deg, "demo_transcriptomics")
    return add_pathway_annotations(deg)


def build_growth_table() -> pd.DataFrame:
    """
    Priority:

    1. ``data/raw/kaggle_algae_growth/*.csv`` (largest file) — Research on Algae Growth.
    2. ``data/raw/atp3_ufs3/`` bundle — ATP3 UFS-3 Chlorella OpenEI CSVs.
    3. Synthetic demo matching GreenFlux schema.
    """
    kaggle_dir = RAW / "kaggle_algae_growth"
    if kaggle_dir.exists():
        best = _largest_csv(kaggle_dir)
        if best:
            df = pd.read_csv(best, low_memory=False)
            return refine_growth_dataframe(df, "kaggle_algae_growth")

    atp3_dir = RAW / "atp3_ufs3"
    summary = atp3_dir / "summary_combined.csv"
    inst = atp3_dir / "instrumentation_daily.csv"
    if summary.exists() and inst.exists():
        from src.atp3_processing import load_atp3_ufs3_chlorella_bundle

        return load_atp3_ufs3_chlorella_bundle(atp3_dir)

    df = build_demo_growth()
    return refine_growth_dataframe(df, "demo_synthetic")


def build_full_stack() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(growth_df, deg_df)`` ready for feature layers + modeling."""
    growth = build_growth_table()
    growth = add_stress_features(growth)
    growth = add_decision_state(growth)
    growth = add_biofuel_proxies(growth)

    deg = build_transcriptomics_table()
    return growth, deg
