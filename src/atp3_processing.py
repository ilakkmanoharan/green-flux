"""Load ATP3 UFS-3 (OpenEI) CSVs into GreenFlux growth schema.

Matches sources listed in ``private/specifications/dataset-1.md`` (ATP3 UFS).
Uses UFS-3 Chlorella vulgaris LRB-AZ-1201 resources from data.openei.org (UFS-3 catalog).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_cleaning import basic_clean, refine_growth_dataframe


def _first_col(cols: list[str], *needles: str) -> str | None:
    for c in cols:
        cl = c.lower()
        if all(n.lower() in cl for n in needles):
            return c
    return None


def load_atp3_ufs3_chlorella_bundle(raw_dir: Path) -> pd.DataFrame:
    """
    Expect files from ``download_atp3_ufs3_chlorella_bundle``:

    - ``summary_combined.csv`` — pond operations / harvest summary
    - ``instrumentation_daily.csv`` — daily PAR, pH, temp, salinity
    - ``composition.csv`` (optional) — protein / FAME lipids / carbohydrates
    """
    summary_path = raw_dir / "summary_combined.csv"
    inst_path = raw_dir / "instrumentation_daily.csv"
    comp_path = raw_dir / "composition.csv"

    if not summary_path.exists() or not inst_path.exists():
        raise FileNotFoundError(
            f"ATP3 bundle incomplete under {raw_dir}; "
            "run src.data_download.download_atp3_ufs3_chlorella_bundle()"
        )

    summary = basic_clean(pd.read_csv(summary_path, low_memory=False))
    inst = basic_clean(pd.read_csv(inst_path, low_memory=False))

    # Chlorella vulgaris LRB-AZ-1201 only
    sc = _first_col(list(summary.columns), "strain")
    ic = _first_col(list(inst.columns), "strain")
    if sc:
        summary = summary[summary[sc].astype(str).str.contains("LRB", na=False)]
    if ic:
        inst = inst[inst[ic].astype(str).str.contains("LRB", na=False)]

    dt_s = _first_col(list(summary.columns), "date") or "datetime"
    dt_i = _first_col(list(inst.columns), "date")

    summary["_day"] = pd.to_datetime(summary[dt_s], errors="coerce").dt.normalize()
    inst["_day"] = pd.to_datetime(inst[dt_i], errors="coerce").dt.normalize()

    inst_num = inst.select_dtypes(include=[np.number]).columns.tolist()
    inst_num = [c for c in inst_num if c != "_day"]
    inst_daily = inst.groupby("_day", dropna=False)[inst_num].mean().reset_index()

    sum_num = summary.select_dtypes(include=[np.number]).columns.tolist()
    sum_num = [c for c in sum_num if c != "_day"]
    sum_daily = summary.groupby("_day", dropna=False)[sum_num].mean().reset_index()

    # Inner join aligns pond chemistry with instrumentation so biomass/PAR share timestamps.
    merged = sum_daily.merge(inst_daily, on="_day", how="inner", suffixes=("_sum", "_inst"))

    cols = merged.columns.tolist()

    def col(*parts: str) -> str | None:
        hit = _first_col(cols, *parts)
        if hit:
            return hit
        for suf in ("_sum", "_inst"):
            hit = _first_col([c for c in cols if c.endswith(suf)], *parts)
            if hit:
                return hit
        return None

    day0 = merged["_day"].min()
    out = pd.DataFrame()
    out["_day"] = merged["_day"]
    out["time"] = (merged["_day"] - day0).dt.days.astype(float)

    temp_col = col("temp")
    if temp_col:
        out["temperature"] = pd.to_numeric(merged[temp_col], errors="coerce")

    ph_col = col("ph")
    if ph_col:
        out["ph"] = pd.to_numeric(merged[ph_col], errors="coerce")

    sal_col = col("sal") or col("salinity")
    if sal_col:
        out["salinity"] = pd.to_numeric(merged[sal_col], errors="coerce")

    no3_col = col("no3") or col("nitrate")
    if no3_col:
        out["nitrate"] = pd.to_numeric(merged[no3_col], errors="coerce")

    p_col = col("p_mg") or col("p", "mg")
    if p_col:
        out["phosphate"] = pd.to_numeric(merged[p_col], errors="coerce")

    par_col = col("par") or col("umol")
    if par_col:
        out["light"] = pd.to_numeric(merged[par_col], errors="coerce")

    bio_col = col("afdw") or col("dw", "g", "l")
    if bio_col:
        out["population"] = pd.to_numeric(merged[bio_col], errors="coerce")

    out["co2"] = np.nan
    out["iron"] = np.nan

    if comp_path.exists():
        comp = basic_clean(pd.read_csv(comp_path, low_memory=False))
        stc = _first_col(list(comp.columns), "strain")
        if stc:
            comp = comp[comp[stc].astype(str).str.contains("LRB", na=False)]
        lip_c = _first_col(list(comp.columns), "fam") or _first_col(
            list(comp.columns), "lipid"
        )
        dt_c = _first_col(list(comp.columns), "datetime") or _first_col(
            list(comp.columns), "date"
        )
        if lip_c and dt_c:
            comp["_day"] = pd.to_datetime(comp[dt_c], errors="coerce").dt.normalize()
            lip_day = comp.groupby("_day")[lip_c].mean().reset_index()
            lip_day.columns = ["_day", "_lipid_pct"]
            out = out.merge(lip_day, on="_day", how="left")
            out["lipid_content_pct"] = out["_lipid_pct"]
            out = out.drop(columns=["_lipid_pct"], errors="ignore")

    out = out.sort_values("time").reset_index(drop=True)
    if "population" in out.columns:
        out["population"] = (
            pd.to_numeric(out["population"], errors="coerce")
            .interpolate(limit_direction="both")
        )
        out["growth_rate"] = out["population"].pct_change(fill_method=None)

    out = out.drop(columns=["_day"], errors="ignore")

    gf = refine_growth_dataframe(out, "atp3_ufs3_chlorella")
    return gf
