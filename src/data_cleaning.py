"""CSV loading and cleaning helpers."""

from pathlib import Path

import pandas as pd


def find_csv_files(folder):
    return list(Path(folder).rglob("*.csv"))


def load_first_csv(folder):
    csv_files = find_csv_files(folder)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {folder}")
    return pd.read_csv(csv_files[0])


def clean_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(".", "_", regex=False)
        .str.replace(" ", "_")
        .str.replace("-", "_")
        .str.replace("/", "_")
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )
    return df


def basic_clean(df):
    df = clean_column_names(df)
    df = df.drop_duplicates()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    return df


def map_possible_columns(df):
    """Maps dataset-specific columns into a standard GreenFlux schema."""
    column_map = {}

    candidates = {
        "light": ["light", "light_intensity", "illumination", "irradiance"],
        "temperature": ["temperature", "temp", "temperature_c"],
        "ph": ["ph", "p_h"],
        "co2": ["co2", "carbon_dioxide", "co2_mg_l"],
        "nitrate": ["nitrate", "no3", "nitrogen"],
        "phosphate": ["phosphate", "po4", "phosphorus"],
        "iron": ["iron", "fe"],
        "population": ["population", "algae_population", "cell_count", "density"],
        "growth_rate": ["growth_rate", "growth", "biomass", "biomass_concentration"],
        "time": ["time", "day", "days", "timestamp"],
    }

    lower_cols = list(df.columns)

    for standard_name, possible_names in candidates.items():
        for name in possible_names:
            matches = [c for c in lower_cols if name in c]
            if matches:
                column_map[matches[0]] = standard_name
                break

    return df.rename(columns=column_map)


def refine_growth_dataframe(df: pd.DataFrame, dataset_source: str) -> pd.DataFrame:
    """Standard GreenFlux growth schema from an already-loaded frame."""
    df = basic_clean(df)
    df = map_possible_columns(df)

    numeric_cols = [
        "light",
        "temperature",
        "ph",
        "co2",
        "nitrate",
        "phosphate",
        "iron",
        "population",
        "growth_rate",
        "salinity",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(how="all")

    if "growth_rate" not in df.columns and "population" in df.columns:
        df["growth_rate"] = df["population"].pct_change()

    df["dataset_source"] = dataset_source
    return df


def refine_growth_data(input_path, output_path):
    df = pd.read_csv(input_path)
    df = refine_growth_dataframe(df, "kaggle_algae_growth")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    return df


def refine_deg_dataframe(df: pd.DataFrame, dataset_source: str = "geo_transcriptomics"):
    """Normalize a differential-expression-like table."""
    import numpy as np

    df = basic_clean(df)

    if "gene_symbol" not in df.columns:
        for alt in ("gene_name", "gene_id", "symbol", "gene", "gene_id_symbol"):
            if alt in df.columns:
                df = df.rename(columns={alt: "gene_symbol"})
                break

    if "gene_symbol" not in df.columns:
        c0 = df.columns[0]
        if str(c0).startswith("unnamed"):
            df = df.rename(columns={c0: "gene_symbol"})

    possible_lfc = [
        c
        for c in df.columns
        if (
            "log2" in c
            or "logfc" in c
            or "fold_change" in c
            or ("lfc" in c and "variation" not in c)
        )
    ]
    if possible_lfc:

        def _lfc_key(col: str) -> tuple[int, str]:
            if "interaction" in col:
                return (0, col)
            if col.endswith("_s") or col.endswith("s") or "_s_" in col:
                return (1, col)
            return (2, col)

        chosen_lfc = sorted(possible_lfc, key=_lfc_key)[0]
        df = df.rename(columns={chosen_lfc: "log2_fold_change"})

    possible_padj = [
        c
        for c in df.columns
        if ("padj" in c or "adjusted" in c or "fdr" in c) and "variation" not in c
    ]
    if possible_padj:

        def _padj_key(col: str) -> tuple[int, str]:
            return (0 if "interaction" in col else 1, col)

        chosen_p = sorted(possible_padj, key=_padj_key)[0]
        df = df.rename(columns={chosen_p: "adjusted_p_value"})

    if "log2_fold_change" in df.columns:
        df["direction"] = np.where(
            df["log2_fold_change"] > 0, "upregulated", "downregulated"
        )

    if "adjusted_p_value" in df.columns:
        df["significant"] = df["adjusted_p_value"] < 0.05
    else:
        df["significant"] = False

    if "gene_description" not in df.columns and "function" in df.columns:
        df["gene_description"] = df["function"].astype(str)

    df["dataset_source"] = dataset_source
    return df


def refine_deg_table(input_path, output_path):
    """Process differential expression table (CSV or Excel)."""
    if str(input_path).endswith(".xlsx"):
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    df = refine_deg_dataframe(df, "geo_transcriptomics")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    return df
