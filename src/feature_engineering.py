"""Stress scores and biological decision states."""

import numpy as np
import pandas as pd


def safe_normalize(series):
    series = pd.to_numeric(series, errors="coerce")
    min_val = series.min()
    max_val = series.max()
    if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_val) / (max_val - min_val)


def inverse_normalize(series):
    return 1 - safe_normalize(series)


def add_stress_features(df):
    df = df.copy()

    if "nitrate" in df.columns:
        df["nitrate_stress"] = inverse_normalize(df["nitrate"])
    else:
        df["nitrate_stress"] = 0

    if "phosphate" in df.columns:
        df["phosphate_stress"] = inverse_normalize(df["phosphate"])
    else:
        df["phosphate_stress"] = 0

    if "iron" in df.columns:
        df["iron_stress"] = inverse_normalize(df["iron"])
    else:
        df["iron_stress"] = 0

    df["nutrient_stress_score"] = (
        df["nitrate_stress"] + df["phosphate_stress"] + df["iron_stress"]
    ) / 3

    if "temperature" in df.columns:
        optimal_temp = df["temperature"].median()
        temp_range = df["temperature"].max() - df["temperature"].min()
        if temp_range == 0:
            df["temperature_stress_score"] = 0
        else:
            df["temperature_stress_score"] = abs(df["temperature"] - optimal_temp) / temp_range
    else:
        df["temperature_stress_score"] = 0

    if "ph" in df.columns:
        optimal_ph = 7.5
        df["ph_stress_score"] = abs(df["ph"] - optimal_ph) / 7.5
    else:
        df["ph_stress_score"] = 0

    if "co2" in df.columns:
        df["co2_limitation_score"] = inverse_normalize(df["co2"])
    else:
        df["co2_limitation_score"] = 0

    if "light" in df.columns:
        light_norm = safe_normalize(df["light"])
        df["light_stress_score"] = abs(light_norm - 0.5) * 2
    else:
        df["light_stress_score"] = 0

    if "salinity" in df.columns:
        df["salinity_stress_score"] = safe_normalize(df["salinity"])
    else:
        df["salinity_stress_score"] = 0

    stress_cols = [
        "nutrient_stress_score",
        "temperature_stress_score",
        "ph_stress_score",
        "co2_limitation_score",
        "light_stress_score",
        "salinity_stress_score",
    ]

    df["overall_stress_index"] = df[stress_cols].mean(axis=1)

    df["stress_category"] = pd.cut(
        df["overall_stress_index"],
        bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
        labels=["low_stress", "moderate_stress", "high_stress", "extreme_stress"],
    )

    return df


def add_decision_state(df):
    df = df.copy()

    growth = (
        df["growth_rate"]
        if "growth_rate" in df.columns
        else pd.Series(0, index=df.index, dtype=float)
    )
    stress = (
        df["overall_stress_index"]
        if "overall_stress_index" in df.columns
        else pd.Series(0, index=df.index, dtype=float)
    )

    g70 = growth.quantile(0.70) if len(growth.dropna()) else 0
    g40 = growth.quantile(0.40) if len(growth.dropna()) else 0
    g30 = growth.quantile(0.30) if len(growth.dropna()) else 0

    conditions = [
        (growth > g70) & (stress < 0.40),
        (growth <= g70) & (stress.between(0.30, 0.60)),
        (growth <= g40) & (stress > 0.60),
        (growth <= g30) & (stress > 0.75),
    ]

    choices = [
        "Growth Mode",
        "Stress Response Mode",
        "Storage / Lipid Mode",
        "Dormancy / Survival Mode",
    ]

    df["decision_state"] = np.select(conditions, choices, default="Mixed Adaptation Mode")

    return df


def add_biofuel_proxies(df):
    """Derive demo lipid/biomass productivity columns when real ATP3 data is absent."""
    df = df.copy()
    if "overall_stress_index" not in df.columns:
        return df

    pop = df["population"] if "population" in df.columns else pd.Series(1.0, index=df.index)
    pop_n = safe_normalize(pop) if pop.notna().any() else pd.Series(0.5, index=df.index)
    stress = df["overall_stress_index"]

    df["biomass_productivity"] = pop_n * (1 - stress * 0.4)
    df["lipid_content_pct"] = np.clip(15 + stress * 35 + (1 - pop_n) * 10, 5, 55)
    df["lipid_productivity"] = df["biomass_productivity"] * df["lipid_content_pct"] / 100.0
    df["biofuel_efficiency_score"] = (
        df["lipid_productivity"] * 0.6 + df["biomass_productivity"] * 0.4
    )

    return df
