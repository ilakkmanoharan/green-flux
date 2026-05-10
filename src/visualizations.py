"""Plotly helpers for GreenFlux dashboards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
def correlation_heatmap(df: pd.DataFrame, columns: list[str] | None = None):
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    columns = [c for c in columns if c in df.columns]
    if len(columns) < 2:
        return None

    sub = df[columns].dropna()
    if sub.empty:
        return None

    corr = sub.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation matrix",
    )
    return fig


def parallel_coordinates_plot(df: pd.DataFrame, dimensions: list[str], color_col: str):
    cols = [c for c in dimensions + [color_col] if c in df.columns]
    if len(cols) < 3:
        return None
    plot_df = df[cols].dropna()
    if plot_df.empty:
        return None

    fig = px.parallel_coordinates(
        plot_df,
        dimensions=[c for c in dimensions if c in plot_df.columns],
        color=color_col,
    )
    return fig


def radar_biofuel_metrics(row: dict):
    """Radar chart for a single scenario's biofuel-related scores (0–1 scale)."""
    categories = [
        "Biomass",
        "Lipid %",
        "Lipid prod.",
        "Efficiency",
        "Low stress",
    ]
    values = [
        row.get("biomass_productivity", 0.5),
        row.get("lipid_content_pct", 20) / 55,
        row.get("lipid_productivity", 0.3),
        row.get("biofuel_efficiency_score", 0.4),
        1 - row.get("overall_stress_index", 0.5),
    ]
    values = [float(np.clip(v, 0, 1)) for v in values]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]], fill="toself")
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        title="Biofuel profile (normalized demo scores)",
    )
    return fig
