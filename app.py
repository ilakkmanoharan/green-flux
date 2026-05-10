"""
GreenFlux: Photosynthetic Decision Systems — Streamlit MVP.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.demo_data import build_demo_deg, build_demo_growth
from src.feature_engineering import (
    add_biofuel_proxies,
    add_decision_state,
    add_stress_features,
)
from src.gemma_explainer import explain_with_gemma
from src.model_config import DEFAULT_OLLAMA_MODEL, REASONING_STACK_LABEL
from src.modeling import heuristic_what_if, predict_row_vector
from src.ollama_client import ollama_available, ollama_base_url
from src.pathway_logic import add_pathway_annotations
from src.visualizations import correlation_heatmap, radar_biofuel_metrics

PROCESSED_DIR = Path("data/processed")
PROCESSED_GROWTH = PROCESSED_DIR / "algae_growth.parquet"
PROCESSED_DEG = PROCESSED_DIR / "chlorella_deg.parquet"
GROWTH_PARQUET_GLOB = "algae_growth*.parquet"
SESSION_ACTIVE_GROWTH_PARQUET = "growth_dataset_parquet_name"


def list_growth_parquet_paths() -> list[Path]:
    """Parquet files under ``data/processed/`` that belong to the growth stack (not DEG, etc.)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(PROCESSED_DIR.glob(GROWTH_PARQUET_GLOB))
    if PROCESSED_GROWTH in paths:
        paths = [PROCESSED_GROWTH] + [p for p in paths if p != PROCESSED_GROWTH]
    return paths


def sanitize_growth_slug(name: str) -> str:
    s = (name or "").strip().lower().replace(" ", "_")
    s = re.sub(r"[^a-z0-9_-]+", "", s)
    return (s[:80] if s else "upload")


def prepare_uploaded_growth_df(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    out = df.copy()
    if "dataset_source" not in out.columns:
        out["dataset_source"] = source_label
    return out


def ensure_demo_parquet():
    """Bootstrap demo files so first run works without running scripts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not PROCESSED_GROWTH.exists():
        g = build_demo_growth()
        g = add_stress_features(g)
        g = add_decision_state(g)
        g = add_biofuel_proxies(g)
        g.to_parquet(PROCESSED_GROWTH, index=False)
    if not PROCESSED_DEG.exists():
        d = build_demo_deg()
        d = add_pathway_annotations(d)
        d.to_parquet(PROCESSED_DEG, index=False)


@st.cache_data
def load_growth_data(parquet_path: str):
    """Load one growth table from parquet (path string for stable cache keys)."""
    p = Path(parquet_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    return pd.read_parquet(p)


@st.cache_data
def load_deg_data():
    ensure_demo_parquet()
    return pd.read_parquet(PROCESSED_DEG)


def enrich_growth(df: pd.DataFrame) -> pd.DataFrame:
    out = add_stress_features(df.copy())
    out = add_decision_state(out)
    out = add_biofuel_proxies(out)
    return out


def env_var_count(df: pd.DataFrame) -> int:
    candidates = {
        "light",
        "temperature",
        "ph",
        "co2",
        "nitrate",
        "phosphate",
        "iron",
        "salinity",
    }
    return sum(1 for c in candidates if c in df.columns)


OVERVIEW_GEMMA_TEXT = "overview_gemma_text"
OVERVIEW_GEMMA_CFG = "overview_gemma_cfg"


@st.cache_data(
    ttl=3600,
    show_spinner="Calling local Gemma for overview (cached per sidebar settings; first run can take a while)...",
)
def cached_overview_narration(backend: str, use_rag: str, ollama_model: str) -> str:
    """Overview narration — cached so sliders and other tabs do not trigger repeat LLM calls."""
    os.environ["GREENFLUX_REASONING_BACKEND"] = backend
    os.environ["GREENFLUX_USE_RAG"] = use_rag
    os.environ["GREENFLUX_OLLAMA_MODEL"] = ollama_model
    return explain_with_gemma(
        task="overview_narration",
        context=(
            "One paragraph overview for users; emphasize photosynthesis as "
            "information processing and stress as measurable adaptation."
        ),
    )


st.set_page_config(
    page_title="GreenFlux: Photosynthetic Decision Systems",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 GreenFlux: Photosynthetic Decision Systems")
st.caption(
    "Explore how algae and Chlorella adapt to stress through growth, pathway shifts, "
    "and biofuel-relevant metabolic decisions."
)

ensure_demo_parquet()
deg_df = load_deg_data()

with st.sidebar:
    st.header("Growth datasets")
    _paths = list_growth_parquet_paths()
    _names = [p.name for p in _paths]
    if not _names:
        st.error("No growth parquet files found under data/processed/.")
        st.stop()
    if (
        SESSION_ACTIVE_GROWTH_PARQUET not in st.session_state
        or st.session_state[SESSION_ACTIVE_GROWTH_PARQUET] not in _names
    ):
        st.session_state[SESSION_ACTIVE_GROWTH_PARQUET] = _names[0]
    _idx = _names.index(st.session_state[SESSION_ACTIVE_GROWTH_PARQUET])
    _picked = st.selectbox(
        "Active growth dataset",
        _names,
        index=_idx,
        help=(
            "Parquet files matching algae_growth*.parquet in data/processed/. "
            "Upload a CSV in Data Playground and click Save to add one."
        ),
    )
    st.session_state[SESSION_ACTIVE_GROWTH_PARQUET] = _picked

    st.markdown("---")
    st.header("Scientific reasoning engine")
    _backend_labels = {
        "Auto (Ollama → fallback text)": "auto",
        "Ollama only (local)": "ollama",
        "Fallback text only": "fallback",
    }
    _pick = st.selectbox(
        "Reasoning backend",
        list(_backend_labels.keys()),
        index=0,
        help="Gemma 4 Good: local Gemma 4 via Ollama first when Auto is selected.",
    )
    os.environ["GREENFLUX_REASONING_BACKEND"] = _backend_labels[_pick]

    _rag = st.checkbox(
        "RAG: retrieve from data/knowledge/",
        value=True,
        help="TF-IDF retrieval augments prompts with pathway/stress notes.",
    )
    os.environ["GREENFLUX_USE_RAG"] = "1" if _rag else "0"

    _omodel = st.text_input(
        "Ollama model",
        value=os.getenv("GREENFLUX_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        help=f"Example: ollama pull {DEFAULT_OLLAMA_MODEL}",
    )
    os.environ["GREENFLUX_OLLAMA_MODEL"] = _omodel.strip() or DEFAULT_OLLAMA_MODEL

    if ollama_available():
        st.success(f"Ollama OK — {ollama_base_url()}")
    else:
        st.warning("Ollama not reachable — install Ollama or use Fallback-only mode.")

    st.markdown("---")
    st.header("Session")
    if st.button("Reload processed data"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**Data:** growth tables — `data/processed/algae_growth*.parquet`; "
        "DEG table — `chlorella_deg.parquet`. "
        "Run `python scripts/prepare_demo_data.py` to regenerate demo growth + sklearn models."
    )
    st.caption(REASONING_STACK_LABEL)

growth_df = enrich_growth(
    load_growth_data(
        str((PROCESSED_DIR / st.session_state[SESSION_ACTIVE_GROWTH_PARQUET]).resolve())
    )
)

tabs = st.tabs(
    [
        "Overview",
        "Growth Explorer",
        "Stress Response",
        "Pathway Shifts",
        "Biofuel Mode",
        "What-If Simulator",
        "Gemma Explains",
        "Decision Map",
        "Data Playground",
    ]
)

with tabs[0]:
    st.header("Overview")

    st.markdown(
        """
GreenFlux models algae as **primitive photosynthetic decision systems**.
Environmental inputs such as light, nutrients, temperature, salinity, pH, and CO₂
shape biological decisions such as growth, dormancy, metabolic rerouting, and lipid storage.
        """
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows (growth)", len(growth_df))
    c2.metric("Dataset sources", growth_df["dataset_source"].nunique())
    c3.metric("Environmental variables", env_var_count(growth_df))
    c4.metric("Stress categories", growth_df["stress_category"].astype(str).nunique())
    c5.metric(
        "Pathway groups (DEG)",
        deg_df["pathway_group"].nunique() if "pathway_group" in deg_df.columns else 0,
    )

    st.subheader("Input → decision → output")
    st.markdown(
        """
**Environmental inputs** → **Stress sensing** → **Pathway reprogramming** → **Observable output**
(growth, dormancy, lipid storage, productivity).
        """
    )

    _rb = os.environ.get("GREENFLUX_REASONING_BACKEND", "auto")
    _rr = os.environ.get("GREENFLUX_USE_RAG", "1")
    _rm = os.environ.get("GREENFLUX_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    _cfg = (_rb, _rr, _rm)
    st.caption(
        "Local Gemma runs only when you click below — other tabs no longer wait on every interaction."
    )
    if st.button("Generate AI overview with Gemma", key="overview_gemma_btn"):
        st.session_state[OVERVIEW_GEMMA_TEXT] = cached_overview_narration(_rb, _rr, _rm)
        st.session_state[OVERVIEW_GEMMA_CFG] = _cfg
    _stored_cfg = st.session_state.get(OVERVIEW_GEMMA_CFG)
    _stored_text = st.session_state.get(OVERVIEW_GEMMA_TEXT)
    if _stored_text and _stored_cfg == _cfg:
        st.info(_stored_text)
    elif _stored_text and _stored_cfg != _cfg:
        st.warning(
            "Reasoning settings changed since this overview was generated — click **Generate** again to refresh."
        )

with tabs[1]:
    st.header("Growth Explorer")

    numeric_cols = growth_df.select_dtypes(include="number").columns.tolist()
    filt = growth_df.copy()
    if "dataset_source" in filt.columns:
        sources = filt["dataset_source"].unique().tolist()
        pick = st.multiselect("Dataset source", sources, default=sources)
        filt = filt[filt["dataset_source"].isin(pick)]

    c1, c2 = st.columns(2)
    with c1:
        if "light" in filt.columns:
            light_rng = st.slider(
                "Light filter",
                float(filt["light"].min()),
                float(filt["light"].max()),
                (
                    float(filt["light"].quantile(0.1)),
                    float(filt["light"].quantile(0.9)),
                ),
            )
            filt = filt[filt["light"].between(*light_rng)]
    with c2:
        if "temperature" in filt.columns:
            temp_rng = st.slider(
                "Temperature filter (°C)",
                float(filt["temperature"].min()),
                float(filt["temperature"].max()),
                (
                    float(filt["temperature"].quantile(0.1)),
                    float(filt["temperature"].quantile(0.9)),
                ),
            )
            filt = filt[filt["temperature"].between(*temp_rng)]

    x_col = st.selectbox("X-axis", numeric_cols, index=min(0, len(numeric_cols) - 1))
    y_col = st.selectbox(
        "Y-axis",
        numeric_cols,
        index=min(1, len(numeric_cols) - 1) if len(numeric_cols) > 1 else 0,
    )
    color_options = [
        c
        for c in ["decision_state", "stress_category", "dataset_source"]
        if c in filt.columns
    ] + numeric_cols
    color_col = st.selectbox("Color by", color_options)

    fig = px.scatter(
        filt,
        x=x_col,
        y=y_col,
        color=color_col,
        hover_data=[c for c in filt.columns[:12]],
    )
    st.plotly_chart(fig, use_container_width=True)

    r1, r2 = st.columns(2)
    with r1:
        if {"temperature", "light", "population"}.issubset(filt.columns):
            heat = filt.groupby(
                [
                    pd.cut(filt["temperature"], 12),
                    pd.cut(filt["light"], 12),
                ],
                observed=False,
            )["population"].mean().unstack()
            # Interval index/columns from pd.cut are not JSON-serializable for Plotly
            heat.index = heat.index.map(str)
            heat.columns = heat.columns.map(str)
            fig_h = px.imshow(
                heat,
                labels=dict(x="Light bins", y="Temperature bins", color="Mean population"),
                title="Growth heatmap: temperature × light",
            )
            st.plotly_chart(fig_h, use_container_width=True)
    with r2:
        ch = correlation_heatmap(filt)
        if ch:
            st.plotly_chart(ch, use_container_width=True)

    if {"light", "nitrate", "population"}.issubset(filt.columns):
        fig3 = px.scatter_3d(
            filt.sample(min(800, len(filt))),
            x="light",
            y="nitrate",
            z="population",
            color="overall_stress_index",
            title="3D: light × nitrate × population",
        )
        st.plotly_chart(fig3, use_container_width=True)

    sample = filt[[x_col, y_col]].describe().to_string()
    if st.button("Explain this growth pattern with Gemma"):
        st.write(explain_with_gemma(task="growth_pattern", context=sample))

with tabs[2]:
    st.header("Stress Response Explorer")

    scat = growth_df.copy()
    fig = px.histogram(
        scat,
        x="overall_stress_index",
        color=scat["stress_category"].astype(str),
        nbins=45,
        title="Overall stress index distribution",
    )
    st.plotly_chart(fig, use_container_width=True)

    if "growth_rate" in scat.columns:
        fig2 = px.scatter(
            scat.sample(min(2000, len(scat))),
            x="overall_stress_index",
            y="growth_rate",
            color="decision_state",
            title="Stress vs growth",
        )
        st.plotly_chart(fig2, use_container_width=True)

    pie_df = (
        scat["stress_category"].astype(str).value_counts().reset_index()
    )
    pie_df.columns = ["category", "count"]
    fig_pie = px.pie(pie_df, names="category", values="count", title="Stress category mix")
    st.plotly_chart(fig_pie, use_container_width=True)

    if "time" in scat.columns:
        traj = (
            scat.sort_values("time")
            .rolling(window=40, min_periods=5)
            .mean(numeric_only=True)
        )
        fig_l = px.line(
            traj,
            x="time",
            y="overall_stress_index",
            title="Smoothed stress trajectory over time (demo)",
        )
        st.plotly_chart(fig_l, use_container_width=True)

    if st.button("Ask Gemma about stress on this dataset"):
        ctx = scat[
            ["overall_stress_index", "growth_rate", "decision_state"]
        ].describe(include="all").to_string()
        st.write(explain_with_gemma(task="stress_interpretation", context=ctx))

with tabs[3]:
    st.header("Pathway Shift Explorer")

    pathway_summary_text = ""

    if deg_df.empty:
        st.warning("No transcriptomics rows loaded.")
    else:
        d = deg_df.copy()
        if "pathway_group" in d.columns and "log2_fold_change" in d.columns:
            pathway_summary = (
                d.groupby("pathway_group")["log2_fold_change"]
                .mean()
                .reset_index()
                .sort_values("log2_fold_change")
            )
            pathway_summary_text = pathway_summary.to_string()

            fig = px.bar(
                pathway_summary,
                x="log2_fold_change",
                y="pathway_group",
                orientation="h",
                title="Average log2 fold change by pathway group",
            )
            st.plotly_chart(fig, use_container_width=True)

            heat = (
                d.pivot_table(
                    index="pathway_group",
                    columns="condition",
                    values="log2_fold_change",
                    aggfunc="mean",
                )
                .fillna(0)
            )
            fig_h = px.imshow(
                heat,
                aspect="auto",
                labels=dict(x="Condition", y="Pathway", color="Mean log2FC"),
                title="Pathway × condition heatmap",
            )
            st.plotly_chart(fig_h, use_container_width=True)

        if {"log2_fold_change", "adjusted_p_value"}.issubset(d.columns):
            fig_v = px.scatter(
                d,
                x="log2_fold_change",
                y=-np.log10(d["adjusted_p_value"].clip(lower=1e-12)),
                color="pathway_group" if "pathway_group" in d.columns else None,
                hover_data=["gene_symbol"] if "gene_symbol" in d.columns else [],
                title="Volcano plot (demo statistics)",
            )
            st.plotly_chart(fig_v, use_container_width=True)

        num_cols = d.select_dtypes(include="number").columns.tolist()
        feat_cols = [c for c in num_cols if c.startswith("log") or "expression" in c]
        if len(feat_cols) >= 2:
            fig_pca = px.scatter(
                d,
                x=feat_cols[0],
                y=feat_cols[1],
                color="pathway_group" if "pathway_group" in d.columns else None,
                title="Feature scatter (proxy for PCA when many numeric cols exist)",
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        if st.button("Explain pathway shifts with Gemma"):
            summ = pathway_summary_text or d.head(40).to_string()
            st.write(explain_with_gemma(task="pathway_shift", context=summ))

with tabs[4]:
    st.header("Biofuel Mode Explorer")
    st.markdown(
        "Stress adaptation connects to **biomass productivity**, **lipid content**, "
        "and combined biofuel-relevant scores (demo proxies when ATP3 is not loaded)."
    )

    y_options = [
        c
        for c in growth_df.columns
        if any(
            k in c.lower()
            for k in ("lipid", "biomass", "growth", "biofuel", "productivity")
        )
    ]
    if y_options:
        y_col = st.selectbox("Output metric", y_options)
        fig = px.scatter(
            growth_df.sample(min(2500, len(growth_df))),
            x="overall_stress_index",
            y=y_col,
            color="decision_state",
            title=f"{y_col} vs stress",
        )
        st.plotly_chart(fig, use_container_width=True)

        sample_row = growth_df.iloc[growth_df["biofuel_efficiency_score"].idxmax()].to_dict()
        fig_r = radar_biofuel_metrics(sample_row)
        st.plotly_chart(fig_r, use_container_width=True)

        fig2 = px.scatter(
            growth_df.sample(min(2000, len(growth_df))),
            x="biomass_productivity",
            y="lipid_content_pct",
            color="overall_stress_index",
            title="Biomass vs lipid tradeoff (demo)",
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No lipid/biomass columns found.")

    if st.button("Gemma: biofuel tradeoff"):
        st.write(
            explain_with_gemma(
                task="biofuel_tradeoff",
                context=growth_df[
                    ["overall_stress_index", "lipid_content_pct", "biomass_productivity"]
                ]
                .describe()
                .to_string(),
            )
        )

with tabs[5]:
    st.header("What-If Simulator")

    light = st.slider("Light intensity", 0.0, 1000.0, 300.0)
    temperature = st.slider("Temperature °C", 0.0, 50.0, 25.0)
    ph = st.slider("pH", 3.0, 12.0, 7.5)
    co2 = st.slider("CO₂", 0.0, 1000.0, 300.0)
    nitrate = st.slider("Nitrate", 0.0, 100.0, 30.0)
    phosphate = st.slider("Phosphate", 0.0, 100.0, 20.0)
    iron = st.slider("Iron", 0.0, 100.0, 10.0)
    salinity = st.slider("Salinity (ppt proxy)", 0.0, 5.0, 0.5)

    feats = {
        "light": light,
        "temperature": temperature,
        "ph": ph,
        "co2": co2,
        "nitrate": nitrate,
        "phosphate": phosphate,
        "iron": iron,
        "salinity": salinity,
        "nutrient_stress_score": max(0, 1 - (nitrate + phosphate + iron) / 200),
        "temperature_stress_score": abs(temperature - 25) / 25,
        "ph_stress_score": abs(ph - 7.5) / 7.5,
        "co2_limitation_score": max(0, 1 - co2 / 1000),
        "light_stress_score": abs(light / 1000 - 0.5) * 2,
        "salinity_stress_score": salinity / 5,
        "overall_stress_index": None,
    }
    stress_terms = [
        feats["nutrient_stress_score"],
        feats["temperature_stress_score"],
        feats["ph_stress_score"],
        feats["co2_limitation_score"],
        feats["light_stress_score"],
        feats["salinity_stress_score"],
    ]
    feats["overall_stress_index"] = float(np.mean(stress_terms))

    pred_g = predict_row_vector(feats, "growth_model")
    pred_d = predict_row_vector(feats, "decision_state_model")
    pred_l = predict_row_vector(feats, "lipid_model")
    heur = heuristic_what_if(feats)

    st.subheader("Predictions")
    pc1, pc2, pc3 = st.columns(3)
    pc1.metric(
        "Growth rate (model)",
        f"{pred_g:.4f}" if isinstance(pred_g, (float, int)) else "n/a",
    )
    pc2.metric(
        "Decision state (model)",
        str(pred_d) if pred_d is not None else heur["predicted_adaptation_mode"],
    )
    pc3.metric(
        "Lipid % (model)",
        f"{float(pred_l):.1f}" if isinstance(pred_l, (float, int)) else heur["predicted_lipid_tendency_pct"],
    )

    st.json({**heur, "note": "Heuristic baseline; sklearn overrides when models/*.pkl exist."})

    scenario = f"""
light={light}, temp={temperature}, pH={ph}, CO2={co2},
nitrate={nitrate}, phosphate={phosphate}, iron={iron}, salinity={salinity}
"""

    if st.button("Explain adaptation logic with Gemma"):
        st.write(explain_with_gemma(task="what_if_simulation", context=scenario))

with tabs[6]:
    st.header("Gemma Explains")

    structured = st.checkbox(
        "Structured reasoning chain (hypothesis → evidence → adaptation → uncertainty)",
        value=False,
        help="Uses the agentic scaffold in src/agents/scientific_agent.py",
    )

    mode = st.radio(
        "Quick prompts",
        (
            "Explain selected chart",
            "Explain stress response",
            "Explain pathway changes",
            "Explain adaptation logic",
            "Explain biofuel tradeoff",
            "Generate demo narration",
        ),
        horizontal=True,
    )

    user_question = st.text_area(
        "Ask Gemma about algae stress, pathways, adaptation logic, or biofuel output.",
        placeholder="e.g. Why does salinity increase lipid storage in Chlorella?",
    )

    extra = st.text_area("Optional extra context (paste stats or notes)", height=120)

    if st.button("Ask Gemma") and user_question:
        ctx = f"{mode}\n\nQuestion:\n{user_question}\n\nContext:\n{extra}"
        if structured:
            from src.agents.scientific_agent import run_reasoning_chain

            st.write(
                run_reasoning_chain(
                    ctx,
                    backend=os.getenv("GREENFLUX_REASONING_BACKEND", "auto"),
                    use_rag=os.getenv("GREENFLUX_USE_RAG", "1") == "1",
                )
            )
        else:
            st.write(explain_with_gemma(task="freeform_question", context=ctx))

with tabs[7]:
    st.header("Decision Map")

    st.markdown(
        """
```
Environmental Input
        ↓
Stress Sensing
        ↓
Pathway Reprogramming
        ↓
Metabolic Rerouting
        ↓
Observable Output

Example:
High Salinity
        ↓
ROS / Ion Stress
        ↓
Photosynthesis ↓, Calvin Cycle ↓, TCA ↓, Glycolysis ↑
        ↓
Acetyl-CoA + NADPH rerouting
        ↓
TAG / Lipid Accumulation
```
        """
    )

    st.markdown(
        """
**Salinity stress** → **ROS / ion imbalance** → **Photosynthesis & TCA down, glycolysis up**
→ **Acetyl-CoA + NADPH rerouting** → **TAG / lipid accumulation**
        """
    )

with tabs[8]:
    st.header("Data Playground")

    uploaded_file = st.file_uploader("Upload CSV (algae / Chlorella)", type=["csv"])

    df_play = None
    if uploaded_file:
        df_play = pd.read_csv(uploaded_file)
        st.dataframe(df_play.head(50))
        _stem = sanitize_growth_slug(Path(uploaded_file.name).stem)
        _new_id = st.text_input(
            "Dataset id (saved as algae_growth_<id>.parquet)",
            value=_stem,
            help="Used in the filename and as dataset_source if your CSV has no dataset_source column.",
        )
        if st.button("Save to data/processed", type="primary"):
            slug = sanitize_growth_slug(_new_id)
            out_path = PROCESSED_DIR / f"algae_growth_{slug}.parquet"
            try:
                raw = prepare_uploaded_growth_df(df_play, source_label=slug)
                enriched = enrich_growth(raw)
                PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                enriched.to_parquet(out_path, index=False)
                st.session_state[SESSION_ACTIVE_GROWTH_PARQUET] = out_path.name
                load_growth_data.clear()
                st.success(f"Saved `{out_path}`. It is now selected in the sidebar.")
                st.rerun()
            except Exception as e:
                st.error(f"Could not save: {e}")
    else:
        df_play = growth_df
        st.caption("Showing processed growth data until you upload a CSV.")

    numeric_cols = df_play.select_dtypes(include="number").columns.tolist()

    chart_kind = st.selectbox(
        "Chart type",
        (
            "Scatter",
            "Line",
            "Bar",
            "Box",
            "Histogram",
            "Heatmap (correlation)",
        ),
    )

    if len(numeric_cols) >= 2:
        x = st.selectbox("X", numeric_cols, index=0)
        y = st.selectbox("Y", numeric_cols, index=min(1, len(numeric_cols) - 1))

        sub = df_play[[x, y]].dropna()
        if chart_kind == "Scatter":
            fig = px.scatter(sub, x=x, y=y, title=f"{y} vs {x}")
        elif chart_kind == "Line":
            fig = px.line(sub.sort_values(x), x=x, y=y)
        elif chart_kind == "Bar":
            agg = sub.groupby(x)[y].mean().reset_index()
            fig = px.bar(agg, x=x, y=y)
        elif chart_kind == "Box":
            fig = px.box(df_play, x=x, y=y)
        elif chart_kind == "Histogram":
            fig = px.histogram(df_play, x=x, nbins=40)
        else:
            fig = correlation_heatmap(df_play)

        if fig:
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df_play.describe(include="all").T)

    if st.button("Gemma: explain this table subset"):
        st.write(
            explain_with_gemma(
                task="data_playground_summary",
                context=df_play.describe(include="all").to_string(),
            )
        )
