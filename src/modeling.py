"""Train baseline sklearn models for growth, decision state, and lipid tendency."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "light",
    "temperature",
    "ph",
    "co2",
    "nitrate",
    "phosphate",
    "iron",
    "salinity",
    "nutrient_stress_score",
    "temperature_stress_score",
    "ph_stress_score",
    "co2_limitation_score",
    "light_stress_score",
    "salinity_stress_score",
    "overall_stress_index",
]

MODEL_DIR = Path("models")


def train_growth_model(df):
    available_features = [f for f in FEATURES if f in df.columns]

    model_df = df.dropna(subset=["growth_rate"])
    if len(model_df) < 15:
        return None, None

    X = model_df[available_features].copy()
    X = X.fillna(X.median(numeric_only=True))
    y = model_df["growth_rate"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=8,
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    score = r2_score(y_test, preds)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "growth_model.pkl")

    meta = {"features": available_features, "target": "growth_rate"}
    joblib.dump(meta, MODEL_DIR / "growth_model_meta.pkl")

    return model, score


def train_decision_state_model(df):
    available_features = [f for f in FEATURES if f in df.columns]

    model_df = df.dropna(subset=["decision_state"])
    if len(model_df) < 15:
        return None, None

    X = model_df[available_features].copy()
    X = X.fillna(X.median(numeric_only=True))

    counts = model_df["decision_state"].value_counts()
    if (counts < 2).any():
        stratify = None
    else:
        stratify = model_df["decision_state"]

    y = model_df["decision_state"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=8,
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "decision_state_model.pkl")
    joblib.dump(
        {"features": available_features, "target": "decision_state"},
        MODEL_DIR / "decision_state_model_meta.pkl",
    )

    return model, acc


def train_lipid_model(df):
    """Predict lipid_content_pct when column exists."""
    if "lipid_content_pct" not in df.columns:
        return None, None

    available_features = [f for f in FEATURES if f in df.columns]
    model_df = df.dropna(subset=["lipid_content_pct"])
    if len(model_df) < 15:
        return None, None

    X = model_df[available_features].copy()
    X = X.fillna(X.median(numeric_only=True))
    y = model_df["lipid_content_pct"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=150, random_state=42, max_depth=8
    )
    model.fit(X_train, y_train)
    score = r2_score(y_test, model.predict(X_test))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "lipid_model.pkl")
    joblib.dump(
        {"features": available_features, "target": "lipid_content_pct"},
        MODEL_DIR / "lipid_model_meta.pkl",
    )

    return model, score


def load_model(name: str):
    path = MODEL_DIR / f"{name}.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def load_meta(name: str):
    path = MODEL_DIR / f"{name}_meta.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def predict_row_vector(features: dict, model_name: str):
    """Single-row prediction using saved model + meta."""
    model = load_model(model_name)
    meta = load_meta(model_name)
    if model is None or meta is None:
        return None

    feats = meta["features"]
    row = np.array([[features.get(f, 0.0) or 0.0 for f in feats]])
    pred = model.predict(row)[0]
    if isinstance(pred, (np.floating, float, np.integer, int)):
        return float(pred)
    return pred


def heuristic_what_if(features: dict) -> dict:
    """Rule-based predictions when models are missing."""
    light = features.get("light") or 0
    temp = features.get("temperature") or 25
    ph = features.get("ph") or 7.5
    co2 = features.get("co2") or 300
    nitrate = features.get("nitrate") or 30
    phosphate = features.get("phosphate") or 20
    iron = features.get("iron") or 10
    salinity = features.get("salinity") or 0

    nutrient_low = (nitrate + phosphate + iron) / 300
    temp_stress = abs(temp - 25) / 25
    ph_stress = abs(ph - 7.5) / 7.5
    light_norm = min(max(light / 1000, 0), 1)
    light_stress = abs(light_norm - 0.5) * 2
    co2_stress = 1 - min(max(co2 / 1000, 0), 1)
    sal_stress = min(salinity / 5, 1)

    stress = (
        nutrient_low * 0.25
        + temp_stress * 0.2
        + ph_stress * 0.15
        + light_stress * 0.15
        + co2_stress * 0.15
        + sal_stress * 0.1
    )
    stress = float(np.clip(stress, 0, 1))

    growth_state = max(0, 1 - stress) * (0.5 + light_norm * 0.5)
    lipid_tendency = 15 + stress * 40 + sal_stress * 15

    if stress < 0.35 and growth_state > 0.55:
        mode = "Growth Mode"
    elif stress < 0.55:
        mode = "Stress Response Mode"
    elif stress < 0.75:
        mode = "Carbon Storage Mode"
    else:
        mode = "Dormancy / Survival Mode"

    pathway = (
        "Photosynthesis and Calvin cycle favored under low stress; "
        "glycolysis and TAG synthesis rise under salinity/nutrient stress."
    )

    return {
        "predicted_stress_score": round(stress, 3),
        "predicted_growth_state": round(growth_state, 3),
        "predicted_lipid_tendency_pct": round(lipid_tendency, 1),
        "predicted_adaptation_mode": mode,
        "predicted_pathway_shift": pathway,
    }
