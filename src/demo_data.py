"""Synthetic datasets so GreenFlux runs before real Kaggle/GEO downloads."""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def build_demo_growth(n: int = 2500) -> pd.DataFrame:
    """Physiology-like rows with standard GreenFlux columns."""
    time = np.linspace(0, 30, n)
    light = RNG.uniform(50, 900, n)
    temperature = RNG.normal(24, 6, n)
    temperature = np.clip(temperature, 10, 38)
    ph = RNG.normal(7.4, 0.8, n)
    ph = np.clip(ph, 6.0, 9.0)
    co2 = RNG.uniform(50, 900, n)
    nitrate = RNG.uniform(5, 80, n)
    phosphate = RNG.uniform(3, 60, n)
    iron = RNG.uniform(2, 40, n)
    salinity = RNG.uniform(0, 4.5, n)

    # Synthetic population dynamics
    stress_proxy = (
        (80 - nitrate) / 80 * 0.25
        + np.abs(temperature - 24) / 20 * 0.25
        + np.abs(ph - 7.5) / 3 * 0.15
        + np.abs(light - 450) / 900 * 0.15
        + salinity / 5 * 0.2
    )
    base_growth = np.clip(1 - stress_proxy, 0.1, 1.0)
    population = 1e6 * (1 + np.sin(time / 5) * 0.2) * base_growth * RNG.uniform(0.85, 1.15, n)
    growth_rate = np.gradient(population) / np.maximum(population, 1)

    df = pd.DataFrame(
        {
            "time": time,
            "light": light,
            "temperature": temperature,
            "ph": ph,
            "co2": co2,
            "nitrate": nitrate,
            "phosphate": phosphate,
            "iron": iron,
            "salinity": salinity,
            "population": population,
            "growth_rate": growth_rate,
            "dataset_source": "demo_synthetic",
        }
    )
    return df


def build_demo_deg(n_genes: int = 400) -> pd.DataFrame:
    """Synthetic DEG-style rows with gene text for pathway annotation."""
    pathways_seed = [
        ("photosystem II reaction center protein", "marine_high_salt", "stationary"),
        ("rubisco small subunit calvin cycle", "freshwater", "exponential"),
        ("citrate synthase TCA cycle metabolism", "marine_high_salt", "stationary"),
        ("glycolysis phosphoglycerate kinase", "marine_high_salt", "stationary"),
        ("triacylglycerol biosynthesis dgat lipid", "marine_high_salt", "stationary"),
        ("abc transporter sodium ion efflux", "marine_high_salt", "stationary"),
        ("ribosomal protein L14 translation", "freshwater", "exponential"),
        ("DNA mismatch repair protein mutS", "marine_high_salt", "stationary"),
        ("fatty acid desaturase omega pathway", "marine_high_salt", "stationary"),
        ("oxidative stress response peroxidase", "marine_high_salt", "stationary"),
    ]

    rows = []
    for i in range(n_genes):
        label, cond, phase = pathways_seed[i % len(pathways_seed)]
        logfc = RNG.normal(-0.8 if "marine" in cond else 0.3, 1.2)
        rows.append(
            {
                "gene_id": f"DEMO_{i:05d}",
                "gene_symbol": f"G{i % 120}",
                "gene_description": f"{label} variant {i}",
                "condition": cond,
                "growth_phase": phase,
                "stress_type": "salinity" if "marine" in cond else "reference",
                "log2_fold_change": logfc,
                "p_value": float(RNG.uniform(0, 0.1)),
                "adjusted_p_value": float(RNG.uniform(0, 0.08)),
            }
        )

    df = pd.DataFrame(rows)
    df["direction"] = np.where(df["log2_fold_change"] > 0, "upregulated", "downregulated")
    df["significant"] = df["adjusted_p_value"] < 0.05
    df["dataset_source"] = "demo_transcriptomics"
    return df
