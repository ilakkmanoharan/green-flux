"""Pathway keywords and annotation for transcriptomics tables."""

import pandas as pd

PATHWAY_KEYWORDS = {
    "Photosynthesis": [
        "photosystem",
        "chlorophyll",
        "light harvesting",
        "lhc",
        "psii",
        "psi",
    ],
    "Calvin Cycle": ["rubisco", "carbon fixation", "calvin", "ribulose"],
    "TCA Cycle": [
        "citrate",
        "isocitrate",
        "succinate",
        "fumarate",
        "malate dehydrogenase",
    ],
    "Glycolysis": [
        "glycolysis",
        "glucose",
        "phosphoglycerate",
        "pyruvate kinase",
    ],
    "Pyruvate Metabolism": ["pyruvate", "acetyl-coa", "pyruvate dehydrogenase"],
    "Fatty Acid Biosynthesis": ["fatty acid", "acyl-acp", "desaturase", "elongase"],
    "TAG / Lipid Storage": [
        "triacylglycerol",
        "tag",
        "dgat",
        "glycerolipid",
        "phosphatidate",
    ],
    "DNA Repair": ["dna repair", "mismatch", "excision", "repair"],
    "Transport / Ion Homeostasis": [
        "abc transporter",
        "transporter",
        "ion",
        "sodium",
        "potassium",
    ],
    "Protein Synthesis / Ribosome": ["ribosome", "translation", "protein synthesis"],
    "Oxidative Stress Response": ["oxidative", "ros", "peroxidase", "catalase"],
}


def assign_pathway_from_text(text: str) -> str:
    t = text.lower()
    for pathway, keywords in PATHWAY_KEYWORDS.items():
        for keyword in keywords:
            if keyword.lower() in t:
                return pathway
    return "Other / Unknown"


def assign_pathway_row(row: pd.Series) -> str:
    text = " ".join(str(v).lower() for v in row.values)
    return assign_pathway_from_text(text)


def add_pathway_annotations(df):
    df = df.copy()
    if "pathway_group" in df.columns:
        return df

    text_col = None
    for c in ("gene_description", "description", "pathway", "gene_symbol", "gene_name"):
        if c in df.columns:
            text_col = c
            break

    if text_col:
        df["pathway_group"] = df[text_col].astype(str).map(assign_pathway_from_text)
    else:
        df["pathway_group"] = df.apply(assign_pathway_row, axis=1)

    return df
