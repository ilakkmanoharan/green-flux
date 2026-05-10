"""Chlorella reference assemblies via NCBI Datasets v2 REST API (metadata + optional genome package).

See ``private/specifications/dataset-1.md`` (NCBI genomes / pathway mapping context).
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS_DIR = ROOT / "data" / "annotations" / "genomes"


def _report_url(accession: str) -> str:
    return f"https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/{accession}/dataset_report"


def _download_url(accession: str) -> str:
    return f"https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/{accession}/download"

# Curated starting set (expand freely); accession from dataset-1.md + common search hits.
CHLORELLA_REFERENCE_ASSEMBLIES: list[dict[str, str]] = [
    {
        "accession": "GCA_023343905.1",
        "organism": "Chlorella vulgaris",
        "note": "dataset-1 example assembly (cvul)",
    },
    {
        "accession": "GCA_002245075.2",
        "organism": "Chlorella sorokiniana UTEX 1230",
        "note": "Alternate sorokiniana assembly for stress / metabolite papers",
    },
]


def fetch_genome_dataset_report(accession: str, timeout: int = 120) -> dict:
    r = requests.get(_report_url(accession), timeout=timeout)
    r.raise_for_status()
    return r.json()


def download_assembly_reports(
    dest_dir: Path | None = None,
    assemblies: list[dict[str, str]] | None = None,
) -> Path:
    """
    Save ``dataset_report`` JSON per assembly and a small manifest for GreenFlux.

    Returns path to ``chlorella_reference_manifest.json``.
    """
    dest_dir = dest_dir or DEFAULT_ANNOTATIONS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    assemblies = assemblies or CHLORELLA_REFERENCE_ASSEMBLIES
    manifest_assemblies: list[dict] = []

    for row in assemblies:
        acc = row["accession"]
        data = fetch_genome_dataset_report(acc)
        report_path = dest_dir / f"{acc}_dataset_report.json"
        report_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        manifest_assemblies.append(
            {
                **row,
                "dataset_report_file": report_path.name,
                "api_report_url": _report_url(acc),
            }
        )

    manifest_path = dest_dir / "chlorella_reference_manifest.json"
    manifest_path.write_text(
        json.dumps({"assemblies": manifest_assemblies}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def download_genome_zip(
    accession: str,
    dest_dir: Path | None = None,
    *,
    timeout: int = 600,
) -> Path:
    """
    Download NCBI genome package (ZIP — can be hundreds of MB).

    Includes FASTA and annotation when available for the accession.
    """
    dest_dir = dest_dir or DEFAULT_ANNOTATIONS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = _download_url(accession)
    params = {"filename": f"{accession}.zip"}

    r = requests.get(url, params=params, timeout=timeout, stream=True)
    r.raise_for_status()

    out = dest_dir / f"{accession}.zip"
    with open(out, "wb") as fh:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)

    return out
