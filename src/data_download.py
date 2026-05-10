"""
Download public datasets described in ``private/specifications/dataset-1.md``.

Requires network. Kaggle downloads need ``kagglehub`` + Kaggle API credentials.
GEO SOFT/metadata uses ``GEOparse``; supplementary spreadsheets are fetched automatically from NCBI FTP (``suppl/``).
ATP3 UFS-3 CSVs are fetched via HTTPS from OpenEI (data.gov catalog mirrors).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

# Reference URLs (documentation only — keep in sync with dataset-1.md)
SOURCES = {
    "kaggle_algae_growth": "https://www.kaggle.com/datasets/rukenmissonnier/research-on-algae-growth-in-the-laboratory",
    "kaggle_biodiesel": "https://www.kaggle.com/datasets/hajasafirudeen/algae-to-biodiesel-production-dataset-2025",
    "atp3_ufs": "https://catalog.data.gov/dataset/unified-field-study-3-ufs-3",
    "gse146789": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146789",
    "gse105427": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE105427",
}

# OpenEI direct CSVs (UFS-3): Chlorella vulgaris LRB-AZ-1201 site bundle used by ``atp3_processing``.
ATP3_UFS3_CHLORELLA_FILES = {
    "summary_combined.csv": "https://data.openei.org/files/694/summary.combined.jul252014.lrbaz1201.csv",
    "instrumentation_daily.csv": "https://data.openei.org/files/694/instrumentation.daily.jul252014.lrbaz1201.csv",
    "composition.csv": "https://data.openei.org/files/694/atp3ufs3composition.csv",
}


def _download_url(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)


def download_kaggle_algae_growth():
    """
    Kaggle — Research on Algae Growth (~180k rows).
    Requires Kaggle authentication in the environment.
    """
    import kagglehub

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset = "rukenmissonnier/research-on-algae-growth-in-the-laboratory"
    path = kagglehub.dataset_download(dataset)

    target_dir = RAW_DIR / "kaggle_algae_growth"
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in Path(path).glob("*"):
        shutil.copy(item, target_dir / item.name)

    print(f"Downloaded algae growth dataset to: {target_dir}")
    return target_dir


def download_kaggle_biodiesel():
    """Kaggle — algae-to-biodiesel production dataset (biofuel outputs layer)."""
    import kagglehub

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset = "hajasafirudeen/algae-to-biodiesel-production-dataset-2025"
    path = kagglehub.dataset_download(dataset)

    target_dir = RAW_DIR / "kaggle_algae_biodiesel"
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in Path(path).glob("*"):
        shutil.copy(item, target_dir / item.name)

    print(f"Downloaded biodiesel dataset to: {target_dir}")
    return target_dir


def download_atp3_ufs3_chlorella_bundle(dest: Path | None = None) -> Path:
    """
    ATP3 UFS-3 — pond summary + daily instrumentation + composition (OpenEI HTTPS).

    Matches dataset-1 ATP3 recommendation; uses UFS-3 resources that include
    *Chlorella vulgaris* LRB-AZ-1201.
    """
    dest = dest or RAW_DIR / "atp3_ufs3"
    dest.mkdir(parents=True, exist_ok=True)

    for fname, url in ATP3_UFS3_CHLORELLA_FILES.items():
        out = dest / fname
        print(f"Fetching {fname} …")
        _download_url(url, out)

    print(f"ATP3 UFS-3 Chlorella bundle saved under: {dest}")
    return dest


def download_geo_series(
    accession: str,
    destdir: Path | None = None,
    *,
    supplementary: bool = True,
    supplementary_kwargs: dict | None = None,
):
    """
    Download GEO SOFT/metadata plus, by default, supplementary files from NCBI FTP.

    DEG spreadsheets (e.g. DESeq2, DEA Excel) land in ``data/raw/geo/<ACCESSION>/``
    alongside SOFT files.
    """
    import GEOparse

    acc = accession.strip().upper()
    destdir = destdir or RAW_DIR / "geo" / acc
    destdir.mkdir(parents=True, exist_ok=True)

    GEOparse.get_GEO(geo=acc, destdir=str(destdir))
    print(f"GEO series {acc} SOFT/metadata downloaded to: {destdir}")

    if supplementary:
        from src.geo_supplementary import download_geo_supplementary_files

        paths = download_geo_supplementary_files(
            acc,
            dest_dir=destdir,
            **(supplementary_kwargs or {}),
        )
        print(f"GEO supplementary: {len(paths)} file(s) present under {destdir}")

    return destdir


def download_recommended_geo_for_greenflux(**supplementary_kwargs):
    """Fetch SOFT + supplementary files for GSE146789 and GSE105427."""
    download_geo_series("GSE146789", supplementary_kwargs=supplementary_kwargs or None)
    download_geo_series("GSE105427", supplementary_kwargs=supplementary_kwargs or None)


def download_all_public_layers():
    """ATP3 (HTTPS) + GEO SOFT + GEO supplementary; skips Kaggle (needs credentials)."""
    download_atp3_ufs3_chlorella_bundle()
    download_recommended_geo_for_greenflux()


def download_chlorella_reference_reports():
    """NCBI Datasets genome reports for curated *Chlorella* assemblies (metadata JSON)."""
    from src.ncbi_reference_genomes import download_assembly_reports

    manifest = download_assembly_reports()
    print(f"Chlorella reference manifest: {manifest}")


def download_chlorella_reference_zips(assemblies: list[str] | None = None):
    """Download full genome ZIP packages (large)."""
    from src.ncbi_reference_genomes import CHLORELLA_REFERENCE_ASSEMBLIES, download_genome_zip

    accs = assemblies or [r["accession"] for r in CHLORELLA_REFERENCE_ASSEMBLIES]
    for acc in accs:
        print(f"Downloading genome ZIP for {acc} …")
        path = download_genome_zip(acc)
        print(f"Saved {path}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download GreenFlux raw datasets")
    p.add_argument(
        "which",
        nargs="?",
        default="atp3",
        choices=(
            "atp3",
            "kaggle_growth",
            "kaggle_biodiesel",
            "geo",
            "references",
            "genome_zip",
            "all_public",
            "all_kaggle",
        ),
        help="Dataset group to fetch",
    )
    p.add_argument(
        "--assembly",
        action="append",
        dest="assemblies",
        metavar="GCA_...",
        help="For genome_zip: assembly accession (repeatable). Defaults to curated Chlorella list.",
    )
    p.add_argument(
        "--geo-include-counts",
        action="store_true",
        help="GEO FTP: also download raw gene count matrices (large).",
    )
    p.add_argument(
        "--geo-include-seq",
        action="store_true",
        help="GEO FTP: also download supplementary FASTA / transcriptome archives.",
    )
    p.add_argument(
        "--geo-include-annotation",
        action="store_true",
        help="GEO FTP: also download BLAST2GO / Trinotate-style archives.",
    )
    p.add_argument(
        "--geo-soft-only",
        action="store_true",
        help="GEO: fetch SOFT via GEOparse only (skip supplementary FTP).",
    )
    args = p.parse_args()

    if args.which == "atp3":
        download_atp3_ufs3_chlorella_bundle()
    elif args.which == "kaggle_growth":
        download_kaggle_algae_growth()
    elif args.which == "kaggle_biodiesel":
        download_kaggle_biodiesel()
    elif args.which == "geo":
        skw = {}
        if args.geo_include_counts:
            skw["include_raw_counts"] = True
        if args.geo_include_seq:
            skw["include_sequences"] = True
        if args.geo_include_annotation:
            skw["include_annotation_archives"] = True
        if args.geo_soft_only:

            def _soft_only(accession: str):
                download_geo_series(accession, supplementary=False)

            _soft_only("GSE146789")
            _soft_only("GSE105427")
        else:
            download_recommended_geo_for_greenflux(**skw)
    elif args.which == "references":
        download_chlorella_reference_reports()
    elif args.which == "genome_zip":
        download_chlorella_reference_zips(assemblies=args.assemblies)
    elif args.which == "all_public":
        download_all_public_layers()
    elif args.which == "all_kaggle":
        download_kaggle_algae_growth()
        download_kaggle_biodiesel()
