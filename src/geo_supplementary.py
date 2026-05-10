"""Download GEO Series supplementary files from NCBI FTP (automatic DE / count tables).

FTP layout: ``/geo/series/GSE{nnn}nnn/{GSE}/suppl/`` (NCBI convention).
"""

from __future__ import annotations

from ftplib import FTP, error_perm
from pathlib import Path

FTP_HOST = "ftp.ncbi.nlm.nih.gov"
ROOT = Path(__file__).resolve().parents[1]


def geo_series_supplementary_dir(accession: str) -> str:
    acc = accession.strip().upper()
    if not acc.startswith("GSE"):
        raise ValueError(f"Expected GSE series accession, got {accession!r}")
    num = acc[3:]
    if len(num) < 4:
        raise ValueError(f"Invalid GEO series accession {accession!r}")
    bucket = f"GSE{num[:-3]}nnn"
    return f"/geo/series/{bucket}/{acc}/suppl/"


def _classify_supplementary(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("transcriptome", "coding_sequences", "complete_augustus")):
        return "sequence"
    if "rsem" in n and "matrix" in n:
        return "counts_matrix"
    if any(k in n for k in ("blast2go", "trinotate")):
        return "annotation_archive"
    if any(k in n for k in ("dea", "deseq", "deg", "diffexpr", "de_results", "de-seq")):
        if n.endswith(".gz"):
            return "deg_table_gz"
        return "deg_table"
    if n.endswith((".xlsx", ".xls", ".csv", ".tsv", ".txt")):
        return "tabular"
    if n.endswith(".gz"):
        return "binary_gz"
    return "other"


def _ftp_file_size(ftp: FTP, name: str) -> int | None:
    try:
        return ftp.size(name)
    except (error_perm, OSError):
        return None


def download_geo_supplementary_files(
    accession: str,
    dest_dir: Path | None = None,
    *,
    max_tabular_mb: float = 120.0,
    max_deg_mb: float = 350.0,
    include_sequences: bool = False,
    include_raw_counts: bool = False,
    include_annotation_archives: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """
    Pull supplementary files for a GEO Series from NCBI FTP.

    By default skips large FASTA / raw count matrices / BLAST2GO archives;
    set flags to include them.

    Returns list of written (or already-present) local paths.
    """
    acc = accession.strip().upper()
    remote_dir = geo_series_supplementary_dir(acc)
    dest_dir = dest_dir or ROOT / "data/raw/geo" / acc
    dest_dir.mkdir(parents=True, exist_ok=True)

    ftp = FTP(FTP_HOST)
    ftp.login()
    ftp.cwd(remote_dir)

    names = ftp.nlst()
    written: list[Path] = []

    for name in sorted(names):
        if name in (".", ".."):
            continue

        kind = _classify_supplementary(name)

        if kind == "sequence" and not include_sequences:
            continue
        if kind == "counts_matrix" and not include_raw_counts:
            continue
        if kind == "annotation_archive" and not include_annotation_archives:
            continue

        size_b = _ftp_file_size(ftp, name)

        if kind in ("deg_table", "deg_table_gz", "counts_matrix"):
            limit_b = int(max_deg_mb * 1024 * 1024)
        elif kind in ("tabular", "binary_gz"):
            limit_b = int(max_tabular_mb * 1024 * 1024)
        else:
            limit_b = int(25 * 1024 * 1024)

        if size_b is not None and size_b > limit_b:
            continue

        out_path = dest_dir / name
        if out_path.exists() and not overwrite:
            written.append(out_path)
            continue

        with open(out_path, "wb") as fh:

            def _write(block: bytes):
                fh.write(block)

            ftp.retrbinary(f"RETR {name}", _write)

        written.append(out_path)

    ftp.quit()
    return written
