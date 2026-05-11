"""Utilities so GreenFlux notebooks run on Kaggle Kernels and locally.

Import after ``sys.path`` includes the GreenFlux repository root, e.g.::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(\"notebooks\").resolve().parent))  # repo root — adjust

"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path


def is_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/input").is_dir()


def materialize_writable_repo(candidate: Path) -> Path:
    """
    Kaggle Input mounts are read-only. If ``candidate`` lives under ``/kaggle/input``,
    copy the tree once into ``/kaggle/working/green-flux-repo`` so ``data/raw`` writes
    and ``models/*.pkl`` exports succeed.
    """
    candidate = candidate.resolve()
    if not is_kaggle():
        return candidate
    inp = Path("/kaggle/input")
    if inp.is_dir() and str(candidate).startswith(str(inp)):
        dest = Path("/kaggle/working/green-flux-repo")
        if (dest / "src" / "data_pipeline.py").is_file():
            return dest
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(candidate, dest)
        return dest
    return candidate


def resolve_repo_root(explicit: str | None = None) -> Path:
    """
    Locate the GreenFlux repository root (directory containing ``src/``).
    """
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / "src" / "data_pipeline.py").is_file():
            return p
        raise FileNotFoundError(f"Invalid GREENFLUX_REPO_ROOT: {p}")

    env = os.environ.get("GREENFLUX_REPO_ROOT")
    if env:
        return resolve_repo_root(env)

    candidates: list[Path] = [
        Path("/kaggle/working/green-flux"),
        Path("/kaggle/working/green-flux-repo"),
        Path("/kaggle/input/green-flux"),
        Path("/kaggle/input/greenflux"),
        Path.cwd(),
        Path.cwd().parent,
    ]
    for c in candidates:
        if c.is_dir() and (c / "src" / "data_pipeline.py").is_file():
            return c.resolve()

    raise FileNotFoundError(
        "GreenFlux repo not found. On Kaggle: add this repo as a Dataset named `green-flux`, "
        "or clone into `/kaggle/working/green-flux`. Locally: run from the repo root."
    )


def copy_kaggle_algae_growth_dataset(repo_root: Path) -> Path | None:
    """
    Copy attached Kaggle *Research on Algae Growth* CSV/ZIP into
    ``data/raw/kaggle_algae_growth/``.
    """
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.is_dir():
        return None

    dest = repo_root / "data" / "raw" / "kaggle_algae_growth"
    copied = False

    for ds in sorted(kaggle_in.iterdir()):
        if not ds.is_dir():
            continue
        slug = ds.name.lower().replace("_", "-")
        if "algae" in slug and "growth" in slug:
            dest.mkdir(parents=True, exist_ok=True)
            for f in ds.iterdir():
                if not f.is_file():
                    continue
                if f.suffix.lower() == ".csv":
                    shutil.copy2(f, dest / f.name)
                    copied = True
                elif f.suffix.lower() == ".zip":
                    with zipfile.ZipFile(f, "r") as zf:
                        zf.extractall(dest)
                    copied = True
            if copied:
                return dest

    return None


def artifact_dir(repo_root: Path) -> Path:
    """Where to write parquet / plots (``/kaggle/working`` on Kaggle)."""
    if is_kaggle():
        out = Path("/kaggle/working/greenflux_outputs")
        out.mkdir(parents=True, exist_ok=True)
        return out
    out = repo_root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    return out
