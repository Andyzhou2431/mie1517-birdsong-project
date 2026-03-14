from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "artifacts").exists() and (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root from current file.")


PROJECT_ROOT = get_project_root()
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
FEATURE_CACHE_DIR = CACHE_DIR / "feature_cache" / "logmel_256"
RAW_DATASET_DIR = DATA_DIR / "raw" / "Dataset_5"
RAW_WAV_DIR = RAW_DATASET_DIR / "wavfiles"
DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
