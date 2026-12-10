"""
Centralized path configuration for MC_SoilMoisture_JGRA.

- On your local machine, `scripts/local_paths.py` (gitignored) maps dataset keys
  to your existing files on external/local drives — no need to move any files!
- For external users cloning the repo, `get_path()` falls back to `DATA_DIR / filename`.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MC_SM_DATA_DIR", REPO_ROOT / "data"))
FIG_DIR = Path(os.environ.get("MC_SM_FIG_DIR", REPO_ROOT / "figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

try:
    from local_paths import LOCAL_PATHS
except ImportError:
    LOCAL_PATHS = {}


def get_path(key: str, default_filename: str) -> Path:
    """Return local override path if defined in local_paths.py, else DATA_DIR / default_filename."""
    if key in LOCAL_PATHS:
        return Path(LOCAL_PATHS[key])
    return DATA_DIR / default_filename
