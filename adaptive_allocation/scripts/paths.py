"""Where the code, the model/data, the cache and the outputs live.

Defaults follow the repository layout:
    adaptive_allocation/                     ROOT (code, configs, notebook)
    adaptive_allocation/cache/               generated responses + policy-score sketches (not in git)
    results/adaptive/                        result tables, raw CSVs, audit
    figures/adaptive/                        figures
Model and dataset paths come from the config (relative paths are taken relative to ROOT,
absolute paths are used as given). Every location can be overridden with an environment variable:
    RA_CACHE_DIR, RA_RESULTS_DIR, RA_FIGURES_DIR, RA_LOG_DIR
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def _dir(var, default):
    return Path(os.environ[var]).expanduser().resolve() if os.environ.get(var) else default


CACHE = _dir("RA_CACHE_DIR", ROOT / "cache")
RESULTS = _dir("RA_RESULTS_DIR", REPO / "results" / "adaptive")
FIGURES = _dir("RA_FIGURES_DIR", REPO / "figures" / "adaptive")
LOGS = _dir("RA_LOG_DIR", ROOT / "logs")
NOTEBOOK = ROOT / "notebooks" / "01_response_allocation.ipynb"
