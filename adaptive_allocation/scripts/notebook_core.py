"""Run cells of the course notebook (01_response_allocation.ipynb) and return their namespace.

This lets us reuse the notebook's estimator and allocation functions (loo_direct,
binary_moments, allocate_integer, threshold_allocation, restricted_oracle, ...) without
copying them. The notebook file itself is not changed; only the settings in cell 2 are
overridden before exec.

Cells (0-based indices into nb["cells"]):
  2   settings
  4   finite policy and estimator functions
  6   exact enumeration checks (asserts)
  10  allocation solvers (+ asserts)
  12  fixed-batch comparison, 14  pilot-cost comparison
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from paths import ROOT, CACHE, NOTEBOOK as NB  # noqa: E402,F401


def cell_sources() -> list[str]:
    nb = json.loads(NB.read_text())
    return ["".join(c["source"]) for c in nb["cells"]]


def _override_settings(src: str, overrides: dict) -> str:
    for k, v in overrides.items():
        pat = re.compile(rf"^{k} = .*$", re.M)
        assert pat.search(src), f"setting {k} not found in notebook cell"
        src = pat.sub(f"{k} = {v!r}", src)
    return src


def load_notebook(overrides: dict | None = None, results_root: Path | None = None,
                  cells=(2, 4, 6, 10), quiet: bool = True) -> dict:
    """The notebook writes its outputs to <cwd>/results/RUN_NAME, so we chdir to results_root."""
    import io
    import contextlib
    srcs = cell_sources()
    overrides = dict(overrides or {})
    overrides.setdefault("RUN_NAME", "nbcore-" + next(tempfile._get_candidate_names()))
    root = Path(results_root) if results_root else (CACHE / "nbcore_scratch")
    root.mkdir(parents=True, exist_ok=True)
    ns: dict = {"__name__": "notebook_core_exec"}
    cwd = os.getcwd()
    os.chdir(root)
    try:
        import matplotlib
        matplotlib.use("Agg")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
            for i in cells:
                src = srcs[i]
                if i == 2:
                    src = _override_settings(src, overrides)
                exec(compile(src, f"01_response_allocation.ipynb[cell {i}]", "exec"), ns)
        ns["_stdout"] = buf.getvalue() if quiet else ""
    finally:
        os.chdir(cwd)
    return ns


if __name__ == "__main__":
    ns = load_notebook(quiet=False)
    print("loaded:", [k for k in ("allocate_integer", "allocate_restricted", "threshold_allocation",
                                   "restricted_oracle", "conditional_loss", "loo_direct") if k in ns])
