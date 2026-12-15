"""Experiment 1: the improved pilot estimator on the finite model from the notebook.

For score scales 1, 4, 8 and seeds 2026, 2027:
  1. run the notebook cells (this also reproduces the midterm numbers, saved in
     results/synthetic/results/<run>/),
  2. compare at C = 128: plug-in (midterm), plug-in + fair ties, smoothed p = (k+1)/(m+2) with
     either tie rule, threshold rule, and the exact oracle.
The metric is the exact conditional variance (eq. 8) averaged over 1000 pilots, divided by
uniform allocation with all 128 responses.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import allocation_methods as AM  # noqa: E402
from notebook_core import ROOT, load_notebook  # noqa: E402

from paths import RESULTS  # noqa: E402
OUT = RESULTS / "synthetic"
PILOTS = [1, 2, 3, 4, 5]


def run(scale, seed, reps=1000):
    run_name = f"asma-final-synth-scale{scale}-seed{seed}"  # name used for the saved results
    d = OUT / "results" / run_name
    if d.exists():
        shutil.rmtree(d)  # the notebook refuses to write into an existing run dir
    ns = load_notebook({"RUN_NAME": run_name, "SEED": seed, "SCORE_SCALE": float(scale),
                        "PILOT_SIZES": PILOTS, "PILOT_N": 4}, results_root=OUT, cells=(2, 4, 6, 10, 12, 14))
    p, a, psi, kappa = ns["p"], ns["a"], ns["psi"], ns["kappa"]
    N, Ctot = ns["N_FIXED"], ns["TOTAL_BUDGET"]
    bm = ns["binary_moments"]
    Lfull = float(ns["conditional_loss"](np.full(N, Ctot // N), psi, kappa))
    rng = np.random.default_rng([seed, 777])
    rows = []
    for m in PILOTS:
        B = Ctot - N * m
        k = rng.binomial(m, p, size=(reps, N))
        variants = {}
        _, e_psi, e_kap = bm(k / m, a)
        variants["plugin_orig"] = ns["allocate_integer"](e_psi, e_kap, B)
        variants["plugin_fair"] = AM.allocate_greedy(e_psi, e_kap, B, rng=rng)
        _, s_psi, s_kap = bm((k + 1) / (m + 2), a)
        variants["smoothed_slot_ties"] = ns["allocate_integer"](s_psi, s_kap, B)
        variants["smoothed_fair"] = AM.allocate_greedy(s_psi, s_kap, B, rng=rng)
        variants["threshold"] = ns["threshold_allocation"](k / m, B)
        variants["threshold_smoothed"] = ns["threshold_allocation"]((k + 1) / (m + 2), B)
        for name, G in variants.items():
            L = ns["conditional_loss"](G, psi, kappa)
            rows.append(dict(scale=scale, seed=seed, m=m, B_fresh=B, method=name, ratio=L.mean() / Lfull,
                             se=L.std(ddof=1) / np.sqrt(reps) / Lfull, frac_zero_coef=float((e_psi + e_kap == 0).mean())
                             if name.startswith("plugin") else np.nan))
        Lo = float(ns["conditional_loss"](AM.allocate_greedy(psi, kappa, B)[0], psi, kappa))
        Lu = float(ns["conditional_loss"](np.full(N, B // N) if B % N == 0 else AM.uniform_allocation(N, B), psi, kappa))
        rows.append(dict(scale=scale, seed=seed, m=m, B_fresh=B, method="oracle_integer", ratio=Lo / Lfull, se=0.0))
        rows.append(dict(scale=scale, seed=seed, m=m, B_fresh=B, method="uniform_reduced", ratio=Lu / Lfull, se=0.0))
    # the notebook's own pilot-cost table (midterm reproduction)
    ledger = pd.read_csv(OUT / "results" / run_name / "cost_ledger.csv")
    return rows, ledger.assign(scale=scale, seed=seed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ledgers = [], []
    for scale in (1, 4, 8):
        for seed in (2026, 2027):
            r, l = run(scale, seed)
            rows += r; ledgers.append(l)
            print(f"scale {scale} seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synthetic_improved_estimator.csv", index=False)
    led = pd.concat(ledgers)
    led.to_csv(OUT / "notebook_reproduced_cost_ledger.csv", index=False)
    print("\nNotebook reproduction (ratio to uniform C=128), seed 2026:")
    print(led[led.seed == 2026].pivot_table(index="pilot_n", columns=["scale", "method"], values="mse_ratio_to_uniform").round(2))
    print("\nImproved estimator comparison, seed 2026:")
    print(df[df.seed == 2026].pivot_table(index="m", columns=["scale", "method"], values="ratio").round(3).T.to_string())


if __name__ == "__main__":
    main()
