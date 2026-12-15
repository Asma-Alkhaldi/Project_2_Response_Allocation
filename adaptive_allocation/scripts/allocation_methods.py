"""Allocation methods.

threshold_allocation, restricted_oracle and the original allocate_integer come from the
notebook (see notebook_core.py). Added here:
  allocate_greedy     same greedy as the notebook but with a configurable floor/cap and fairer
                      tie-breaking (smaller current count first, then random). The notebook
                      version always gives ties to the first prompt.
  uniform_allocation  B // N each, remainder placed at random.
"""
from __future__ import annotations

import numpy as np

from notebook_core import load_notebook

_NB = None


def nb(max_group=16, restricted=(2, 4, 8), interval=(0.2, 0.8)):
    """Notebook namespace with the requested cap / count set / interval."""
    global _NB
    key = (max_group, tuple(restricted), tuple(interval))
    if _NB is None or _NB[0] != key:
        _NB = (key, _load_fresh(max_group, restricted, interval))
    return _NB[1]


def _load_fresh(max_group, restricted, interval):
    import shutil
    from paths import CACHE
    d = CACHE / "nbcore_scratch" / "results" / "nbcore-alloc"
    shutil.rmtree(d, ignore_errors=True)  # notebook refuses to overwrite a non-empty run dir
    ns = load_notebook({"MAX_GROUP": max_group, "RESTRICTED_COUNTS": list(restricted),
                        "THRESHOLD_INTERVAL": list(interval), "RUN_NAME": "nbcore-alloc",
                        "PILOT_SIZES": [1]}, cells=(2, 4, 6, 10))
    return ns


def within_variance(psi, kappa, G):
    G = np.asarray(G, dtype=float)
    return psi / G + kappa / (G * (G - 1))


def conditional_loss(counts, psi, kappa):
    """L(G) = (1/N^2) sum_q v_q(G_q)  (eq. 8)."""
    counts = np.asarray(counts)
    return np.sum(within_variance(psi, kappa, counts), axis=-1) / counts.shape[-1] ** 2


def marginal_gain(psi, kappa, G):
    """Delta_q(G) = v_q(G) - v_q(G+1) = psi/[G(G+1)] + 2 kappa/[G(G^2-1)]  (eq. 9)."""
    G = np.asarray(G, dtype=float)
    return psi / (G * (G + 1)) + 2 * kappa / (G * (G * G - 1))


def check_allocation(counts, budget, floor, cap):
    counts = np.atleast_2d(counts)
    assert np.all(counts.sum(axis=1) == budget), "budget violated"
    assert counts.min() >= floor and counts.max() <= cap, "floor/cap violated"
    return True


def allocate_greedy(psi, kappa, budget, floor=2, cap=16, rng=None, fair=True, rtol=1e-9):
    """Add one response at a time to the prompt with the largest gain. This is optimal because
    the gains are decreasing in G. fair=False gives the notebook's tie-breaking."""
    psi, kappa = np.atleast_2d(np.asarray(psi, float)), np.atleast_2d(np.asarray(kappa, float))
    R, N = psi.shape
    if not (floor * N <= budget <= cap * N):
        raise ValueError(f"infeasible: budget {budget} with N={N}, floor={floor}, cap={cap}")
    assert floor >= 2 and np.all(psi >= 0) and np.all(kappa >= 0)
    rng = np.random.default_rng(0) if rng is None else rng
    counts = np.full((R, N), floor, dtype=int)
    rows = np.arange(R)
    for _ in range(budget - floor * N):
        gains = marginal_gain(psi, kappa, counts)
        gains = np.where(counts < cap, gains, -np.inf)
        if not fair:
            best = gains.argmax(axis=1)
        else:
            gmax = gains.max(axis=1, keepdims=True)
            tied = gains >= gmax - rtol * np.abs(gmax) - 1e-300
            # among ties: smallest current count, then random
            c = np.where(tied, counts, np.iinfo(int).max)
            tied &= c == c.min(axis=1, keepdims=True)
            key = np.where(tied, rng.random((R, N)), -1.0)
            best = key.argmax(axis=1)
        counts[rows, best] += 1
    check_allocation(counts, budget, floor, cap)
    return counts


def uniform_allocation(N, budget, rng=None, floor=2, cap=16):
    base, rem = divmod(budget, N)
    counts = np.full(N, base, dtype=int)
    if rem:
        rng = np.random.default_rng(0) if rng is None else rng
        counts[rng.choice(N, rem, replace=False)] += 1
    check_allocation(counts, budget, min(floor, base), cap)
    return counts


def restricted_feasible(N, budget, choices=(2, 4, 8)):
    reach = {0}
    for _ in range(N):
        reach = {r + c for r in reach for c in choices if r + c <= budget}
    return budget in reach


def threshold_allocation(p_est, budget, interval=(0.2, 0.8), choices=(2, 4, 8)):
    """Midterm heuristic from the notebook: ask for 8 if p_est in [0.2, 0.8] else 2, then fit the
    budget with a DP over {2, 4, 8}."""
    ns = nb(16, choices, interval)
    return ns["threshold_allocation"](np.atleast_2d(p_est), budget)


def restricted_oracle(psi, kappa, budget, choices=(2, 4, 8)):
    ns = nb(16, choices)
    return ns["restricted_oracle"](np.atleast_2d(psi), np.atleast_2d(kappa), budget)


def notebook_allocate_integer(psi, kappa, budget, cap=16):
    """Greedy from the notebook (floor 2, ties go to the first prompt)."""
    return nb(cap)["allocate_integer"](psi, kappa, budget, cap=cap)
