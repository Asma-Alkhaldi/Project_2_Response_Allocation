"""Estimators of the per-prompt variance coefficients psi and kappa.

    p = E[r],  d = E[r s],  Q = ||s||^2
    psi   = E[(r-p)^2 Q] - ||d||^2
    kappa = p(1-p) E[Q] + ||d||^2
    v(G)  = psi/G + kappa/[G(G-1)]

Inputs are the rewards r (n,) and the Gram matrix M = S S^T of the scores.
  unbiased_coefficients: U-statistics, unbiased but can be negative. Used on the reference and
                         eval pools.
  plugin_coefficients:   midterm plug-in estimate with p_hat = k/m. Gives psi = kappa = 0 when
                         all pilot responses fail.
  improved_coefficients: p~ = (k+1)/(m+2) and Q shrunk toward the batch mean,
                         Q~ = (m mean(Q) + tau Qbar) / (m + tau); psi~ = kappa~ = p~(1-p~) Q~.
                         Uses ||d||^2 << E[Q], which holds on our reference data.
"""
from __future__ import annotations

import numpy as np


def gram(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    return S @ S.T


def _sum_distinct2(a, b):
    """sum_{i != j} a_i b_j"""
    return a.sum() * b.sum() - (a * b).sum()


def _sum_distinct3(a, b, c):
    """sum over distinct ordered (i,j,k) of a_i b_j c_k"""
    A, B, Cs = a.sum(), b.sum(), c.sum()
    return (A * B * Cs - (a * b).sum() * Cs - (a * c).sum() * B - (b * c).sum() * A
            + 2 * (a * b * c).sum())


def unbiased_coefficients(r, M) -> dict:
    r = np.asarray(r, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    n = len(r)
    assert n >= 3
    Q = np.diag(M)
    n2, n3 = n * (n - 1), n * (n - 1) * (n - 2)
    p = r.mean()
    EQ = Q.mean()
    ErQ = (r * Q).mean()
    d2 = (r @ M @ r - (r * r * Q).sum()) / n2                    # ||d||^2
    p_ErQ = _sum_distinct2(r, r * Q) / n2                       # p E[rQ]
    p2_EQ = _sum_distinct3(r, r, Q) / n3                        # p^2 E[Q]
    p_EQ = _sum_distinct2(r, Q) / n2                            # p E[Q]
    psi = ErQ - 2 * p_ErQ + p2_EQ - d2
    kappa = p_EQ - p2_EQ + d2
    return dict(p=p, EQ=EQ, d2=d2, psi=psi, kappa=kappa, n=n,
                EQ_success=Q[r == 1].mean() if r.sum() > 0 else np.nan,
                EQ_failure=Q[r == 0].mean() if (r == 0).sum() > 0 else np.nan)


def unbiased_coefficients_jackknife(r, M) -> dict:
    """Leave-one-out replicates of (psi, kappa) for jackknife standard errors."""
    n = len(r)
    reps = []
    for i in range(n):
        keep = np.arange(n) != i
        c = unbiased_coefficients(np.asarray(r)[keep], M[np.ix_(keep, keep)])
        reps.append((c["psi"], c["kappa"]))
    return np.array(reps)  # [n, 2]


def plugin_coefficients(r, M) -> dict:
    r = np.asarray(r, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    m = len(r)
    Q = np.diag(M)
    p = r.mean()
    d2 = (r @ M @ r) / m ** 2                                   # ||mean(r s)||^2 (biased)
    psi = ((r - p) ** 2 * Q).mean() - d2
    kappa = p * (1 - p) * Q.mean() + d2
    return dict(p=p, psi=psi, kappa=kappa, EQ=Q.mean())


def improved_coefficients(r, M, Qbar_batch, tau=2.0, alpha=1.0, beta=1.0) -> dict:
    r = np.asarray(r, dtype=np.float64)
    m = len(r)
    Q = np.diag(np.asarray(M, dtype=np.float64))
    k = r.sum()
    p = (k + alpha) / (m + alpha + beta)
    Qt = (m * Q.mean() + tau * Qbar_batch) / (m + tau) if np.isfinite(tau) else Qbar_batch
    w = p * (1 - p) * Qt
    return dict(p=p, psi=w, kappa=w, EQ=Qt)


def clip_coefficients(psi, kappa):
    psi, kappa = np.asarray(psi, float), np.asarray(kappa, float)
    n_clip = int((psi < 0).sum() + (kappa < 0).sum())
    return np.maximum(psi, 0), np.maximum(kappa, 0), n_clip
