"""Leave-one-out gradient estimator and empirical variances.

d_hat(q,G) = (1/G) sum_i A_i s_i,  A_i = r_i - sum_{j!=i} r_j/(G-1)   (no std normalisation)
g_hat      = (1/N) sum_q d_hat(q, G_q)
"""
from __future__ import annotations

import numpy as np


def loo_advantages(r):
    r = np.asarray(r, dtype=np.float64)
    G = len(r)
    assert G >= 2
    return r - (r.sum() - r) / (G - 1)


def loo_direct(r, S):
    """Same as loo_direct in the notebook, S has shape [G, D]."""
    A = loo_advantages(r)
    return (A[:, None] * np.asarray(S, dtype=np.float64)).mean(axis=0)


def batch_gradient(groups):
    """groups: list of (r, S), one per prompt; every prompt gets weight 1/N."""
    return np.mean([loo_direct(r, S) for r, S in groups], axis=0)


def disjoint_group_estimates(r, S, G, rng, n_perm=1):
    """d_hat on disjoint groups of size G from one pool. Returns [n_perm, n // G, D]."""
    n = len(r)
    T = n // G
    out = []
    for _ in range(n_perm):
        perm = rng.permutation(n)[: T * G].reshape(T, G)
        out.append(np.stack([loo_direct(r[idx], S[idx]) for idx in perm]))
    return np.stack(out)


def disjoint_variance(r, S, G, rng, n_perm=20):
    """Unbiased estimate of v_q(G) = E||d_hat(q,G) - d_q||^2: sample variance over the disjoint
    groups of a random split, averaged over n_perm splits."""
    est = disjoint_group_estimates(r, S, G, rng, n_perm)  # [P, T, D]
    T = est.shape[1]
    assert T >= 2, "need at least two disjoint groups"
    dev = est - est.mean(axis=1, keepdims=True)
    return float((dev ** 2).sum(axis=(1, 2)).mean() / (T - 1))


def trace_variance(vectors):
    """Var_hat = 1/(T-1) sum_t ||g_t - mean g||^2 for vector-valued estimates [T, D]."""
    v = np.asarray(vectors, dtype=np.float64)
    return float(((v - v.mean(0)) ** 2).sum() / (len(v) - 1))
