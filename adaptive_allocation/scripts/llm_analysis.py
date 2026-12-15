"""Shared code for the LLM allocation experiments (runs on CPU from the cached responses).

Each prompt has 168 responses with rewards r and sketched scores S, split into three pools:
  pilot (40)      pilot draws (disjoint chunks of size m) used by the practical methods
  reference (64)  "oracle" coefficients (U-statistics) and the reference gradient g_ref
  eval (64)       held-out evaluation of an allocation G:
                    L_formula  (1/N^2) sum_q v_q(G_q) with U-statistics from the eval pool
                    L_direct   (1/N^2) sum_q empirical variance over disjoint eval groups
                    plus repeated batch estimates g_hat for a trace variance / MSE vs g_ref
Pilot responses are never used in the gradient estimate.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import allocation_methods as AM
import gradient_estimator as GE
import variance_estimators as VE
import llm_core as C


@dataclass
class PromptData:
    pid: str
    role: str
    batch: int
    r: np.ndarray
    S: np.ndarray
    pool: np.ndarray
    out_tokens: np.ndarray
    gen_sec: np.ndarray
    score_sec: np.ndarray
    truncated: np.ndarray
    extraction_failed: np.ndarray
    M: np.ndarray = field(default=None)
    ref: dict = field(default=None)
    ev: dict = field(default=None)
    ev_jack: np.ndarray = field(default=None)

    def idx(self, pool):
        return np.where(self.pool == pool)[0]


def load_prompts(cfg, roles=("dev", "eval"), require_all=True):
    prompts = C.select_prompts(cfg)
    out = []
    for _, row in prompts.iterrows():
        if row.role not in roles:
            continue
        rp, sp = C.resp_path(cfg, row.prompt_id), C.score_path(cfg, row.prompt_id)
        if not (rp.exists() and sp.exists()):
            if require_all:
                raise FileNotFoundError(row.prompt_id)
            continue
        shard = json.loads(rp.read_text())
        z = np.load(sp)
        resp = shard["responses"]
        assert np.array_equal(z["response_idx"], [x["response_idx"] for x in resp])
        assert z["finite"].all()
        # recompute rewards from the saved text with the current verifier
        from verify_rewards import score_response
        rew = np.array([score_response(x["response"], shard["answer"], x["truncated"])["reward"] for x in resp])
        d = PromptData(pid=row.prompt_id, role=row.role, batch=int(row.eval_batch),
                       r=rew.astype(float), S=z["sketch"].astype(np.float64),
                       pool=np.array([x["pool"] for x in resp]),
                       out_tokens=np.array([x["output_tokens"] for x in resp]),
                       gen_sec=np.array([x["gen_seconds_amortized"] for x in resp]),
                       score_sec=z["seconds"], truncated=np.array([x["truncated"] for x in resp]),
                       extraction_failed=np.array([score_response(x["response"], shard["answer"], x["truncated"])
                                                   ["extraction_failed"] for x in resp]))
        d.M = d.S @ d.S.T
        for name in ("ref", "ev"):
            ii = d.idx("reference" if name == "ref" else "eval")
            setattr(d, name, VE.unbiased_coefficients(d.r[ii], d.M[np.ix_(ii, ii)]))
        ii = d.idx("eval")
        d.ev_jack = VE.unbiased_coefficients_jackknife(d.r[ii], d.M[np.ix_(ii, ii)])
        out.append(d)
    return out


def batches(prompts, role="eval"):
    b = {}
    for d in prompts:
        if d.role == role:
            b.setdefault(d.batch if role == "eval" else -1, []).append(d)
    return b


def L_formula(counts, batch, which="ev"):
    psi = np.array([getattr(d, which)["psi"] for d in batch])
    kap = np.array([getattr(d, which)["kappa"] for d in batch])
    return float(AM.conditional_loss(np.asarray(counts), psi, kap))


def L_formula_jack_var(counts, batch):
    """Jackknife variance of L_formula over the eval responses."""
    N = len(batch)
    tot = 0.0
    for d, G in zip(batch, counts):
        v = AM.within_variance(d.ev_jack[:, 0], d.ev_jack[:, 1], G)
        n = len(v)
        tot += (n - 1) / n * ((v - v.mean()) ** 2).sum()
    return tot / N ** 4


def ratio_jack_se(counts_a, counts_u, batch):
    """Jackknife SE of L(a) / L(u) on the same eval pools."""
    N = len(batch)
    La, Lu = L_formula(counts_a, batch), L_formula(counts_u, batch)
    R = La / Lu
    tot = 0.0
    for d, Ga, Gu in zip(batch, counts_a, counts_u):
        va = AM.within_variance(d.ev_jack[:, 0], d.ev_jack[:, 1], Ga)
        vu = AM.within_variance(d.ev_jack[:, 0], d.ev_jack[:, 1], Gu)
        z = (va - R * vu) / N ** 2
        n = len(z)
        tot += (n - 1) / n * ((z - z.mean()) ** 2).sum()
    return R, float(np.sqrt(tot) / Lu)


def direct_eval(counts, batch, rng, n_perm=20):
    """Empirical variance from disjoint eval groups, and repeated batch gradient estimates."""
    N = len(batch)
    counts = np.asarray(counts)
    Ldir = sum(GE.disjoint_variance(d.r[d.idx("eval")], d.S[d.idx("eval")], int(G), rng, n_perm)
               for d, G in zip(batch, counts)) / N ** 2
    n_eval = len(batch[0].idx("eval"))
    T = n_eval // counts.max()
    g_ref = np.mean([GE.loo_direct(d.r[d.idx("reference")], d.S[d.idx("reference")]) for d in batch], axis=0)
    ref_var = sum(AM.within_variance(d.ref["psi"], d.ref["kappa"], len(d.idx("reference"))) for d in batch) / N ** 2
    tv, mse, allg = [], [], []
    for _ in range(n_perm):
        per = []
        for d, G in zip(batch, counts):
            ii = d.idx("eval")
            perm = rng.permutation(ii)[: T * G].reshape(T, G)
            per.append(np.stack([GE.loo_direct(d.r[p], d.S[p]) for p in perm]))
        g = np.mean(per, axis=0)  # [T, D]
        allg.append(g)
        if T >= 2:
            tv.append(GE.trace_variance(g))
        mse.append(float(((g - g_ref) ** 2).sum(1).mean()))
    allg = np.concatenate(allg)
    return dict(L_direct=float(Ldir), vec_T=int(T), vec_trace_var=float(np.mean(tv)) if tv else np.nan,
                mse_vs_ref_raw=float(np.mean(mse)), ref_var=float(ref_var),
                mse_vs_ref_corrected=float(np.mean(mse) - ref_var),
                mean_grad_err=float(np.linalg.norm(allg.mean(0) - g_ref)),
                g_ref_sqnorm=float(g_ref @ g_ref))


METHODS_PILOT = ["threshold", "success_rate", "plugin_orig", "plugin_fair", "improved"]
METHODS_NOPILOT = ["uniform", "oracle_restricted", "oracle_integer"]


def pilot_stats(batch, pilot_idx_per_prompt):
    """(rewards, Gram matrix) of each prompt's pilot responses for one draw."""
    out = []
    for d, ii in zip(batch, pilot_idx_per_prompt):
        out.append((d.r[ii], d.M[np.ix_(ii, ii)]))
    return out


def allocate(method, batch, budget, pilots=None, rng=None, floor=2, cap=16, hp=None):
    """Counts G (N,) chosen by `method`. pilots is a list of (r, M) per prompt."""
    hp = hp or {}
    N = len(batch)
    rng = rng if rng is not None else np.random.default_rng(0)
    if method == "uniform":
        return AM.uniform_allocation(N, budget, rng)
    if method in ("oracle_integer", "oracle_restricted"):
        psi = np.array([d.ref["psi"] for d in batch]); kap = np.array([d.ref["kappa"] for d in batch])
        psi, kap, _ = VE.clip_coefficients(psi, kap)
        if method == "oracle_integer":
            return AM.allocate_greedy(psi, kap, budget, floor, cap, rng)[0]
        return AM.restricted_oracle(psi, kap, budget)[0]
    assert pilots is not None
    if method == "threshold":
        p_hat = np.array([r.mean() for r, _ in pilots])
        return AM.threshold_allocation(p_hat, budget)[0]
    if method in ("plugin_orig", "plugin_fair"):
        cs = [VE.plugin_coefficients(r, M) for r, M in pilots]
        psi, kap, _ = VE.clip_coefficients([c["psi"] for c in cs], [c["kappa"] for c in cs])
        return AM.allocate_greedy(psi, kap, budget, floor, cap, rng, fair=(method == "plugin_fair"))[0]
    if method in ("improved", "success_rate", "improved_noshrink"):
        Qbar = np.mean(np.concatenate([np.diag(M) for _, M in pilots]))
        tau = {"improved": hp.get("tau", 2.0), "success_rate": np.inf, "improved_noshrink": 0.0}[method]
        cs = [VE.improved_coefficients(r, M, Qbar, tau=tau, alpha=hp.get("alpha", 1.0), beta=hp.get("beta", 1.0))
              for r, M in pilots]
        psi, kap, _ = VE.clip_coefficients([c["psi"] for c in cs], [c["kappa"] for c in cs])
        return AM.allocate_greedy(psi, kap, budget, floor, cap, rng)[0]
    raise KeyError(method)


def pilot_draws(batch, m, seed):
    """Split a shuffled pilot pool into disjoint draws of size m."""
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(d.idx("pilot")) for d in batch]
    J = len(perms[0]) // m
    return [[p[j * m:(j + 1) * m] for p in perms] for j in range(J)]


def plugin_clip_count(batch, pilots):
    cs = [VE.plugin_coefficients(r, M) for r, M in pilots]
    return sum(int(c["psi"] < 0) + int(c["kappa"] < 0) for c in cs)
