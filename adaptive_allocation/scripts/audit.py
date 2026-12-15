"""Extra checks on the results (uses the cache only, no GPU).

    python scripts/audit.py   ->  results/audit/

  A  standard errors (batch / pilot / eval pool) and paired comparisons
  B  shrinkage tau: dev vs eval batches, full grid
  C  success-rate-only baseline: when is it exactly uniform, history reuse
  D  CountSketch norm preservation and units
  E  Monte Carlo check of the U-statistics, reference vs eval agreement
  F  pool / sampling consistency checks, test of E[s] = 0
  G  cost with prompt-specific vs global averages
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import allocation_methods as AM  # noqa: E402
import llm_analysis as LA  # noqa: E402
import llm_core as C  # noqa: E402
import variance_estimators as VE  # noqa: E402

from paths import RESULTS as R  # noqa: E402
OUT = R / "audit"
RUN = "llm-main-v1"
T5 = float(stats.t.ppf(0.975, 5))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def v(psi, kap, G):
    return AM.within_variance(psi, kap, G)


def eval_jack_se(batch, Gmat, Gden):
    """Jackknife SE over eval responses of R = sum_q mean_j v_q(G_qj) / sum_q v_q(Gden_q)."""
    Gmat = np.atleast_2d(Gmat)
    num = den = 0.0
    zs = []
    for q, d in enumerate(batch):
        num += v(d.ev["psi"], d.ev["kappa"], Gmat[:, q]).mean()
        den += v(d.ev["psi"], d.ev["kappa"], Gden[q])
    Rr = num / den
    tot = 0.0
    for q, d in enumerate(batch):
        jp, jk = d.ev_jack[:, 0], d.ev_jack[:, 1]
        va = v(jp[:, None], jk[:, None], Gmat[:, q][None, :]).mean(1)
        vu = v(jp, jk, Gden[q])
        z = va - Rr * vu
        n = len(z)
        tot += (n - 1) / n * ((z - z.mean()) ** 2).sum()
    return Rr, float(np.sqrt(tot) / den)


def expected_uniform_L(batch, B, which="ev"):
    """Expected L of uniform_allocation (the remainder is placed at random)."""
    N = len(batch)
    base, rem = divmod(B, N)
    tot = 0.0
    for d in batch:
        c = getattr(d, which)
        tot += (1 - rem / N) * v(c["psi"], c["kappa"], base) + (rem / N) * v(c["psi"], c["kappa"], base + 1)
    return tot / N ** 2


def section_A(prompts, raw):
    bat = LA.batches(prompts)
    N = 16
    rows, pair_rows = [], []
    seeds = sorted(s for s in raw.seed.unique() if s >= 0)
    for (m, method), g in raw.groupby(["m", "method"]):
        if m == 0 and method not in ("uniform", "oracle_integer", "oracle_restricted"):
            continue
        B = 128 - 16 * m
        for col, Gden_full in (("ratio_sameB", False), ("ratio_full", True)):
            mb = g.groupby("batch")[col].mean()
            rec = dict(m=m, B_fresh=B, method=method, metric=col, mean=mb.mean(), n_batches=len(mb),
                       batch_se=mb.std(ddof=1) / np.sqrt(len(mb)),
                       batch_min=mb.min(), batch_max=mb.max(), n_batches_below_1=int((mb < 1).sum()))
            rec["ci95_lo"], rec["ci95_hi"] = rec["mean"] - T5 * rec["batch_se"], rec["mean"] + T5 * rec["batch_se"]
            pilot = (g.draw >= 0).any()
            if pilot:
                se1 = g[g.seed == seeds[0]].groupby("batch")[col].apply(lambda x: x.std(ddof=1) / np.sqrt(len(x)))
                seall = g.groupby("batch")[col].apply(lambda x: x.std(ddof=1) / np.sqrt(len(x)))
                rec["pilot_se_seed2026_only"] = float(np.sqrt((se1 ** 2).sum()) / len(se1))
                rec["pilot_se_both_seeds_as_independent"] = float(np.sqrt((seall ** 2).sum()) / len(seall))
                sm = g.groupby("seed")[col].mean()
                rec["mean_seed2026"], rec["mean_seed2027"] = float(sm.get(seeds[0])), float(sm.get(seeds[1]))
                rec["n_draws_per_seed_per_batch"] = int(g[g.seed == seeds[0]].groupby("batch").size().iloc[0])
            # eval-pool jackknife SE given the allocations
            ses = []
            for b, gb in g.groupby("batch"):
                Gm = np.array([json.loads(c) for c in gb.counts])
                Gden = np.full(N, 8) if Gden_full else AM.uniform_allocation(N, B)
                _, se = eval_jack_se(bat[b], Gm, Gden)
                ses.append(se)
            rec["evalpool_se"] = float(np.sqrt(np.sum(np.square(ses))) / len(ses))
            rows.append(rec)
    U = pd.DataFrame(rows)
    # paired comparisons on the same batches and pilot draws
    pairs = [("improved", "uniform"), ("improved_noshrink", "uniform"), ("improved_noshrink", "improved"),
             ("improved", "plugin_orig"), ("improved", "threshold"), ("plugin_orig", "uniform"),
             ("threshold", "uniform"), ("oracle_integer", "improved"), ("oracle_integer", "uniform"),
             ("success_rate", "uniform")]
    for m in sorted(raw.m.unique()):
        if m == 0:
            continue
        gm = raw[raw.m == m]
        for a, b_ in pairs:
            A_ = gm[gm.method == a].groupby("batch").ratio_sameB.mean()
            B_ = gm[gm.method == b_].groupby("batch").ratio_sameB.mean()
            dlt = (A_ - B_).dropna()
            if len(dlt) == 0:
                continue
            se = dlt.std(ddof=1) / np.sqrt(len(dlt))
            rec = dict(m=m, a=a, b=b_, mean_diff=dlt.mean(), batch_se=se, ci95_lo=dlt.mean() - T5 * se,
                       ci95_hi=dlt.mean() + T5 * se, n_batches_a_better=int((dlt < 0).sum()),
                       t_p_value=float(stats.ttest_1samp(dlt, 0).pvalue) if se > 0 else np.nan,
                       per_batch=json.dumps([round(x, 4) for x in dlt.tolist()]))
            # paired pilot SE from the seed-2026 draws
            xa = gm[(gm.method == a) & (gm.seed == 2026)].set_index(["batch", "draw"]).ratio_sameB
            xb = gm[(gm.method == b_) & (gm.seed == 2026)].set_index(["batch", "draw"]).ratio_sameB
            if len(xa) and len(xb):
                dd = (xa - xb).dropna().groupby(level=0)
                rec["pilot_se_paired_seed2026"] = float(np.sqrt((dd.var(ddof=1) / dd.size()).sum()) / dd.ngroups)
            pair_rows.append(rec)
    P = pd.DataFrame(pair_rows)
    U.to_csv(OUT / "uncertainty_decomposition.csv", index=False)
    P.to_csv(OUT / "paired_comparisons.csv", index=False)
    return U, P


def section_B(prompts, hp):
    taus = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, np.inf]
    rows = []
    groups = dict(LA.batches(prompts))
    groups["dev"] = [d for d in prompts if d.role == "dev"]
    disp = []
    for b, batch in groups.items():
        N = len(batch)
        for m in (1, 2, 3, 4, 5):
            B = 128 - N * m
            Lu = LA.L_formula(AM.uniform_allocation(N, B), batch)
            for seed in (2026, 2027):
                for j, draw in enumerate(LA.pilot_draws(batch, m, seed)):
                    pil = LA.pilot_stats(batch, draw)
                    Qbar = np.mean(np.concatenate([np.diag(M) for _, M in pil]))
                    for tau in taus:
                        G = LA.allocate("improved", batch, B, pil, np.random.default_rng([seed, j]),
                                        hp=dict(tau=tau, alpha=1.0, beta=1.0))
                        rows.append(dict(group=str(b), m=m, seed=seed, draw=j, tau=tau,
                                         ratio_sameB=LA.L_formula(G, batch) / Lu, Gmin=G.min(), Gmax=G.max()))
                    if m == 4 and b != "dev":
                        wref = np.array([d.ref["psi"] + d.ref["kappa"] for d in batch])
                        for tau in (0.0, 2.0, np.inf):
                            w = np.array([VE.improved_coefficients(r, M, Qbar, tau)["psi"] for r, M in pil])
                            ok = wref > 0
                            sl = np.polyfit(np.log(w[ok]), np.log(wref[ok]), 1)[0]
                            disp.append(dict(batch=b, seed=seed, draw=j, tau=tau, cv_est=w.std() / w.mean(),
                                             cv_ref=wref.std() / wref.mean(), loglog_slope_ref_on_est=sl,
                                             spearman=stats.spearmanr(w, wref).correlation))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tau_grid_raw.csv", index=False)
    grp = df.groupby(["group", "m", "tau"]).ratio_sameB.mean().reset_index()
    ev = grp[grp.group != "dev"]
    summ = ev.groupby(["m", "tau"]).ratio_sameB.agg(["mean", lambda x: x.std(ddof=1) / np.sqrt(len(x))]).reset_index()
    summ.columns = ["m", "tau", "eval_mean", "eval_batch_se"]
    devs = grp[grp.group == "dev"].set_index(["m", "tau"]).ratio_sameB
    summ["dev"] = [devs[(m, t)] for m, t in zip(summ.m, summ.tau)]
    # tau = 0 minus tau = 2, paired by batch
    pv = ev.pivot_table(index=["group", "m"], columns="tau", values="ratio_sameB")
    d02 = (pv[0.0] - pv[2.0]).unstack("m")
    paired = dict(mean_by_m=d02.mean().to_dict(), se_by_m=(d02.std(ddof=1) / np.sqrt(len(d02))).to_dict(),
                  n_batches_tau0_better_by_m=(d02 < 0).sum().to_dict(),
                  mean_over_m=float(d02.values.mean()),
                  batch_means_over_m=d02.mean(1).to_dict())
    allm = ev.groupby(["group", "tau"]).ratio_sameB.mean().unstack("tau")
    per_tau_over_m = dict(eval_mean=allm.mean().to_dict(), eval_batch_se=(allm.std(ddof=1) / np.sqrt(len(allm))).to_dict(),
                          dev=grp[grp.group == "dev"].groupby("tau").ratio_sameB.mean().to_dict())
    # James-Stein style tau* = within-prompt var / between-prompt var (reference pool)
    js = []
    for b, batch in groups.items():
        within, means = [], []
        for d in batch:
            Q = np.diag(d.M)[d.idx("reference")]
            within.append(Q.var(ddof=1)); means.append(Q.mean())
        within, means = np.array(within), np.array(means)
        between = max(means.var(ddof=1) - within.mean() / 64, 1e-12)
        js.append(dict(group=str(b), within_prompt_cv=float(np.sqrt(within.mean()) / means.mean()),
                       between_prompt_cv=float(np.sqrt(between) / means.mean()),
                       tau_star=float(within.mean() / between)))
    js = pd.DataFrame(js)
    D = pd.DataFrame(disp).groupby("tau")[["cv_est", "cv_ref", "loglog_slope_ref_on_est", "spearman"]].mean()
    summ.to_csv(OUT / "tau_grid_summary.csv", index=False)
    js.to_csv(OUT / "tau_star_by_batch.csv", index=False)
    D.to_csv(OUT / "tau_dispersion_m4.csv")
    return dict(summary=summ, paired=paired, per_tau_over_m=per_tau_over_m, tau_star=js, dispersion=D,
                selected=hp)


def section_C(prompts, raw, hraw, hp):
    theory = []
    for m in (1, 2, 3, 4, 5):
        G0 = (128 - 16 * m) // 16
        pt = (np.arange(m + 1) + 1) / (m + 2)
        w = pt * (1 - pt)
        theory.append(dict(m=m, G0=G0, distinct_weights=len(np.unique(np.round(w, 12))),
                           max_weight_ratio=float(w.max() / w.min()),
                           uniform_iff_ratio_le=float(G0 / (G0 - 2)) if G0 > 2 else np.inf,
                           predicts_uniform=bool(w.max() / w.min() <= (G0 / (G0 - 2) if G0 > 2 else np.inf))))
    sr = raw[(raw.method == "success_rate") & (raw.m > 0)]
    emp = []
    for m, g in sr.groupby("m"):
        G0 = (128 - 16 * m) // 16
        cs = np.array([json.loads(c) for c in g.counts])
        emp.append(dict(m=m, n_allocations=len(cs), frac_exactly_uniform=float((cs == G0).all(1).mean())))
    # history reuse compared with uniform at the same per-round budgets
    bat = LA.batches(prompts)
    hrows = []
    for H in (1, 2, 4, 8, 16):
        for m in (1, 2, 3, 4, 5):
            total = H * 128 - 16 * m
            per_round = [total // H + (1 if h < total % H else 0) for h in range(H)]
            for b, batch in sorted(bat.items()):
                Lfull = LA.L_formula(AM.uniform_allocation(16, 128), batch)
                Lua = np.mean([expected_uniform_L(batch, Bh) for Bh in per_round])
                hrows.append(dict(H=H, m=m, batch=b, per_round_budgets=json.dumps(sorted(set(per_round))),
                                  uniform_amortised_ratio_full=Lua / Lfull, Lua=Lua, Lfull=Lfull))
    HU = pd.DataFrame(hrows)
    hm = hraw.merge(HU[["H", "m", "batch", "Lua", "Lfull", "uniform_amortised_ratio_full", "per_round_budgets"]],
                    on=["H", "m", "batch"])
    hm["ratio_vs_uniform_amortised"] = hm.mean_round_L / hm.Lua
    hs = []
    for (H, m, meth), g in hm.groupby(["H", "m", "method"]):
        mb = g.groupby("batch")
        rv, rf = mb.ratio_vs_uniform_amortised.mean(), mb.ratio_full.mean()
        hs.append(dict(H=H, m=m, method=meth, per_round_budgets=g.per_round_budgets.iloc[0],
                       ratio_full=rf.mean(), ratio_full_batch_se=rf.std(ddof=1) / np.sqrt(len(rf)),
                       uniform_amortised_ratio_full=g.groupby("batch").uniform_amortised_ratio_full.first().mean(),
                       ratio_vs_uniform_amortised=rv.mean(),
                       ratio_vs_uniform_amortised_batch_se=rv.std(ddof=1) / np.sqrt(len(rv)),
                       n_batches_below_1_full=int((rf < 1).sum())))
    HS = pd.DataFrame(hs)
    HS.to_csv(OUT / "history_with_amortised_uniform.csv", index=False)
    # how far from uniform are the success-rate allocations at H = 16?
    nonu = []
    for m in (1, 2, 3, 4, 5):
        total = 16 * 128 - 16 * m
        per_round = [total // 16 + (1 if h < total % 16 else 0) for h in range(16)]
        for b, batch in sorted(bat.items()):
            for j, draw in enumerate(LA.pilot_draws(batch, m, 2026)):
                pil = LA.pilot_stats(batch, draw)
                for h, Bh in enumerate(per_round[:1]):
                    G = LA.allocate("success_rate", batch, Bh, pil, np.random.default_rng([2026, j, h]), hp=hp)
                    k = np.array([r.sum() for r, _ in pil])
                    pt = (k + 1) / (m + 2)
                    w = pt * (1 - pt)
                    nonu.append(dict(m=m, batch=b, draw=j, B_round=Bh, Gmin=G.min(), Gmax=G.max(),
                                     n_prompts_off_base=int((G != Bh // 16).sum()),
                                     remainder=Bh % 16,
                                     mean_G_highest_w=float(G[w == w.max()].mean()),
                                     mean_G_lowest_w=float(G[w == w.min()].mean()) if w.min() < w.max() else np.nan))
    NU = pd.DataFrame(nonu)
    NU.to_csv(OUT / "success_rate_reuse_allocations_H16.csv", index=False)
    NUs = NU.groupby("m").agg(B_round=("B_round", "first"), remainder=("remainder", "first"),
                              Gmin=("Gmin", "min"), Gmax=("Gmax", "max"),
                              mean_G_highest_w=("mean_G_highest_w", "mean"),
                              mean_G_lowest_w=("mean_G_lowest_w", "mean")).reset_index()
    return dict(theory=pd.DataFrame(theory), empirical=pd.DataFrame(emp), history=HS, H16_allocs=NUs)


def section_D(prompts, main_summary, direct):
    ratios, exact = [], []
    for d in prompts:
        z = np.load(C.score_path(C.load_config(C.ROOT / "configs/main_experiment.yaml"), d.pid))
        sk = (z["sketch"].astype(np.float64) ** 2).sum(1)
        ratios.append(sk / z["sqnorm_exact"]); exact.append(z["sqnorm_exact"])
    ratios, exact = np.concatenate(ratios), np.concatenate(exact)
    ev = [d for d in prompts if d.role == "eval"]
    w = np.array([d.ev["psi"] + d.ev["kappa"] for d in ev])
    Lu = main_summary.set_index("method").loc["uniform", "L"]
    return dict(
        sketch_sqnorm_ratio=dict(n=len(ratios), mean=ratios.mean(), sd=ratios.std(), q01=np.quantile(ratios, 0.01),
                                 q99=np.quantile(ratios, 0.99), min=ratios.min(), max=ratios.max(),
                                 theory_sd_dense=np.sqrt(2 / 16384)),
        exact_sqnorm=dict(mean=exact.mean(), median=np.median(exact)),
        L_uniform_B64_main_summary=Lu,
        L_uniform_B64_direct_formula_mean=direct[direct.method == "uniform"].L_formula.mean(),
        note_on_mismatch=("main summary L is averaged over all m=4 rows per batch; direct-eval L_formula uses the "
                          "same eval-pool U-statistics; for uniform they are identical"),
        L_reconstructed_from_coefficients=float(np.mean([np.sum(v(np.array([d.ev['psi'] for d in b]),
                                                                np.array([d.ev['kappa'] for d in b]), 4)) / 256
                                                        for b in LA.batches(prompts).values()])),
        mean_psi_plus_kappa_eval=w.mean(),
    )


def section_E(prompts):
    rng = np.random.default_rng(7)
    D, mc = 6, []
    for p in (0.1, 0.5, 0.9):
        mu1, mu0 = rng.normal(size=D), rng.normal(size=D)
        # scores whose mean and scale depend on the reward
        def sample(n):
            r = (rng.random(n) < p).astype(float)
            S = np.where(r[:, None] == 1, mu1 + 1.5 * rng.normal(size=(n, D)), mu0 + 0.7 * rng.normal(size=(n, D)))
            return r, S
        rb, Sb = sample(2_000_000)
        Q = (Sb ** 2).sum(1)
        dv = (rb[:, None] * Sb).mean(0)
        pt = rb.mean()
        psi_t = ((rb - pt) ** 2 * Q).mean() - dv @ dv
        kap_t = pt * (1 - pt) * Q.mean() + dv @ dv
        for n in (4, 8):
            est = []
            for _ in range(20000):
                r, S = sample(n)
                M = S @ S.T
                u = VE.unbiased_coefficients(r, M)
                pl = VE.plugin_coefficients(r, M)
                est.append((u["psi"], u["kappa"], pl["psi"], pl["kappa"]))
            est = np.array(est)
            mc.append(dict(p=p, n=n, psi_true=psi_t, kappa_true=kap_t,
                           ustat_psi_mean=est[:, 0].mean(), ustat_psi_mcse=est[:, 0].std() / np.sqrt(len(est)),
                           ustat_kappa_mean=est[:, 1].mean(), ustat_kappa_mcse=est[:, 1].std() / np.sqrt(len(est)),
                           plugin_psi_mean=est[:, 2].mean(), plugin_kappa_mean=est[:, 3].mean()))
    MC = pd.DataFrame(mc)
    MC.to_csv(OUT / "ustat_monte_carlo.csv", index=False)
    ev = [d for d in prompts if d.role == "eval"]
    wr = np.array([d.ref["psi"] + d.ref["kappa"] for d in ev])
    we = np.array([d.ev["psi"] + d.ev["kappa"] for d in ev])
    pr = np.array([d.ref["p"] for d in ev]); EQr = np.array([d.ref["EQ"] for d in ev])
    pe = np.array([d.ev["p"] for d in ev])

    def r2(x, y):
        X = np.c_[np.ones_like(x), x]
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        return 1 - res.var() / y.var()

    # same-p pairs: is the ordering from the reference pool confirmed on the eval pool?
    sp = pd.read_csv(R / "tables" / f"{RUN}_same_p_pairs.csv")
    wmap_r = {d.pid: d.ref["psi"] + d.ref["kappa"] for d in ev}
    wmap_e = {d.pid: d.ev["psi"] + d.ev["kappa"] for d in ev}
    ca, cb = sp.columns[0], sp.columns[1]
    agree, er = [], []
    for a, b in zip(sp[ca], sp[cb]):
        if a in wmap_e and b in wmap_e:
            agree.append(np.sign(wmap_r[a] - wmap_r[b]) == np.sign(wmap_e[a] - wmap_e[b]))
            hi, lo = (a, b) if wmap_r[a] > wmap_r[b] else (b, a)
            er.append(wmap_e[hi] / max(wmap_e[lo], 1e-9))
    rr = [max(wmap_r[a], wmap_r[b]) / max(min(wmap_r[a], wmap_r[b]), 1e-9) for a, b in zip(sp[ca], sp[cb])
          if a in wmap_r and b in wmap_r]
    return dict(
        monte_carlo=MC,
        ref_vs_eval=dict(n_prompts=len(ev), pearson_w=stats.pearsonr(wr, we)[0], spearman_w=stats.spearmanr(wr, we).correlation,
                         mean_rel_diff_w=float(np.mean((we - wr) / ((we + wr) / 2))),
                         paired_t_p_w=float(stats.ttest_rel(we, wr).pvalue),
                         pearson_psi=stats.pearsonr([d.ref['psi'] for d in ev], [d.ev['psi'] for d in ev])[0],
                         pearson_kappa=stats.pearsonr([d.ref['kappa'] for d in ev], [d.ev['kappa'] for d in ev])[0]),
        r2=dict(in_sample_ref_pq=r2(pr * (1 - pr), wr), in_sample_ref_pqEQ=r2(pr * (1 - pr) * EQr, wr),
                out_of_sample_eval_on_ref_pq=r2(pr * (1 - pr), we),
                out_of_sample_eval_on_ref_pqEQ=r2(pr * (1 - pr) * EQr, we),
                out_of_sample_eval_on_ref_w=r2(wr, we),
                identity="psi + kappa = E[(r-p)^2 Q] + p(1-p) E[Q]; ||d||^2 cancels exactly"),
        same_p_pairs=dict(n_pairs=len(sp), ref_ratio_median=float(np.median(rr)), ref_ratio_max=float(np.max(rr)),
                          eval_confirms_order_frac=float(np.mean(agree)),
                          eval_ratio_median=float(np.median(er)), eval_ratio_max=float(np.max(er)),
                          eval_ratio_frac_gt_1p5=float(np.mean(np.array(er) > 1.5))),
    )


def section_F(prompts, cfg):
    sel = C.select_prompts(cfg)
    rep = dict(n_prompts=len(sel), unique_dataset_indices=int(sel.dataset_index.nunique()),
               dev_eval_overlap=int(len(set(sel[sel.role == "dev"].dataset_index) & set(sel[sel.role == "eval"].dataset_index))))
    pool_ok, dup_within, dup_cross, samp, eos_ok, ntok_ok, chunks = True, 0, 0, set(), True, True, set()
    eos = {151645, 151643}
    mean_s = []
    for d in prompts:
        shard = json.loads(C.resp_path(cfg, d.pid).read_text())
        z = np.load(C.score_path(cfg, d.pid))
        rs = shard["responses"]
        pools = np.array([x["pool"] for x in rs])
        idx = np.array([x["response_idx"] for x in rs])
        pool_ok &= bool((pools[idx < 40] == "pilot").all() and (pools[(idx >= 40) & (idx < 104)] == "reference").all()
                        and (pools[idx >= 104] == "eval").all() and len(rs) == 168 and len(set(idx)) == 168)
        seqs = [tuple(x["token_ids"]) for x in rs]
        seen = {}
        for s_, pl in zip(seqs, pools):
            seen.setdefault(s_, []).append(pl)
        for s_, pls in seen.items():
            if len(pls) > 1:
                if len(set(pls)) > 1:
                    dup_cross += len(pls) - 1
                else:
                    dup_within += len(pls) - 1
        samp.add(json.dumps(shard["sampling"], sort_keys=True))
        chunks.add(len({x["chunk_seed"] for x in rs}))
        for x, n in zip(rs, z["n_tokens"]):
            ntok_ok &= int(n) == len(x["token_ids"]) == x["output_tokens"]
            if not x["truncated"]:
                eos_ok &= x["token_ids"][-1] in eos
            else:
                eos_ok &= len(x["token_ids"]) == cfg["sampling"]["max_new_tokens"] and x["token_ids"][-1] not in eos
        # test E[s] = 0 with all 168 responses: unbiased ||E s||^2 = (1'M1 - tr M) / (n(n-1))
        M, n = d.M, len(d.r)
        off = M.sum() - np.trace(M)
        est = off / (n * (n - 1))
        M0 = M - np.diag(np.diag(M))
        se = np.sqrt(2 * (M0 ** 2).sum()) / (n * (n - 1))
        mean_s.append(dict(pid=d.pid, est=est, se=se, z=est / se, EQ=np.diag(M).mean(),
                           d2=d.ref["d2"], rel=est / np.diag(M).mean()))
    MS = pd.DataFrame(mean_s)
    MS.to_csv(OUT / "score_mean_zero_test.csv", index=False)
    rep.update(pools_disjoint_and_complete=bool(pool_ok), duplicate_sequences_within_pool=dup_within,
               duplicate_sequences_across_pools=dup_cross, distinct_sampling_configs=[json.loads(s) for s in samp],
               generate_calls_per_prompt=sorted(chunks), eos_and_truncation_consistent=bool(eos_ok),
               score_token_counts_match=bool(ntok_ok),
               mean_score_test=dict(n_prompts=len(MS), mean_rel_sqnorm=float(MS.rel.mean()),
                                    median_abs_rel=float(MS.rel.abs().median()),
                                    frac_abs_z_gt_2=float((MS.z.abs() > 2).mean()),
                                    combined_z=float(MS.est.sum() / np.sqrt((MS.se ** 2).sum())),
                                    mean_z=float(MS.z.mean())))
    diag = json.loads((R / "tables" / f"{RUN}_diagnostics.json").read_text())
    rep["unbiasedness_eval_vs_ref"] = diag.get("unbiasedness_eval_vs_ref")
    rep["formula_vs_direct"] = diag.get("formula_vs_direct")
    rep["ranking_agreement"] = diag.get("ranking_agreement")
    smoke = json.loads((R / "smoke" / "smoke_report.json").read_text())
    rep["smoke_policy_consistency"] = smoke["policy_consistency"]
    rep["smoke_reproducible_max_abs_diff"] = smoke["scoring"]["reproducible_max_abs_diff"]
    return rep


def section_G(prompts, raw):
    bat = LA.batches(prompts)
    rows = []
    g4 = raw[raw.m == 4]
    score_based = {"improved", "improved_noshrink", "plugin_orig", "plugin_fair"}
    tok_glob = np.mean([d.out_tokens.mean() for b in bat.values() for d in b])
    gs_glob = np.mean([d.gen_sec.mean() for b in bat.values() for d in b])
    ss_glob = np.mean([d.score_sec.mean() for b in bat.values() for d in b])
    for method, g in g4.groupby("method"):
        per = []
        for b, gb in g.groupby("batch"):
            Gm = np.array([json.loads(c) for c in gb.counts]).mean(0)
            batch = bat[b]
            tok = np.array([d.out_tokens.mean() for d in batch])
            gs = np.array([d.gen_sec.mean() for d in batch])
            ss = np.array([d.score_sec.mean() for d in batch])
            pilot = 0 if method in ("uniform", "oracle_integer", "oracle_restricted") else 4
            per.append(dict(fresh_tokens=(Gm * tok).sum(), pilot_tokens=(pilot * tok).sum(),
                            gen_s=((Gm + pilot) * gs).sum(),
                            score_s=(Gm * ss).sum() + (pilot * ss).sum() * (method in score_based)))
        p = pd.DataFrame(per).mean()
        rows.append(dict(method=method, pilot_per_prompt=0 if method in ("uniform", "oracle_integer", "oracle_restricted") else 4,
                         fresh_tokens_prompt_specific=p.fresh_tokens, pilot_tokens_prompt_specific=p.pilot_tokens,
                         fresh_tokens_global_avg=64 * tok_glob,
                         gpu_s_prompt_specific=p.gen_s + p.score_s,
                         gpu_s_global_avg=(64 + (0 if method in ("uniform", "oracle_integer", "oracle_restricted") else 64)) * gs_glob
                         + (64 + (64 if method in score_based else 0)) * ss_glob))
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "cost_prompt_specific_m4.csv", index=False)
    return dict(table=G, tok_glob=tok_glob, gs_glob=gs_glob, ss_glob=ss_glob)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = C.load_config(C.ROOT / "configs/main_experiment.yaml")
    hp = json.loads((R / "llm" / f"{RUN}_tuned_hyperparameters.json").read_text())
    prompts = LA.load_prompts(cfg)
    raw = pd.read_csv(R / "pilot_cost" / f"{RUN}_pilot_cost_raw.csv")
    raw = raw[raw.counts.notna()]
    hraw = pd.read_csv(R / "history_reuse" / f"{RUN}_history_raw.csv")
    main_s = pd.read_csv(R / "llm" / f"{RUN}_main_B64_summary.csv")
    direct = pd.read_csv(R / "llm" / f"{RUN}_main_B64_direct_eval.csv")
    res = {}
    print("A"); U, P = section_A(prompts, raw)
    res["A_uncertainty_m4"] = U[(U.m == 4) & (U.metric == "ratio_sameB")].to_dict("records")
    res["A_paired_m4"] = P[P.m == 4].to_dict("records")
    print("B"); b = section_B(prompts, hp)
    res["B"] = dict(per_tau_over_m=b["per_tau_over_m"], paired_tau0_minus_tau2=b["paired"],
                    tau_star=b["tau_star"].to_dict("records"), dispersion_m4=b["dispersion"].reset_index().to_dict("records"))
    print("C"); c = section_C(prompts, raw, hraw, hp)
    res["C"] = dict(theory=c["theory"].to_dict("records"), empirical=c["empirical"].to_dict("records"),
                    H16_allocs=c["H16_allocs"].to_dict("records"))
    print("D"); res["D"] = section_D(prompts, main_s, direct)
    print("E"); e = section_E(prompts)
    res["E"] = {k: (v.to_dict("records") if isinstance(v, pd.DataFrame) else v) for k, v in e.items()}
    print("F"); res["F"] = section_F(prompts, cfg)
    print("G"); g = section_G(prompts, raw)
    res["G"] = dict(table=g["table"].to_dict("records"), tok_glob=g["tok_glob"], gs_glob=g["gs_glob"], ss_glob=g["ss_glob"])
    (OUT / "audit_results.json").write_text(json.dumps(jsonable(res), indent=1))
    print(json.dumps(jsonable(res), indent=1)[:20000])


if __name__ == "__main__":
    main()
