"""LLM allocation experiments (Experiments 2-5), per-prompt tables and cost.

    python scripts/run_llm_experiments.py --stage all
    python scripts/run_llm_experiments.py --stage main,pilot_cost

Stages: tune (dev prompts only), main (Exp 2), pilot_cost (Exp 3), history (Exp 4),
ablation (Exp 5, floor/cap), hetero (per-prompt table), cost, resummarize.
Outputs go to results/{llm,pilot_cost,history_reuse,tables}/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import allocation_methods as AM  # noqa: E402
import llm_analysis as LA  # noqa: E402
import llm_core as C  # noqa: E402
import variance_estimators as VE  # noqa: E402

from paths import RESULTS as R  # noqa: E402
PILOT_METHODS = ["threshold", "success_rate", "plugin_orig", "plugin_fair", "improved_noshrink", "improved"]
FIXED_METHODS = ["uniform", "oracle_restricted", "oracle_integer"]


def hp_path(cfg):
    return R / "llm" / f"{cfg['run_name']}_tuned_hyperparameters.json"


def load_hp(cfg):
    p = hp_path(cfg)
    return json.loads(p.read_text()) if p.exists() else {"tau": 2.0, "alpha": 1.0, "beta": 1.0}


def stage_tune(cfg, prompts):
    dev = [d for d in prompts if d.role == "dev"]
    assert len(dev) == cfg["batch_size_N"], "dev batch incomplete"
    N = len(dev)
    rows = []
    for alpha in (1.0, 0.5):
        for tau in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, np.inf):
            hp = dict(tau=tau, alpha=alpha, beta=alpha)
            for m in cfg["pilot_sizes"]:
                B = cfg["total_budget_C"] - N * m
                Lu = LA.L_formula(AM.uniform_allocation(N, B), dev)
                for seed in cfg["analysis_seeds"]:
                    for j, draw in enumerate(LA.pilot_draws(dev, m, seed)):
                        pil = LA.pilot_stats(dev, draw)
                        G = LA.allocate("improved", dev, B, pil, np.random.default_rng([seed, j]), hp=hp)
                        rows.append(dict(alpha=alpha, tau=tau, m=m, seed=seed, draw=j,
                                         ratio_vs_uniform_sameB=LA.L_formula(G, dev) / Lu))
    df = pd.DataFrame(rows)
    df.to_csv(R / "llm" / f"{cfg['run_name']}_dev_tuning_raw.csv", index=False)
    summ = df.groupby(["alpha", "tau"]).ratio_vs_uniform_sameB.mean().reset_index()
    summ.to_csv(R / "llm" / f"{cfg['run_name']}_dev_tuning_summary.csv", index=False)
    best = summ.loc[summ.ratio_vs_uniform_sameB.idxmin()]
    hp = dict(tau=float(best.tau), alpha=float(best.alpha), beta=float(best.alpha),
              selected_on="dev prompts only (eval-pool U-statistic L of the dev batch), mean ratio over m=1..5",
              dev_ratio=float(best.ratio_vs_uniform_sameB))
    hp_path(cfg).write_text(json.dumps(hp, indent=2))
    print(summ.pivot(index="tau", columns="alpha", values="ratio_vs_uniform_sameB").round(4))
    print("selected", hp)
    return hp


def eval_batches(prompts):
    return LA.batches(prompts, "eval")


def run_grid(cfg, prompts, budgets_by_m, hp, floor=2, cap=16, with_direct=False, tag="", methods=None):
    """For every eval batch, pilot size m, seed and pilot draw, allocate the fresh budget B with
    each method and evaluate L on the eval pool."""
    rows = []
    N = cfg["batch_size_N"]
    for b, batch in sorted(eval_batches(prompts).items()):
        Lfull = LA.L_formula(AM.uniform_allocation(N, cfg["total_budget_C"]), batch)
        for m, B in budgets_by_m.items():
            if not (floor * N <= B <= cap * N):
                rows.append(dict(batch=b, m=m, B_fresh=B, floor=floor, cap=cap, method="ALL", infeasible=True))
                continue
            Lu = LA.L_formula(AM.uniform_allocation(N, B), batch)
            for method in FIXED_METHODS:
                if methods and method not in methods:
                    continue
                t0 = time.perf_counter()
                G = LA.allocate(method, batch, B, rng=np.random.default_rng(0), floor=floor, cap=cap, hp=hp) \
                    if not (method == "oracle_restricted" and not AM.restricted_feasible(N, B)) else None
                if G is None:
                    rows.append(dict(batch=b, m=m, B_fresh=B, method=method, infeasible=True)); continue
                if method == "oracle_restricted" and (floor != 2 or cap < 8):
                    continue
                L = LA.L_formula(G, batch)
                rows.append(dict(batch=b, m=m, B_fresh=B, floor=floor, cap=cap, method=method, seed=-1, draw=-1,
                                 L=L, L_uniform_sameB=Lu, L_uniform_full=Lfull,
                                 ratio_sameB=L / Lu, ratio_full=L / Lfull, alloc_seconds=time.perf_counter() - t0,
                                 counts=json.dumps(G.tolist())))
            if m == 0:
                continue
            for seed in cfg["analysis_seeds"]:
                for j, draw in enumerate(LA.pilot_draws(batch, m, seed)):
                    pil = LA.pilot_stats(batch, draw)
                    nclip = LA.plugin_clip_count(batch, pil)
                    n_allfail = sum(int(r.sum() == 0) for r, _ in pil)
                    n_allsucc = sum(int(r.sum() == len(r)) for r, _ in pil)
                    for method in PILOT_METHODS:
                        if methods and method not in methods:
                            continue
                        if method == "threshold" and (floor != 2 or cap < 8):
                            continue
                        if method == "threshold" and not AM.restricted_feasible(N, B):
                            rows.append(dict(batch=b, m=m, B_fresh=B, method=method, infeasible=True)); continue
                        t0 = time.perf_counter()
                        G = LA.allocate(method, batch, B, pil, np.random.default_rng([seed, j, 7]),
                                        floor=floor, cap=cap, hp=hp)
                        dt = time.perf_counter() - t0
                        L = LA.L_formula(G, batch)
                        rows.append(dict(batch=b, m=m, B_fresh=B, floor=floor, cap=cap, method=method, seed=seed,
                                         draw=j, L=L, L_uniform_sameB=Lu, L_uniform_full=Lfull,
                                         ratio_sameB=L / Lu, ratio_full=L / Lfull, alloc_seconds=dt,
                                         plugin_clipped=nclip, pilot_all_fail=n_allfail,
                                         pilot_all_success=n_allsucc, counts=json.dumps(G.tolist())))
    return rows


def summarize(df, keys=("m", "B_fresh", "method")):
    d = df[~df.get("infeasible", pd.Series(False, index=df.index)).fillna(False).astype(bool)].copy()
    out = []
    for k, g in d.groupby(list(keys)):
        rec = dict(zip(keys, k))
        for col in ("ratio_full", "ratio_sameB", "L"):
            per_batch = g.groupby("batch")[col]
            mb = per_batch.mean()
            # main SE: over batches (each batch has its own prompts and pools)
            se = float(mb.std(ddof=1) / np.sqrt(len(mb))) if len(mb) > 1 else np.nan
            # pilot SE given the batches: only the first seed, since the second seed reuses the
            # same pilot responses
            se_pilot = np.nan
            if (g.draw >= 0).any():
                g1 = g[g.seed == g.seed[g.seed >= 0].min()]
                se_b = g1.groupby("batch")[col].apply(lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)
                se_pilot = float(np.sqrt((se_b ** 2).sum()) / len(se_b))
            rec[col] = float(mb.mean()); rec[col + "_se"] = se; rec[col + "_se_pilot"] = se_pilot
            for bb, v in mb.items():
                rec[f"{col}_batch{bb}"] = float(v)
        rec["n_rows"] = len(g)
        if "plugin_clipped" in g:
            rec["plugin_clipped_mean"] = float(g.plugin_clipped.mean())
            rec["pilot_all_fail_mean"] = float(g.pilot_all_fail.mean())
        out.append(rec)
    return pd.DataFrame(out)


def stage_main(cfg, prompts, hp):
    m, B = 4, cfg["total_budget_C"] - cfg["batch_size_N"] * 4  # B = 64 after a pilot of 4
    rows = run_grid(cfg, prompts, {4: B}, hp)
    df = pd.DataFrame(rows)
    df.to_csv(R / "llm" / f"{cfg['run_name']}_main_B{B}_raw.csv", index=False)
    s = summarize(df)
    s.to_csv(R / "llm" / f"{cfg['run_name']}_main_B{B}_summary.csv", index=False)
    # direct checks for uniform, the oracles and the first pilot draw of each method
    direct = []
    for b, batch in sorted(eval_batches(prompts).items()):
        sel = df[(df.batch == b) & ((df.draw <= 0)) & (df.seed.isin([-1, cfg["analysis_seeds"][0]]))]
        for _, row in sel.iterrows():
            if row.get("infeasible") is True or pd.isna(row.get("counts")):
                continue
            G = np.array(json.loads(row.counts))
            t0 = time.time()
            de = LA.direct_eval(G, batch, np.random.default_rng([b, 99]), n_perm=20)
            Lf = LA.L_formula(G, batch)
            direct.append(dict(batch=b, method=row.method, L_formula=Lf,
                               L_formula_jack_se=float(np.sqrt(LA.L_formula_jack_var(G, batch))), **de,
                               counts=row.counts, seconds=time.time() - t0))
        u = np.array(json.loads(sel[sel.method == "uniform"].counts.iloc[0]))
        for _, row in sel.iterrows():
            if pd.isna(row.get("counts")):
                continue
            Rr, se = LA.ratio_jack_se(np.array(json.loads(row.counts)), u, batch)
            for dd in direct:
                if dd["batch"] == b and dd["method"] == row.method:
                    dd["ratio_vs_uniform"] = Rr; dd["ratio_vs_uniform_jack_se"] = se
    dd = pd.DataFrame(direct)
    dd.to_csv(R / "llm" / f"{cfg['run_name']}_main_B{B}_direct_eval.csv", index=False)
    print(s[["method", "ratio_sameB", "ratio_sameB_se", "ratio_full", "ratio_full_se"]].round(4).to_string())
    print(dd[["batch", "method", "L_formula", "L_direct", "vec_trace_var", "mse_vs_ref_corrected",
              "ratio_vs_uniform", "ratio_vs_uniform_jack_se"]].to_string())
    return s, dd


def stage_pilot_cost(cfg, prompts, hp):
    N, Ctot = cfg["batch_size_N"], cfg["total_budget_C"]
    budgets = {m: Ctot - N * m for m in [0] + cfg["pilot_sizes"]}
    df = pd.DataFrame(run_grid(cfg, prompts, budgets, hp))
    df.to_csv(R / "pilot_cost" / f"{cfg['run_name']}_pilot_cost_raw.csv", index=False)
    s = summarize(df)
    s.to_csv(R / "pilot_cost" / f"{cfg['run_name']}_pilot_cost_summary.csv", index=False)
    print(s.pivot(index="m", columns="method", values="ratio_full").round(3).to_string())
    return s


def stage_history(cfg, prompts, hp):
    """One pilot reused for H rounds with a fixed policy. Total budget H*C, of which N*m goes
    to the pilot once and the rest is split evenly over the rounds."""
    N, Ctot = cfg["batch_size_N"], cfg["total_budget_C"]
    rows = []
    for b, batch in sorted(eval_batches(prompts).items()):
        Lfull = LA.L_formula(AM.uniform_allocation(N, Ctot), batch)
        for H in (1, 2, 4, 8, 16):
            for m in cfg["pilot_sizes"]:
                total = H * Ctot - N * m
                per_round = [total // H + (1 if h < total % H else 0) for h in range(H)]
                for method in ("oracle_integer",):
                    Ls = [LA.L_formula(LA.allocate(method, batch, Bh, floor=2, cap=16, hp=hp), batch) for Bh in per_round]
                    rows.append(dict(batch=b, H=H, m=m, method=method, seed=-1, draw=-1,
                                     amortized_pilot_per_round=N * m / H, mean_round_L=np.mean(Ls),
                                     ratio_full=np.mean(Ls) / Lfull))
                for seed in cfg["analysis_seeds"]:
                    for j, draw in enumerate(LA.pilot_draws(batch, m, seed)):
                        pil = LA.pilot_stats(batch, draw)
                        for method in ("improved", "plugin_orig", "success_rate"):
                            Ls = [LA.L_formula(LA.allocate(method, batch, Bh, pil, np.random.default_rng([seed, j, h]),
                                                           hp=hp), batch) for h, Bh in enumerate(per_round)]
                            rows.append(dict(batch=b, H=H, m=m, method=method, seed=seed, draw=j,
                                             amortized_pilot_per_round=N * m / H, mean_round_L=np.mean(Ls),
                                             ratio_full=np.mean(Ls) / Lfull))
    df = pd.DataFrame(rows)
    df.to_csv(R / "history_reuse" / f"{cfg['run_name']}_history_raw.csv", index=False)
    return summarize_history(cfg, df)


def summarize_history(cfg, df):
    N = cfg["batch_size_N"]
    out = []
    for (H, m, method), g in df.groupby(["H", "m", "method"]):
        mb = g.groupby("batch").ratio_full.mean()
        g1 = g[g.seed == g.seed.min()] if (g.seed >= 0).any() else g
        se_b = g1.groupby("batch").ratio_full.apply(lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)
        out.append(dict(H=H, m=m, method=method, amortized_pilot_per_round=N * m / H,
                        ratio_full=mb.mean(), ratio_full_se=float(mb.std(ddof=1) / np.sqrt(len(mb))),
                        ratio_full_se_pilot=float(np.sqrt((se_b ** 2).sum()) / len(mb)) if (g.seed >= 0).any() else np.nan,
                        **{f"ratio_full_batch{k}": v for k, v in mb.items()}))
    s = pd.DataFrame(out)
    s.to_csv(R / "history_reuse" / f"{cfg['run_name']}_history_summary.csv", index=False)
    print(s[s.method == "improved"].pivot(index="m", columns="H", values="ratio_full").round(3).to_string())
    return s


def stage_ablation(cfg, prompts, hp):
    N, Ctot = cfg["batch_size_N"], cfg["total_budget_C"]
    allrows = []
    for floor in (2, 3, 4):
        for cap in (8, 16, 32):
            budgets = {m: Ctot - N * m for m in [0] + cfg["pilot_sizes"]}
            rows = run_grid(cfg, prompts, budgets, hp, floor=floor, cap=cap,
                            methods=("uniform", "oracle_integer", "improved", "plugin_orig"))
            for r in rows:
                r["floor"], r["cap"] = floor, cap
            allrows += rows
    df = pd.DataFrame(allrows)
    df.to_csv(R / "llm" / f"{cfg['run_name']}_floorcap_raw.csv", index=False)
    s = summarize(df, keys=("floor", "cap", "m", "B_fresh", "method"))
    s.to_csv(R / "llm" / f"{cfg['run_name']}_floorcap_summary.csv", index=False)
    inf = df[df.get("infeasible", pd.Series(False, index=df.index)).fillna(False).astype(bool)][["floor", "cap", "m", "B_fresh"]].drop_duplicates()
    inf.to_csv(R / "llm" / f"{cfg['run_name']}_floorcap_infeasible.csv", index=False)
    print(s[s.method.isin(["improved", "oracle_integer"])].pivot_table(index=["floor", "cap"], columns=["method", "m"],
                                                                       values="ratio_full").round(3).to_string())
    return s


def stage_hetero(cfg, prompts, hp):
    rows = []
    N, B = cfg["batch_size_N"], 64
    for d in prompts:
        ref_ev = np.concatenate([d.idx("reference"), d.idx("eval")])
        Q = np.diag(d.M)
        rows.append(dict(prompt_id=d.pid, role=d.role, batch=d.batch,
                         p_all=d.r.mean(), p_ref=d.ref["p"], p_eval=d.ev["p"], p_pilot=d.r[d.idx("pilot")].mean(),
                         EQ_ref=d.ref["EQ"], EQ_success=d.ref["EQ_success"], EQ_failure=d.ref["EQ_failure"],
                         d2_ref=d.ref["d2"], psi_ref=d.ref["psi"], kappa_ref=d.ref["kappa"],
                         psi_eval=d.ev["psi"], kappa_eval=d.ev["kappa"],
                         ratio_d2_over_pqEQ=d.ref["d2"] / max(d.ref["p"] * (1 - d.ref["p"]) * d.ref["EQ"], 1e-30),
                         mean_out_tokens=d.out_tokens.mean(), trunc_rate=d.truncated.mean(),
                         extraction_fail_rate=d.extraction_failed.mean(),
                         corr_len_sqnorm=float(np.corrcoef(d.out_tokens, Q)[0, 1]),
                         mean_logprob_unused=np.nan))  # kept so the column layout matches the saved results
    df = pd.DataFrame(rows)
    # allocations at B = 64 for every eval batch (pilot methods use the first m = 4 draw)
    alloc_rows = []
    for b, batch in sorted(eval_batches(prompts).items()):
        draw = LA.pilot_draws(batch, 4, cfg["analysis_seeds"][0])[0]
        pil = LA.pilot_stats(batch, draw)
        al = {"uniform": LA.allocate("uniform", batch, B),
              "threshold": LA.allocate("threshold", batch, B, pil),
              "plugin_orig": LA.allocate("plugin_orig", batch, B, pil),
              "improved": LA.allocate("improved", batch, B, pil, np.random.default_rng(1), hp=hp),
              "oracle_integer": LA.allocate("oracle_integer", batch, B),
              "oracle_restricted": LA.allocate("oracle_restricted", batch, B)}
        # average improved allocation over all m = 4 draws
        imp_all = [LA.allocate("improved", batch, B, LA.pilot_stats(batch, dr), np.random.default_rng([s, j]), hp=hp)
                   for s in cfg["analysis_seeds"] for j, dr in enumerate(LA.pilot_draws(batch, 4, s))]
        for i, d in enumerate(batch):
            rec = dict(prompt_id=d.pid, batch=b, slot=i, pilot_k_first_draw=int(pil[i][0].sum()),
                       improved_mean_over_pilots=float(np.mean([a[i] for a in imp_all])))
            rec.update({f"G_{k}": int(v[i]) for k, v in al.items()})
            alloc_rows.append(rec)
    al = pd.DataFrame(alloc_rows)
    df = df.merge(al, on=["prompt_id"], how="left", suffixes=("", "_alloc"))
    df.to_csv(R / "tables" / f"{cfg['run_name']}_per_prompt.csv", index=False)
    print(df[["prompt_id", "role", "batch", "p_ref", "EQ_ref", "psi_ref", "kappa_ref", "G_improved", "G_oracle_integer"]]
          .round(4).to_string())
    return df


def stage_cost(cfg, prompts):
    N, Ctot = cfg["batch_size_N"], cfg["total_budget_C"]
    ev = [d for d in prompts if d.role == "eval"]
    tok = np.mean([d.out_tokens.mean() for d in ev])
    gsec = np.mean([d.gen_sec.mean() for d in ev])
    ssec = np.mean([d.score_sec.mean() for d in ev])
    rows = []
    for m in [0] + cfg["pilot_sizes"]:
        B = Ctot - N * m
        for method, needs_pilot_grad in [("uniform_full", None), ("uniform_reduced", None), ("threshold", False),
                                          ("success_rate", False), ("plugin_orig", True), ("improved", True)]:
            if method == "uniform_full" and m > 0:
                continue
            if method != "uniform_full" and m == 0:
                continue
            pilot = 0 if method == "uniform_reduced" else N * m
            fresh = Ctot if method == "uniform_full" else B
            pilot_bw = pilot if needs_pilot_grad else 0
            rows.append(dict(m=m, method=method, pilot_responses=pilot, fresh_responses=fresh,
                             total_responses=pilot + fresh, pilot_tokens=pilot * tok, fresh_tokens=fresh * tok,
                             pilot_backward_passes=pilot_bw, fresh_backward_passes=fresh,
                             gen_seconds=(pilot + fresh) * gsec, score_seconds=(pilot_bw + fresh) * ssec,
                             total_seconds_per_round=(pilot + fresh) * gsec + (pilot_bw + fresh) * ssec))
    df = pd.DataFrame(rows)
    df["note"] = ("per-round practical cost from measured per-response averages on eval prompts "
                  "(gen: fp32 HF, batch 168, amortized; score: one fwd+bwd per response); "
                  "reward-only methods (threshold, success_rate: the pooled ||s||^2 is a common scale that cancels) "
                  "need no pilot backward passes")
    df.to_csv(R / "tables" / f"{cfg['run_name']}_cost_per_round.csv", index=False)
    alld = prompts
    tot = dict(prompts=len(alld), responses=int(sum(len(d.r) for d in alld)),
               generated_tokens=int(sum(d.out_tokens.sum() for d in alld)),
               backward_passes=int(sum(len(d.r) for d in alld)),
               generation_gpu_seconds=float(sum(d.gen_sec.sum() for d in alld)),
               scoring_gpu_seconds=float(sum(d.score_sec.sum() for d in alld)),
               mean_tokens_per_response=float(np.mean(np.concatenate([d.out_tokens for d in alld]))),
               truncation_rate=float(np.mean(np.concatenate([d.truncated for d in alld]))),
               extraction_failure_rate=float(np.mean(np.concatenate([d.extraction_failed for d in alld]))),
               mean_gen_sec_per_response=float(gsec), mean_score_sec_per_response=float(ssec))
    (R / "tables" / f"{cfg['run_name']}_cost_totals.json").write_text(json.dumps(tot, indent=2))
    print(json.dumps(tot, indent=1))
    print(df.drop(columns="note").round(1).to_string())
    return df, tot


def resummarize(cfg):
    """Rebuild the summary CSVs from the raw CSVs."""
    rn = cfg["run_name"]
    df = pd.read_csv(R / "llm" / f"{rn}_main_B64_raw.csv")
    summarize(df).to_csv(R / "llm" / f"{rn}_main_B64_summary.csv", index=False)
    df = pd.read_csv(R / "pilot_cost" / f"{rn}_pilot_cost_raw.csv")
    summarize(df).to_csv(R / "pilot_cost" / f"{rn}_pilot_cost_summary.csv", index=False)
    df = pd.read_csv(R / "llm" / f"{rn}_floorcap_raw.csv")
    summarize(df, keys=("floor", "cap", "m", "B_fresh", "method")).to_csv(R / "llm" / f"{rn}_floorcap_summary.csv", index=False)
    summarize_history(cfg, pd.read_csv(R / "history_reuse" / f"{rn}_history_raw.csv"))
    print("summaries recomputed from raw CSVs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main_experiment.yaml")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--partial", action="store_true", help="allow missing eval prompts (incomplete batches skipped)")
    args = ap.parse_args()
    cfg = C.load_config(C.ROOT / args.config)
    for sub in ("llm", "pilot_cost", "history_reuse", "tables"):
        (R / sub).mkdir(parents=True, exist_ok=True)
    if args.stage == "resummarize":
        resummarize(cfg)
        return
    t0 = time.time()
    prompts = LA.load_prompts(cfg, require_all=not args.partial)
    if args.partial:
        bs = LA.batches(prompts, "eval")
        keep = {b for b, v in bs.items() if len(v) == cfg["batch_size_N"]}
        prompts = [d for d in prompts if d.role == "dev" or d.batch in keep]
        print("complete eval batches:", sorted(keep))
    print(f"loaded {len(prompts)} prompts in {time.time()-t0:.1f}s")
    (R / "llm" / f"{cfg['run_name']}_config_snapshot.json").write_text(json.dumps(cfg, indent=2, default=str))
    stages = ["tune", "main", "pilot_cost", "history", "ablation", "hetero", "cost"] if args.stage == "all" else args.stage.split(",")
    hp = load_hp(cfg)
    for st in stages:
        t1 = time.time()
        print(f"\n===== stage {st} =====")
        if st == "tune":
            hp = stage_tune(cfg, prompts)
        elif st == "main":
            stage_main(cfg, prompts, hp)
        elif st == "pilot_cost":
            stage_pilot_cost(cfg, prompts, hp)
        elif st == "history":
            stage_history(cfg, prompts, hp)
        elif st == "ablation":
            stage_ablation(cfg, prompts, hp)
        elif st == "hetero":
            stage_hetero(cfg, prompts, hp)
        elif st == "resummarize":
            resummarize(cfg)
        elif st == "cost":
            stage_cost(cfg, prompts)
        print(f"stage {st} took {time.time()-t1:.1f}s")


if __name__ == "__main__":
    main()
