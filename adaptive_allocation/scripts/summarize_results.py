"""Summary tables and diagnostics from the saved results.

    python scripts/summarize_results.py          # diagnostics json + consolidated csv
    python scripts/summarize_results.py --md     # also write the markdown tables
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import allocation_methods as AM  # noqa: E402
import gradient_estimator as GE  # noqa: E402
import llm_analysis as LA  # noqa: E402
import llm_core as C  # noqa: E402

RUN = "llm-main-v1"
from paths import RESULTS as R  # noqa: E402
T = R / "tables"


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    out = {}
    pp = pd.read_csv(T / f"{RUN}_per_prompt.csv")
    ev = pp[pp.role == "eval"]
    # prompt heterogeneity
    w = ev.psi_ref.clip(lower=0) + ev.kappa_ref.clip(lower=0)
    pq = ev.p_ref * (1 - ev.p_ref)
    het = dict(n_prompts=len(ev), p_mean=ev.p_ref.mean(), p_sd=ev.p_ref.std(),
               frac_p_ge_0_95=float((ev.p_ref >= 0.95).mean()), frac_p_le_0_05=float((ev.p_ref <= 0.05).mean()),
               frac_p_in_0_2_0_8=float(((ev.p_ref >= 0.2) & (ev.p_ref <= 0.8)).mean()),
               EQ_cv=ev.EQ_ref.std() / ev.EQ_ref.mean(), EQ_min=ev.EQ_ref.min(), EQ_max=ev.EQ_ref.max(),
               corr_p_EQ=float(np.corrcoef(ev.p_ref, ev.EQ_ref)[0, 1]),
               EQ_success_over_failure_median=float((ev.EQ_success / ev.EQ_failure).median()),
               psi_cv=ev.psi_ref.std() / ev.psi_ref.mean(), kappa_cv=ev.kappa_ref.std() / ev.kappa_ref.mean(),
               psi_over_kappa_median=float((ev.psi_ref / ev.kappa_ref)[ev.kappa_ref > 1e3].median()),
               d2_over_pqEQ_median_abs=float(ev.ratio_d2_over_pqEQ.abs()[pq > 0.01].median()),
               R2_w_on_pq=float(np.corrcoef(pq, w)[0, 1] ** 2),
               R2_w_on_pqEQ=float(np.corrcoef(pq * ev.EQ_ref, w)[0, 1] ** 2),
               corr_len_sqnorm_median=float(ev.corr_len_sqnorm.median()))
    # pairs of prompts with the same p but different coefficients
    pairs = []
    e = ev.reset_index(drop=True)
    for i in range(len(e)):
        for j in range(i + 1, len(e)):
            if abs(e.p_ref[i] - e.p_ref[j]) <= 0.02 and 0.1 < e.p_ref[i] < 0.95:
                wi = e.psi_ref[i] + e.kappa_ref[i]; wj = e.psi_ref[j] + e.kappa_ref[j]
                pairs.append(dict(a=e.prompt_id[i], b=e.prompt_id[j], p_a=e.p_ref[i], p_b=e.p_ref[j],
                                  EQ_a=e.EQ_ref[i], EQ_b=e.EQ_ref[j], w_a=wi, w_b=wj, w_ratio=max(wi, wj) / min(wi, wj),
                                  G_or_a=e.G_oracle_integer[i], G_or_b=e.G_oracle_integer[j]))
    pairs = pd.DataFrame(pairs).sort_values("w_ratio", ascending=False)
    pairs.to_csv(T / f"{RUN}_same_p_pairs.csv", index=False)
    het["n_same_p_pairs"] = len(pairs)
    het["max_w_ratio_same_p"] = float(pairs.w_ratio.max()) if len(pairs) else np.nan
    het["median_w_ratio_same_p"] = float(pairs.w_ratio.median()) if len(pairs) else np.nan
    out["heterogeneity"] = het
    s = pd.read_csv(R / "llm" / f"{RUN}_main_B64_summary.csv")
    d = pd.read_csv(R / "llm" / f"{RUN}_main_B64_direct_eval.csv")
    # does L from the reference pool rank allocations the same way as L from the eval pool?
    cfg = C.load_config(C.ROOT / "configs/main_experiment.yaml")
    prompts = LA.load_prompts(cfg, roles=("eval",), require_all=False)
    bs = {b: v for b, v in LA.batches(prompts).items() if len(v) == 16}
    rk = []
    raw = pd.read_csv(R / "llm" / f"{RUN}_main_B64_raw.csv")
    for b, batch in bs.items():
        g = raw[(raw.batch == b) & raw.counts.notna()]
        pred = [LA.L_formula(np.array(json.loads(c)), batch, "ref") for c in g.counts]
        obs = list(g.L)
        rk.append(dict(batch=b, spearman_pred_vs_heldout=spearman(pred, obs), n_allocations=len(g)))
    rk = pd.DataFrame(rk)
    # unbiasedness: E||g_eval - g_ref||^2 should equal (1/N^2) sum_q [v_q^eval(64) + v_q^ref(64)]
    ub = []
    for b, batch in bs.items():
        ge = np.mean([GE.loo_direct(x.r[x.idx("eval")], x.S[x.idx("eval")]) for x in batch], 0)
        gr = np.mean([GE.loo_direct(x.r[x.idx("reference")], x.S[x.idx("reference")]) for x in batch], 0)
        expv = sum(AM.within_variance(x.ev["psi"], x.ev["kappa"], 64) + AM.within_variance(x.ref["psi"], x.ref["kappa"], 64)
                   for x in batch) / 256
        ub.append(dict(batch=b, sq_diff=float(((ge - gr) ** 2).sum()), expected_if_unbiased=float(expv),
                       g_ref_sqnorm=float(gr @ gr)))
    out["unbiasedness_eval_vs_ref"] = ub
    out["ranking_agreement"] = dict(mean_spearman=float(rk.spearman_pred_vs_heldout.mean()),
                                    per_batch=rk.spearman_pred_vs_heldout.round(3).tolist())
    d["direct_over_formula"] = d.L_direct / d.L_formula
    d["vec_over_formula"] = d.vec_trace_var / d.L_formula
    d["mse_over_formula"] = d.mse_vs_ref_corrected / d.L_formula
    out["formula_vs_direct"] = dict(direct_over_formula_mean=float(d.direct_over_formula.mean()),
                                    direct_over_formula_range=[float(d.direct_over_formula.min()), float(d.direct_over_formula.max())],
                                    vec_over_formula_mean=float(d.vec_over_formula.mean()),
                                    mse_over_formula_mean=float(d.mse_over_formula.mean()),
                                    g_ref_sqnorm_median=float(d.g_ref_sqnorm.median()))
    pc = pd.read_csv(R / "pilot_cost" / f"{RUN}_pilot_cost_summary.csv").assign(experiment="pilot_cost")
    hi = pd.read_csv(R / "history_reuse" / f"{RUN}_history_summary.csv").assign(experiment="history_reuse")
    cons = pd.concat([s.assign(experiment="main_B64_m4"), pc, hi], ignore_index=True)
    cons.to_csv(T / f"{RUN}_consolidated_results.csv", index=False)
    (T / f"{RUN}_diagnostics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))
    print("\nSAME-p PAIRS (top 8)\n", pairs.head(8).round(3).to_string())
    print("\nDIRECT EVAL\n", d[["batch", "method", "L_formula", "L_formula_jack_se", "L_direct", "vec_trace_var",
                                 "mse_vs_ref_corrected", "ratio_vs_uniform", "ratio_vs_uniform_jack_se"]].round(3).to_string())


def markdown_tables(run=RUN):
    """Markdown versions of the result tables."""
    L = []
    names = {"uniform": "Uniform", "threshold": "Threshold {2,4,8} (midterm)", "success_rate": "Success-rate only (smoothed p)",
             "plugin_orig": "Plug-in (original, slot-order ties)", "plugin_fair": "Plug-in + fair ties",
             "improved_noshrink": "Smoothed, no score shrinkage (τ=0)", "improved": "**Improved** (smoothed + shrunk τ=2 + fair ties)",
             "oracle_restricted": "Approx. oracle, {2,4,8}", "oracle_integer": "Approx. oracle, integers 2..16"}
    s = pd.read_csv(R / "llm" / f"{run}_main_B64_summary.csv").set_index("method")
    d = pd.read_csv(R / "llm" / f"{run}_main_B64_direct_eval.csv")
    bcols = sorted(c for c in s.columns if c.startswith("ratio_sameB_batch"))
    L.append("| Method | Var/uniform (same B=64) ± batch SE | per batch (0–5) | Var/uniform C=128 (pilot charged) | held-out L (sketch-norm² units, mean over batches) |")
    L.append("|---|---|---|---|---|")
    for m in names:
        if m not in s.index:
            continue
        r = s.loc[m]
        se = "" if not np.isfinite(r.ratio_sameB_se) or r.ratio_sameB_se < 1e-6 else f" ± {r.ratio_sameB_se:.3f}"
        L.append(f"| {names[m]} | {r.ratio_sameB:.3f}{se} | {' / '.join(f'{r[c]:.3f}' for c in bcols)} | "
                 f"{r.ratio_full:.3f} | {r.L:.1f} |")
    L.append("")
    L.append("Direct checks on the held-out eval pool (practical methods: first pilot draw, seed 2026), averaged over batches:\n")
    L.append("| Method | U-stat L | direct disjoint-group var | vector trace var (T reps) | MSE vs g_ref − Var(g_ref) | ratio vs uniform ± jackknife SE |")
    L.append("|---|---|---|---|---|---|")
    for m in names:
        g = d[d.method == m]
        if len(g) == 0:
            continue
        se = np.sqrt((g.ratio_vs_uniform_jack_se ** 2).sum()) / len(g)
        L.append(f"| {names[m]} | {g.L_formula.mean():.1f} | {g.L_direct.mean():.1f} | {g.vec_trace_var.mean():.1f} (T={int(g.vec_T.min())}–{int(g.vec_T.max())}) | "
                 f"{g.mse_vs_ref_corrected.mean():.1f} | {g.ratio_vs_uniform.mean():.3f} ± {se:.3f} |")
    # pilot cost
    pc = pd.read_csv(R / "pilot_cost" / f"{run}_pilot_cost_summary.csv")
    L.append("\nPilot cost (C = 128 total; ratio to uniform with all 128 responses, no pilot. ± = batch-level SE over the 6 evaluation batches, all methods):\n")
    meths = ["uniform", "threshold", "success_rate", "plugin_orig", "improved_noshrink", "improved", "oracle_integer", "oracle_restricted"]
    L.append("| m | B_fresh | " + " | ".join(("Uniform (reduced B)" if m == "uniform" else names[m].replace("**", "")) for m in meths) + " |")
    L.append("|---|---|" + "---|" * len(meths))
    for mm in sorted(pc.m.unique()):
        row = [str(mm), str(int(128 - 16 * mm))]
        for m in meths:
            g = pc[(pc.m == mm) & (pc.method == m)]
            if len(g) == 0:
                row.append("—"); continue
            v, se = g.ratio_full.iloc[0], g.ratio_full_se.iloc[0]
            row.append(f"{v:.3f}" + (f" ± {se:.3f}" if np.isfinite(se) and se > 1e-6 else ""))
        L.append("| " + " | ".join(row) + " |")
    L.append("\nSame pilot sizes, ratio to uniform at the SAME reduced fresh budget (isolates allocation quality from pilot cost):\n")
    L.append("| m | " + " | ".join(names[m].replace("**", "") for m in meths[1:]) + " |")
    L.append("|---|" + "---|" * (len(meths) - 1))
    for mm in sorted(pc.m.unique()):
        if mm == 0:
            continue
        row = [str(mm)]
        for m in meths[1:]:
            g = pc[(pc.m == mm) & (pc.method == m)]
            row.append(f"{g.ratio_sameB.iloc[0]:.3f}" if len(g) else "—")
        L.append("| " + " | ".join(row) + " |")
    # history
    h = pd.read_csv(R / "history_reuse" / f"{run}_history_summary.csv")
    for meth in ("improved", "oracle_integer", "plugin_orig", "success_rate"):
        L.append(f"\nHistorical reuse (simulated amortisation, frozen policy) — {names[meth].replace('**', '')}: mean per-round variance / uniform C=128 (rows m, columns H; ± = batch SE)\n")
        L.append("| m | " + " | ".join(f"H={H}" for H in sorted(h.H.unique())) + " |")
        L.append("|---|" + "---|" * h.H.nunique())
        for mm in sorted(h.m.unique()):
            g = h[(h.method == meth) & (h.m == mm)].set_index("H")
            L.append(f"| {mm} | " + " | ".join(f"{g.ratio_full[H]:.3f}" + (f" ± {g.ratio_full_se[H]:.3f}" if g.ratio_full_se[H] > 1e-6 else "")
                                                for H in sorted(h.H.unique())) + " |")
    # floor/cap
    fp = R / "llm" / f"{run}_floorcap_summary.csv"
    if fp.exists():
        f = pd.read_csv(fp)
        for meth in ("improved", "oracle_integer", "plugin_orig"):
            L.append(f"\nFloor/cap ablation — {names[meth].replace('**', '')} (ratio to uniform C=128 floor 2; rows floor,cap; columns m)\n")
            ms = sorted(f.m.unique())
            L.append("| floor, cap | " + " | ".join(f"m={m}" for m in ms) + " |")
            L.append("|---|" + "---|" * len(ms))
            for (fl, cp), g in f[f.method == meth].groupby(["floor", "cap"]):
                g = g.set_index("m")
                L.append(f"| {fl}, {cp} | " + " | ".join(f"{g.ratio_full[m]:.3f}" if m in g.index else "infeasible/—" for m in ms) + " |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
    if "--md" in sys.argv:
        (T / f"{RUN}_tables.md").write_text(markdown_tables())
