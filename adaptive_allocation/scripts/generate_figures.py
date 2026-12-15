"""Figures (PNG + PDF) from the result CSVs. The data behind each figure is saved next to it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, RESULTS as RES, FIGURES as FIG  # noqa: E402,F401
RUN = sys.argv[1] if len(sys.argv) > 1 else "llm-main-v1"

T5 = 2.571  # t quantile, 95% interval over 6 batches
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.bbox": "tight", "figure.dpi": 110})

# method -> (label, color, marker)
STYLE = {
    "uniform": ("Uniform", "#666666", "s"),
    "uniform_full": ("Uniform, C=128, no pilot", "#191919", None),
    "uniform_reduced": ("Uniform, reduced fresh B", "#9c9c9c", "s"),
    "threshold": ("Threshold (midterm)", "#f47230", "v"),
    "success_rate": ("Success-rate only (smoothed)", "#6a4ce2", "D"),
    "plugin_orig": ("Plug-in (midterm-style)", "#ee7fac", "x"),
    "plugin_fair": ("Plug-in + fair ties", "#f2a600", "P"),
    "improved_noshrink": ("Smoothed, no score shrinkage", "#00b894", "^"),
    "improved": ("Improved (smoothed + shrunk + fair ties)", "#257de0", "o"),
    "oracle_restricted": ("Approx. oracle {2,4,8}", "#008a17", "h"),
    "oracle_integer": ("Approx. oracle (integer)", "#008a17", "*"),
    # synthetic experiment
    "smoothed_fair": ("Smoothed + fair ties", "#257de0", "o"),
    "smoothed_slot_ties": ("Smoothed, slot-order ties", "#00b894", "^"),
    "threshold_smoothed": ("Threshold, smoothed p", "#f2a600", "P"),
}
SHORT = {"uniform": "Uniform", "threshold": "Threshold", "success_rate": "Success\nrate only", "plugin_orig": "Plug-in\n(orig.)",
         "plugin_fair": "Plug-in\n+fair ties", "improved_noshrink": "Smoothed\nno shrink", "improved": "Improved",
         "oracle_restricted": "Oracle\n{2,4,8}", "oracle_integer": "Oracle\n(integer)"}
MAIN_ORDER = ["uniform", "threshold", "success_rate", "plugin_orig", "plugin_fair", "improved_noshrink",
              "improved", "oracle_restricted", "oracle_integer"]


def save(fig, name, data: pd.DataFrame):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    data.to_csv(FIG / f"{name}_data.csv", index=False)
    plt.close(fig)
    print("saved", name)


def fig1_main():
    p = RES / "llm" / f"{RUN}_main_B64_summary.csv"
    dpath = RES / "llm" / f"{RUN}_main_B64_direct_eval.csv"
    if not p.exists():
        return
    s = pd.read_csv(p).set_index("method")
    meths = [m for m in MAIN_ORDER if m in s.index]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(meths))
    for i, m in enumerate(meths):
        lab, col, mk = STYLE[m]
        v, se = s.loc[m, "ratio_sameB"], s.loc[m, "ratio_sameB_se"]
        ax.bar(i, v, color=col, width=0.62, edgecolor="white", linewidth=2)
        ax.errorbar(i, v, yerr=T5 * se if np.isfinite(se) and se > 0 else None, color="#191919", capsize=4, lw=1.4)
        bcols = [c for c in s.columns if c.startswith("ratio_sameB_batch")]
        ax.scatter(i + np.linspace(-0.18, 0.18, len(bcols)), s.loc[m, bcols], color="#191919", s=14, zorder=3)
        top = max(v + (T5 * se if np.isfinite(se) else 0), float(np.nanmax(s.loc[m, bcols])))
        ax.text(i, top + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.axhline(1, color="#191919", ls="--", lw=1.2)
    ax.set_xticks(x, [SHORT[m] for m in meths], fontsize=10)
    ax.set_ylabel("Fresh-gradient variance / uniform\n(same fresh budget B = 64)")
    nb = len([c for c in s.columns if c.startswith("ratio_sameB_batch")])
    ax.set_title(f"Qwen2.5-1.5B / GSM8K, fresh B = 64, pilot m = 4\n({nb} batches; dots = batches; bars = 95% t-interval over batches)")
    if dpath.exists():
        d = pd.read_csv(dpath)
        ax2 = axes[1]
        for m in meths:
            g = d[d.method == m]
            if len(g) == 0:
                continue
            lab, col, mk = STYLE[m]
            ax2.scatter(g.L_formula, g.L_direct, color=col, marker=mk or "o", s=70, label=lab,
                        edgecolor="white", linewidth=0.8)
        lim = [0, max(d.L_formula.max(), d.L_direct.max()) * 1.05]
        ax2.plot(lim, lim, color="#666666", lw=1)
        ax2.set_xlabel("L from eval-pool U-statistics ψ, κ\n(squared sketch-norm units)")
        ax2.set_ylabel("Direct variance, disjoint groups")
        ax2.set_title("Held-out eval pool: two variance estimates")
        ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "fig1_llm_allocation_comparison", s.reset_index())


def fig2_pilot_cost():
    p = RES / "pilot_cost" / f"{RUN}_pilot_cost_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in ["uniform", "threshold", "success_rate", "plugin_orig", "improved", "oracle_integer"]:
        g = s[s.method == m].sort_values("m")
        if m == "uniform":
            g = g[g.m > 0]
            lab, col, mk = STYLE["uniform_reduced"]
        else:
            lab, col, mk = STYLE[m]
        if m != "uniform" and m != "oracle_integer":
            g = g[g.m > 0]
        ax.errorbar(g.m, g.ratio_full, yerr=T5 * g.ratio_full_se.fillna(0), color=col, marker=mk, ms=8, lw=2,
                    capsize=3, label=lab, ls="--" if m in ("uniform", "oracle_integer") else "-")
    ax.axhline(1, color="#191919", lw=1.5)
    ax.text(5.05, 1.0, " uniform, all 128\n responses, no pilot", va="center", fontsize=10)
    ax.set_yscale("log")
    ax.set_xlabel("Pilot responses per prompt m   (fresh budget B = 128 − 16m)")
    ax.set_ylabel("Variance / uniform with C = 128 (log)")
    nb = len([c for c in s.columns if c.startswith("ratio_full_batch")])
    ax.set_title(f"Pilot charged to the same total budget C = 128\n({nb} eval batches × 16 prompts; bars = 95% t-interval over batches)")
    ax.set_xticks(range(0, 6))
    ax.legend(fontsize=9, loc="upper left")
    save(fig, "fig2_pilot_cost", s)


def fig3_per_prompt():
    p = RES / "tables" / f"{RUN}_per_prompt.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df.role == "eval"]
    bs = sorted(df.batch.unique())[:2]  # only plot two batches
    fig, axes = plt.subplots(len(bs), 1, figsize=(14, 3.6 * len(bs)), squeeze=False)
    for ax, b in zip(axes[:, 0], bs):
        g = df[df.batch == b].sort_values("G_oracle_integer", ascending=False).reset_index(drop=True)
        x = np.arange(len(g))
        w = 0.27
        ax.bar(x - w, g.G_uniform, w, color=STYLE["uniform"][1], label="Uniform", edgecolor="white")
        ax.bar(x, g.improved_mean_over_pilots, w, color=STYLE["improved"][1], label="Improved (mean over m=4 pilots)",
               edgecolor="white")
        ax.bar(x + w, g.G_oracle_integer, w, color=STYLE["oracle_integer"][1], label="Approx. oracle", edgecolor="white")
        ax.set_xticks(x, [f"p={pp:.2f}\n‖s‖²={q/1e3:.0f}k" for pp, q in zip(g.p_ref, g.EQ_ref)], fontsize=8)
        ax.set_ylabel("Responses G_q")
        ax.set_title(f"Eval batch {b}: per-prompt counts at fresh B = 64 (p, E‖s‖² from reference pool)")
        ax.legend(fontsize=9, ncol=3, loc="upper right")
    fig.tight_layout()
    save(fig, "fig3_per_prompt_allocation", df)


def fig4_heterogeneity():
    p = RES / "tables" / f"{RUN}_per_prompt.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    ax.hist(df.p_ref, bins=np.linspace(0, 1, 21), color="#257de0", edgecolor="white")
    ax.set_xlabel("Success probability p_q (reference pool, 64 resp.)")
    ax.set_ylabel("Prompts")
    ax.set_title(f"Success rates ({len(df)} prompts)")
    ax = axes[1]
    ax.scatter(df.p_ref, df.EQ_ref / 1e3, color="#257de0", s=45, edgecolor="white")
    ax.set_xlabel("p_q")
    ax.set_ylabel("E‖s‖² (thousands)")
    ax.set_title("Policy-score energy vs success rate")
    ax = axes[2]
    w = df.psi_ref.clip(lower=0) + df.kappa_ref.clip(lower=0)
    pq = df.p_ref * (1 - df.p_ref)
    ax.scatter(pq, w / 1e3, color="#008a17", s=45, edgecolor="white", label="ψ_q + κ_q (reference)")
    ax.set_xlabel("p_q (1 − p_q)")
    ax.set_ylabel("ψ_q + κ_q (thousands)")
    ax.set_title("Variance coefficients vs success variance")
    fig.tight_layout()
    save(fig, "fig4_prompt_heterogeneity", df)


def fig5_synthetic():
    p = RES / "synthetic" / "synthetic_improved_estimator.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df.groupby(["scale", "m", "method"]).agg(ratio=("ratio", "mean"), se=("se", "max")).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    for ax, sc in zip(axes, (1, 4, 8)):
        for m in ["uniform_reduced", "threshold", "plugin_orig", "plugin_fair", "smoothed_fair", "oracle_integer"]:
            g = df[(df.scale == sc) & (df.method == m)].sort_values("m")
            lab, col, mk = STYLE[m]
            if m == "oracle_integer":
                lab = "Exact oracle (integer)"
            ax.errorbar(g.m, g.ratio, yerr=2 * g.se, color=col, marker=mk, ms=8, lw=2, capsize=3, label=lab,
                        ls="--" if m in ("uniform_reduced", "oracle_integer") else "-")
        ax.axhline(1, color="#191919", lw=1.3)
        ax.set_yscale("log")
        ax.set_title(f"Finite model, q003 score scale {sc}")
        ax.set_xlabel("Pilot size m"); ax.set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylabel("Variance / uniform C=128 (mean of 2 seeds)")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    save(fig, "fig5_synthetic_improved_estimator", df)


def fig6_history():
    p = RES / "history_reuse" / f"{RUN}_history_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    cols = ["#257de0", "#f47230", "#00b894", "#ee7fac", "#6a4ce2"]
    for ax, meth in zip(axes, ["improved", "plugin_orig"]):
        for c, m in zip(cols, sorted(s.m.unique())):
            g = s[(s.method == meth) & (s.m == m)].sort_values("H")
            ax.errorbar(g.H, g.ratio_full, yerr=T5 * g.ratio_full_se, color=c, marker="o", lw=2, capsize=3, label=f"pilot m={m}")
        g = s[(s.method == "oracle_integer") & (s.m == 1)].sort_values("H")
        ax.plot(g.H, g.ratio_full, color="#008a17", ls="--", marker="*", ms=10, label="approx. oracle, m=1 cost")
        ax.axhline(1, color="#191919", lw=1.3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        if meth == "improved":
            ins = ax.inset_axes([0.42, 0.38, 0.55, 0.45])
            for c, m in zip(cols, sorted(s.m.unique())):
                g = s[(s.method == meth) & (s.m == m) & (s.H >= 4)].sort_values("H")
                ins.errorbar(g.H, g.ratio_full, yerr=T5 * g.ratio_full_se, color=c, marker="o", lw=1.5, capsize=2)
            ins.axhline(1, color="#191919", lw=1)
            ins.set_xscale("log", base=2); ins.set_xticks([4, 8, 16], ["4", "8", "16"])
            ins.set_title("zoom, H ≥ 4", fontsize=10); ins.tick_params(labelsize=9)
        ax.set_xlabel("Reuse horizon H (rounds sharing one pilot)")
        ax.set_title(f"{STYLE[meth][0]}")
    axes[0].set_ylabel("Mean per-round variance / uniform C=128")
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("Simulated reuse of one pilot for H rounds at a frozen policy (offline amortisation, not RL updates)", y=1.02)
    fig.tight_layout()
    save(fig, "fig6_history_reuse", s)


def fig7_cost():
    p = RES / "tables" / f"{RUN}_cost_per_round.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df.method.isin(["uniform_full", "threshold", "improved"])]
    df["label"] = [("Uniform C=128" if m == "uniform_full" else f"{STYLE[m][0].split(' (')[0]} m={mm}")
                   for m, mm in zip(df.method, df.m)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    x = np.arange(len(df))
    gen_p = df.pilot_responses / df.total_responses * df.gen_seconds
    gen_f = df.gen_seconds - gen_p
    sc_p = df.pilot_backward_passes / (df.pilot_backward_passes + df.fresh_backward_passes) * df.score_seconds
    sc_f = df.score_seconds - sc_p
    ax = axes[0]
    bottoms = np.zeros(len(df))
    for vals, lab, col in [(gen_f, "fresh generation", "#257de0"), (gen_p, "pilot generation", "#f47230"),
                           (sc_f, "fresh backward", "#00b894"), (sc_p, "pilot backward", "#ee7fac")]:
        ax.bar(x, vals, bottom=bottoms, color=col, label=lab, edgecolor="white", linewidth=1.5)
        bottoms += vals.values
    ax.set_xticks(x, df.label, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("GPU-seconds per round (measured averages)")
    ax.set_title("Per-round cost (A5000, fp32)")
    ax.legend(fontsize=9)
    ax = axes[1]
    ax.bar(x, df.fresh_backward_passes, color="#00b894", label="fresh backward passes", edgecolor="white", linewidth=1.5)
    ax.bar(x, df.pilot_backward_passes, bottom=df.fresh_backward_passes, color="#ee7fac", label="pilot backward passes",
           edgecolor="white", linewidth=1.5)
    ax.set_xticks(x, df.label, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Backward passes per round")
    ax.set_title(f"Gradient cost (128 responses ≈ {df.pilot_tokens.iloc[0] + df.fresh_tokens.iloc[0]:,.0f} tokens,\nestimated from global mean tokens/response)")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "fig7_computational_cost", df)


def fig8_floorcap():
    p = RES / "llm" / f"{RUN}_floorcap_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, meth in zip(axes, ["plugin_orig", "oracle_integer"]):
        for (fl, cap), g in s[s.method == meth].groupby(["floor", "cap"]):
            g = g.sort_values("m")
            ls = {8: ":", 16: "-", 32: "--"}[cap]
            col = {2: "#257de0", 3: "#f47230", 4: "#00b894"}[fl]
            ax.plot(g.m, g.ratio_full, ls=ls, color=col, marker="o", label=f"floor {fl}, cap {cap}")
        ax.axhline(1, color="#191919", lw=1.3)
        ax.set_title(STYLE[meth][0] + ("\n(improved: floors/caps change ratios by ≤ 0.001 except where a floor forces uniform)" if meth == "plugin_orig" else ""))
        ax.set_xlabel("Pilot size m (C = 128)"); ax.set_xticks(range(0, 6))
    axes[0].set_ylabel("Variance / uniform C=128")
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, "fig8_floor_cap_ablation", s)


def fig9_tau_ablation():
    p = RES / "audit" / "tau_grid_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    s = s[np.isfinite(s.tau)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    cols = {1: "#9ec5f2", 2: "#6aa5ea", 3: "#257de0", 4: "#1a5aa6", 5: "#0f3566"}
    xt = sorted(s.tau.unique())
    xpos = {t: i for i, t in enumerate(xt)}
    for ax, col, title in ((axes[0], "eval_mean", "6 evaluation batches (post hoc; 95% t-interval)"),
                           (axes[1], "dev", "development batch (used to select τ)")):
        for m, g in s.groupby("m"):
            g = g.sort_values("tau")
            x = [xpos[t] for t in g.tau]
            if col == "eval_mean":
                ax.errorbar(x, g[col], yerr=T5 * g.eval_batch_se, color=cols[m], marker="o", lw=2, capsize=3,
                            label=f"m={m}")
            else:
                ax.plot(x, g[col], color=cols[m], marker="o", lw=2, label=f"m={m}")
        ax.axhline(1, color="#191919", ls="--", lw=1.2)
        ax.axvline(xpos[2.0], color="#9c9c9c", lw=6, alpha=0.3)
        ax.text(xpos[2.0], 1.012, "selected τ=2", ha="center", fontsize=10)
        ax.set_xticks(range(len(xt)), [f"{t:g}" for t in xt])
        ax.set_xlabel("shrinkage τ (pseudo-responses toward batch-mean ‖s‖²)")
        ax.set_title(title)
    axes[0].set_ylabel("Variance / uniform (same fresh budget)")
    axes[0].legend(fontsize=10, loc="lower right")
    fig.suptitle("Improved estimator: effect of score-energy shrinkage τ (Laplace prior fixed)", y=1.02)
    fig.tight_layout()
    save(fig, "fig9_tau_ablation", s)


if __name__ == "__main__":
    for f in (fig1_main, fig2_pilot_cost, fig3_per_prompt, fig4_heterogeneity, fig5_synthetic, fig6_history,
              fig7_cost, fig8_floorcap, fig9_tau_ablation):
        try:
            f()
        except Exception as e:
            print("FAILED", f.__name__, repr(e))
