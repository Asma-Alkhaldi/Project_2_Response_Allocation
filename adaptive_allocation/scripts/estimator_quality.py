"""How well do the pilot estimates of psi + kappa match the reference-pool values?
Spearman correlation, fraction of zero estimates, all-fail / all-success pilots."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_core as C, llm_analysis as LA, variance_estimators as VE
from paths import RESULTS

cfg = C.load_config(C.ROOT / "configs/main_experiment.yaml")
hp = json.loads((RESULTS / "llm/llm-main-v1_tuned_hyperparameters.json").read_text())
prompts = LA.load_prompts(cfg, roles=("eval",), require_all=False)
bs = {b: v for b, v in LA.batches(prompts).items() if len(v) == 16}
rows = []
for b, batch in bs.items():
    wref = np.array([max(d.ref["psi"], 0) + max(d.ref["kappa"], 0) for d in batch])
    for m in cfg["pilot_sizes"]:
        for seed in cfg["analysis_seeds"]:
            for j, draw in enumerate(LA.pilot_draws(batch, m, seed)):
                pil = LA.pilot_stats(batch, draw)
                Qbar = np.mean(np.concatenate([np.diag(M) for _, M in pil]))
                est = {}
                c = [VE.plugin_coefficients(r, M) for r, M in pil]
                est["plugin_orig"] = np.array([max(x["psi"], 0) + max(x["kappa"], 0) for x in c])
                for name, tau in (("improved", hp["tau"]), ("improved_noshrink", 0.0), ("success_rate", np.inf)):
                    c = [VE.improved_coefficients(r, M, Qbar, tau=tau) for r, M in pil]
                    est[name] = np.array([x["psi"] + x["kappa"] for x in c])
                for name, w in est.items():
                    sp = pd.Series(w).rank().corr(pd.Series(wref).rank()) if np.std(w) > 0 else np.nan
                    rows.append(dict(batch=b, m=m, seed=seed, draw=j, estimator=name, spearman_vs_ref=sp,
                                     frac_zero=float((w == 0).mean()),
                                     log_ratio_rmse=float(np.sqrt(np.mean((np.log(np.maximum(w, 1e-9) / wref.clip(1e-9))) ** 2))),
                                     frac_all_fail=np.mean([r.sum() == 0 for r, _ in pil]),
                                     frac_all_success=np.mean([r.sum() == len(r) for r, _ in pil])))
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "llm/llm-main-v1_estimator_quality_raw.csv", index=False)
s = df.groupby(["m", "estimator"]).agg(spearman=("spearman_vs_ref", "mean"), frac_zero=("frac_zero", "mean"),
                                       frac_constant=("spearman_vs_ref", lambda x: x.isna().mean()),
                                       all_fail=("frac_all_fail", "mean"), all_success=("frac_all_success", "mean")).reset_index()
s.to_csv(RESULTS / "llm/llm-main-v1_estimator_quality_summary.csv", index=False)
print(s.pivot(index="m", columns="estimator", values="spearman").round(3).to_string())
print(s.pivot(index="m", columns="estimator", values="frac_zero").round(3).to_string())
print(s[s.estimator == "plugin_orig"][["m", "all_fail", "all_success"]].round(3).to_string())
