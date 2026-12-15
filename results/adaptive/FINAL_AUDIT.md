# Final scientific audit — adaptive response allocation on Qwen2.5-1.5B / GSM8K

> **Note on paths (added for the GitHub release).** This document was written in the original working folder and its
> content is unchanged apart from removing one absolute local path. Path mapping to this repository:
> `scripts/`, `configs/`, `tests/` → `adaptive_allocation/…`; `results/<x>` → `results/adaptive/<x>`;
> `results/figures/` → `figures/adaptive/`; `cache/` → `adaptive_allocation/cache/` (not in git); `logs/` → `results/adaptive/logs/`
> (only a subset of logs is included). For current commands see the repository [README](../../README.md).

Audit date 2026-12-02. Everything here was recomputed **offline from the cached responses and policy scores**
(`cache/`). No new LLM generation or gradient extraction was run: no check turned up a correctness problem that
would need one.

* Code: `scripts/audit.py`. Outputs: `results/audit/` (`audit_results.json` plus one CSV per check).
  Log: `logs/audit.log`.
* Pre-audit copies of every summary table and of `FINAL_RESULTS.md` are kept in
  `results/audit/pre_audit_summaries/`.
* Summary CSVs were recomputed from the unchanged raw CSVs with
  `run_llm_experiments.py --stage resummarize`. Figures were regenerated, and a new `fig9_tau_ablation` was added.

---------------------------------------------------------------------------------------------------

## 0. Summary of corrections

| # | issue found | correction | effect on conclusions |
|---|---|---|---|
| 1 | **Standard errors were too small.** The ± values were SEs over pilot draws only, and they counted the two re-partition seeds as independent. | The primary ± is now the **batch-level SE over the 6 evaluation batches**: 95% t-interval, df = 5, t = 2.571. Pilot-level and eval-pool SEs are reported separately as conditional components. | Improved at m = 4: 0.914 **± 0.014** (was ± 0.003), 95% CI [0.878, 0.950]. All improved-vs-uniform conclusions survive: p ≤ 0.005 at every m, 6/6 batches. |
| 2 | Plug-in reported as "worse than uniform" at m = 4. | At m = 4 it is 1.044 ± 0.061, CI [0.887, 1.202], below 1 in 3/6 batches: **not significantly different from uniform**. At m = 5 it is 0.961 (5/6 batches below 1, not significant). | The plug-in is clearly worse only for m ≤ 3 (m = 1: 2.53). It is the least reliable rule at every m. |
| 3 | "Improved is the only practical rule that beats uniform." | False: the **τ = 0 (unshrunk) variant also beats uniform**, and by more (0.902 at m = 4). | τ = 0 is reported as an ablation; τ = 2 stays primary because it was selected on dev. |
| 4 | "A smoothed success-rate rule reproduces uniform exactly" (stated as a general fact). | Proved to hold **only for the integer budgets of the main/pilot-cost grid**. Under reuse the same rule gives 3–6% lower variance than uniform at the same per-round budget (§4). | "Success rate is useless" is withdrawn. Success-only is weaker than score-aware allocation. |
| 5 | Column labelled "held-out L ×10³" showed L/10³ (0.714), while another table showed L = 713.6. | Header bug only: both are L = 713.6 in squared sketch-norm units. Tables now print L directly; fig1 axes are relabelled. | None. |
| 6 | "Variance coefficients follow p(1−p)·E‖s‖² with R² = 0.995" was presented as an empirical finding. | It is near an algebraic identity: ψ + κ = E[(r−p)²Q] + p(1−p)E[Q], and ‖d‖² cancels. Both sides also come from the same pool. Out of sample (eval pool predicted from the reference pool): **R² 0.79 for p(1−p) vs 0.90 for p(1−p)·E‖s‖²**. The ceiling, ref w predicting eval w, is 0.90. | Score energy still adds clear information. Claims now use the out-of-sample numbers. |
| 7 | "Same-p prompts differ by up to 3×." | The 3.0× is a reference-pool estimate. On the independent eval pool the ordering of the 146 same-p pairs is confirmed for **70.5%** (50% = chance); the median eval ratio is 1.46. | Heterogeneity at equal p is real but noisy. "Up to 3×" is now flagged as a single-pool maximum. |
| 8 | Break-even of historical reuse "at H ≈ 4–8". | At H = 8 all point estimates are < 1, but every 95% CI includes 1. CIs exclude 1 only at **H = 16** (all m). | Wording: "point estimates cross 1 between H = 4 and 8; significant gain at H = 16 (1.8–6.0%)". |
| 9 | Approximate oracle described as an "upper bound" / "oracle bound". | It is a **benchmark**, not a bound. Its coefficients are noisy 64-response estimates evaluated out of sample. The true-coefficient oracle could do better, and a better practical rule could in principle approach it. Its m = 1 "break-even" (0.971) has CI [0.924, 1.017]. | Wording changed throughout. |
| 10 | Floors/caps "never bind" for improved. | They change ratios by ≤ 0.001 (e.g. 1.325 vs 1.324 at cap 8, m = 2), except where a floor forces uniform. | Wording only. |
| 11 | Cost ledger tokens and seconds were presented as per-method measurements. | They are **estimates from global per-response averages**. A prompt-specific recomputation shows allocations differ in token use by up to +4.6% (§9). | Ledger is now labelled an estimate. Prompt-specific numbers added. |
| 12 | Historical-reuse wording could be read as training. | Relabelled everywhere as **simulated cost amortisation at a frozen policy** (no parameter updates; §7). | Wording only. |

Nothing in the data pipeline was found to be incorrect: sampling policy, scores, pools, verifier, U-statistics
and evaluation all check out (§6). All raw results are unchanged. Only the summaries, uncertainty statements,
wording and figure labels changed.

---------------------------------------------------------------------------------------------------

## 1. Exact estimator formulas

**Notation.** For prompt q, a response y has reward r ∈ {0,1} and policy score s = S ∇θ log π_θ(y|q) ∈ R^D:

* S is the fixed CountSketch;
* θ = last block plus final norm;
* the log-probability is at T = 0.7, summed over response tokens including the sampled EOS.

Define

* p = E[r], d = E[r s] (the per-prompt gradient), Q = ‖s‖²;
* ψ = E[(r−p)² Q] − ‖d‖²;
* κ = p(1−p) E[Q] + ‖d‖².

The leave-one-out (LOO) group estimator with G responses has

    v(G) = E‖d̂_G − d‖² = ψ/G + κ/(G(G−1)),

and the batch loss is L(G) = N⁻² Σ_q v_q(G_q).

**Pilot statistics.** A pilot gives m responses (r_i, s_i). From them: k = Σ r_i, p̂ = k/m, Q_i = ‖s_i‖², and the
Gram matrix M_ij = ⟨s_i, s_j⟩.

### 1a. Original plug-in (`variance_estimators.plugin_coefficients`)

    ‖d̂‖²_plug = ‖(1/m) Σ_i r_i s_i‖² = (1/m²) Σ_{i,j} r_i r_j M_ij        (diagonal i = j INCLUDED)
    ψ̂_plug = (1/m) Σ_i (r_i − p̂)² Q_i − ‖d̂‖²_plug
    κ̂_plug = p̂(1−p̂) · (1/m) Σ_i Q_i + ‖d̂‖²_plug
    then clip ψ̂, κ̂ at 0.

**Approximations and biases.**

1. **The noisy squared-mean term.** With the diagonal included,
   E‖d̂‖²_plug = ‖d‖² + (E[rQ] − ‖d‖²)/m. The bias is ≈ p·E[Q|r=1]/m.
   * On GSM8K, ‖d‖² / (p(1−p)E Q) has median 0.017.
   * So at p = 0.8, m = 4 the bias is ≈ 0.2·E Q, while the true ‖d‖² ≈ 0.003·E Q: about 75× larger.
   * The term is subtracted from ψ̂ and added to κ̂. For an all-success pilot (p̂ = 1), ψ̂ = −‖d̂‖² is clipped to
     0 and κ̂ = ‖d̂‖² ≈ mean(Q)/m + cross terms. This is large exactly for the easiest prompts.
2. **p̂(1−p̂)** has expectation p(1−p)(m−1)/m. It is 0 for all-success or all-failure pilots, and 0 at m = 1 always.
3. All-failure pilot: everything is 0, so ψ̂ = κ̂ = 0 exactly (the midterm's zero-coefficient failure).
4. Clipping at 0 adds further upward/downward bias. The coefficient is used directly in the greedy rule; there
   is no prior.

### 1b. Unbiased U-statistics (reference/eval pools, n = 64; `unbiased_coefficients`)

Write Σ_{≠} for sums over distinct indices.

    p̂ = (1/n) Σ r_i                         E[rQ]^ = (1/n) Σ r_i Q_i   (= E[r²Q] because r is binary)
    ‖d‖²^ = Σ_{i≠j} r_i r_j M_ij / (n(n−1))              (diagonal REMOVED → unbiased)
    (p·E[rQ])^ = Σ_{i≠j} r_i r_j Q_j / (n(n−1))
    (p²·E[Q])^ = Σ_{i≠j≠k} r_i r_j Q_k / (n(n−1)(n−2))
    (p·E[Q])^ = Σ_{i≠j} r_i Q_j / (n(n−1))
    ψ̂ = E[rQ]^ − 2(p·E[rQ])^ + (p²·E[Q])^ − ‖d‖²^
    κ̂ = (p·E[Q])^ − (p²·E[Q])^ + ‖d‖²^

* Each product of expectations is estimated with distinct indices, so ψ̂ and κ̂ are **exactly unbiased** for
  binary rewards. For non-binary rewards E[rQ] would need to be replaced by E[r²Q]; the docstring's "general"
  claim holds only for binary r, which is the case here.
* They can be negative. Among the 96 eval prompts: reference pool 7 negative ψ and 11 negative κ; eval pool 8
  and 7. These come from near-deterministic prompts with tiny true coefficients.
* The **oracle clips them at 0**. The **evaluation never clips**: it uses the raw unbiased values, because
  L(G) is linear in (ψ, κ).

### 1c. Improved estimator (`improved_coefficients`; τ = 2, α = β = 1)

    p̃ = (k + α)/(m + α + β)                                   Laplace / Beta(1,1) posterior mean
    Q̄_q = (1/m) Σ_i Q_i ;  Q̄_batch = mean of Q over ALL pilot responses of the batch
    Q̃_q = (m Q̄_q + τ Q̄_batch)/(m + τ)                         (τ = ∞: Q̃_q = Q̄_batch, the "success-rate only" rule)
    ψ̃_q = κ̃_q = w̃_q = p̃(1−p̃) Q̃_q

**Approximations made explicit.**

1. **The noisy squared-mean term ‖d‖² is set to 0**, not estimated. This removes the dominant plug-in bias and
   its variance. It is justified empirically (median ‖d‖²/[p(1−p)EQ] = 0.017), and in ψ + κ it cancels anyway.
2. **Reward–energy independence:** E[(r−p)²Q] ≈ p(1−p)E[Q]. Measured: E[Q|success] / E[Q|failure] has median 0.89.
3. **Plug-in of the posterior mean:** p̃(1−p̃) is used rather than the posterior mean of p(1−p), which is smaller
   by the factor (m+2)/(m+3). The factor is common to all prompts with the same m, so it does not change the allocation.
4. **Shrinkage of score energy** toward the batch mean, with τ pseudo-responses (§2).
5. With ψ = κ = w, v(G) = w/G + w/(G(G−1)) = **w/(G−1)**. The marginal gain is Δ(G) = w/(G(G−1)). Allocation therefore
   depends only on the ratios of the w̃_q, and the greedy rule with fair tie-breaking is exactly optimal for these weights.

---------------------------------------------------------------------------------------------------

## 2. Why τ = 0 beats the dev-selected τ = 2

`results/audit/tau_grid_summary.csv`, `tau_star_by_batch.csv`, `tau_dispersion_m4.csv`; `fig9_tau_ablation`.

**Variance / uniform at the same fresh budget, mean of 6 eval batches (± batch SE):**

| τ | m = 1 | m = 2 | m = 3 | m = 4 | m = 5 | mean over m | dev batch (mean over m) |
|---|---|---|---|---|---|---|---|
| 0 | 0.952 ± 0.013 | 0.927 ± 0.014 | 0.912 ± 0.017 | 0.902 ± 0.020 | 0.895 ± 0.020 | 0.917 | 0.990 |
| 1 | 0.964 | 0.938 | 0.921 | 0.908 | 0.907 | 0.928 | 0.986 |
| **2 (selected)** | 0.976 ± 0.004 | 0.948 ± 0.008 | 0.928 ± 0.012 | 0.914 ± 0.014 | 0.916 ± 0.018 | 0.936 | 0.984 |
| 4 | 0.994 | 0.962 | 0.939 | 0.919 | 0.941 | 0.951 | 0.984 |
| 16 | 1.000 | 0.987 | 0.957 | 0.963 | 1.000 | 0.981 | 0.993 |
| ∞ (success only) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

**Paired τ = 0 − τ = 2 (same batches, same pilot draws):**

| m | mean diff | batch SE | batches where τ=0 better |
|---|---|---|---|
| 1 | −0.025 | 0.009 | 5/6 |
| 2 | −0.021 | 0.006 | 6/6 |
| 3 | −0.016 | 0.005 | 6/6 |
| 4 | −0.012 | 0.006 | 5/6 (CI [−0.028, +0.004], not significant) |
| 5 | −0.021 | 0.003 | 6/6 |

**Explanation**

1. **The dev batch cannot discriminate.** On the single 16-prompt dev batch every τ in 0–8 lies within
   0.984–0.990, a spread of 0.6%. That is far below the batch-to-batch SD of ≈ 3%. The original selection
   averaged over all (m, draw) rows, which weights m = 1 most because it has 40 draws per seed. That gave
   τ = 2 (0.988). Averaging per m instead gives τ = 4 by 0.0001. The dev selection was therefore close to a coin flip.
2. **Shrinkage is MSE-optimal for E‖s‖² but not for allocation.** From reference-pool moments, the
   James–Stein-optimal τ* = (within-prompt Var Q) / (between-prompt Var E Q) is 1.1–2.6 across the eval
   batches (dev: 2.0). So τ = 2 is about the right amount of shrinkage *for estimating each prompt's score
   energy*. Allocation, however, depends on the **dispersion** of the weights, not on their per-prompt MSE.
3. **The estimated weights are already far too flat.** At m = 4:

   | quantity | reference weights | τ = 0 | τ = 2 | τ = ∞ |
   |---|---|---|---|---|
   | CV of weights | 1.05 | 0.50 | 0.40 | 0.24 |
   | slope of log w_ref on log w̃ (1 = calibrated, > 1 = under-reacting) | — | 1.54 | 1.88 | 2.06 |
   | Spearman with reference | — | 0.642 | 0.639 | 0.511 |

   The Laplace prior already compresses p̃(1−p̃) toward 1/4. Shrinking Q̃ toward the batch mean compresses the
   second factor as well, so the allocation moves even less than the oracle would. Ranking quality is
   essentially unchanged (0.642 vs 0.639), because Q̃ is an increasing affine function of Q̄_q.
   The only effect of τ is less reaction, and when estimates under-react, less reaction costs variance.
4. **Conclusion.** τ = 2 remains the pre-registered primary method. τ = 0 is a post-hoc ablation that is
   1–2.5 points better, significantly at m ∈ {1, 2, 3, 5}. The lesson is that the remaining gap is
   **under-dispersion** of the estimated weights. An empirical-Bayes prior for p, with less pull to 1/2, or a
   calibrated sharpening exponent, is the natural next step. It should be selected on more than one dev batch.

---------------------------------------------------------------------------------------------------

## 3. Uncertainty decomposition (6 evaluation batches)

`results/audit/uncertainty_decomposition.csv`, `paired_comparisons.csv`.

Three nested sources of noise:

1. **Batch level (primary).** Each batch has its own 16 prompts, its own 40-response pilot pool and its own
   64-response eval pool. The 6 per-batch ratios are independent, so SD/√6 captures prompt-sampling, pilot and
   eval-pool noise together. 95% intervals use t₅ = 2.571.
2. **Pilot level, conditional on the batch.** Draws within one seed are disjoint chunks of the pilot pool and
   therefore independent. Seed 2027 re-partitions the **same 40 responses**, so only seed 2026's draws are used
   (10 draws per batch at m = 4).
3. **Eval-pool level, conditional on the allocations.** Jackknife over the 64 eval responses of each prompt,
   applied to the ratio of mean-over-draws L to uniform L. The responses are independent across prompts.

**m = 4, B = 64, ratio to uniform at the same budget:**

| method | mean | batch SE | 95% CI | batches < 1 | pilot SE (seed 2026) | pilot SE if seeds wrongly treated as independent | eval-pool SE | seed 2026 / 2027 means |
|---|---|---|---|---|---|---|---|---|
| improved (τ=2) | 0.914 | 0.014 | [0.878, 0.950] | 6/6 | 0.0042 | 0.0028 | 0.0036 | 0.912 / 0.915 |
| smoothed τ=0 | 0.902 | 0.020 | [0.850, 0.953] | 6/6 | 0.0036 | 0.0027 | 0.0046 | 0.898 / 0.905 |
| plug-in (orig.) | 1.044 | 0.061 | [0.887, 1.202] | 3/6 | 0.021 | 0.015 | 0.013 | 1.041 / 1.048 |
| threshold | 1.391 | 0.064 | [1.226, 1.557] | 0/6 | 0.036 | 0.023 | 0.019 | 1.387 / 1.396 |
| approx. oracle (integer) | 0.789 | 0.023 | [0.729, 0.848] | 6/6 | — | — | 0.019 | — |
| approx. oracle {2,4,8} | 0.827 | 0.032 | [0.744, 0.909] | 6/6 | — | — | 0.021 | — |
| success-rate only | 1.000 | 0 | — | — | 0 | 0 | 0 | identical |

* The batch-level SE is **3–5× larger** than the pilot SE previously reported. Batch heterogeneity, i.e. which
  prompts land in a batch, dominates.
* Treating the two seeds as independent understates the pilot SE by ≈ 1/√2, as expected.
* The two seeds' means agree to ≤ 0.007. They are a robustness check, **not** replicates.

**Paired comparisons (ratio difference, same batches, same pilots), m = 4 unless stated:**

| comparison | mean diff | 95% CI (batch) | batches favouring first | p (paired t, df 5) |
|---|---|---|---|---|
| improved − uniform | −0.086 | [−0.122, −0.050] | 6/6 | 0.002 |
| τ=0 − uniform | −0.098 | [−0.150, −0.047] | 6/6 | 0.004 |
| τ=0 − improved | −0.012 | [−0.028, +0.004] | 5/6 | 0.11 |
| improved − plug-in | −0.130 | [−0.272, +0.011] | 5/6 | 0.064 |
| improved − threshold | −0.478 | [−0.616, −0.339] | 6/6 | 0.0003 |
| plug-in − uniform | +0.044 | [−0.114, +0.202] | 3/6 | 0.50 |
| oracle − improved | −0.125 | [−0.151, −0.099] | 6/6 | 0.0001 |
| improved − uniform, m = 1 / 2 / 3 / 5 | −0.024 / −0.052 / −0.072 / −0.084 | all exclude 0 | 6/6 each | ≤ 0.005 |
| plug-in − uniform, m = 1 / 2 / 3 / 5 | +1.53 / +0.59 / +0.24 / −0.04 | m ≤ 3 exclude 0; m = 5 [−0.12, +0.05] | 0, 0, 0, 5 of 6 | — |

**With the pilot charged (C = 128, ratio to uniform with all 128 responses; 95% CI over batches):**

* Improved: 1.138 [1.128, 1.148] at m = 1, up to 3.168 at m = 5.
* τ = 0: 1.109 [1.072, 1.147] at m = 1.
* Approximate oracle: 0.971 [0.924, 1.017] at m = 1, which is **not significantly below 1**. At m = 0 (free
  information) it is 0.852 [0.804, 0.899].

No practical method beats uniform-C = 128 at any m.

---------------------------------------------------------------------------------------------------

## 4. Success-rate-only baseline

**Rule.** τ = ∞ gives w̃_q = p̃_q(1−p̃_q) · Q̄_batch. The common factor Q̄_batch cancels, so the allocation depends only
on k_q, through p̃ = (k+1)/(m+2).

**Closed-form condition.** Because ψ = κ, v(G) = w/(G−1) and Δ(G) = w/(G(G−1)).

* For a budget B = N·G₀, greedy (which is optimal) returns uniform G₀ iff no prompt gains more from a
  (G₀+1)-th response than another loses by dropping to G₀−1. Writing Δ for the gain,
  w_max·Δ(G₀) ≤ w_min·Δ(G₀−1), i.e.

      w_max / w_min ≤ Δ(G₀−1)/Δ(G₀) = G₀ / (G₀ − 2).

* The smoothed weights p̃(1−p̃) take only a few values, so their ratio is bounded:
  max ratio = [1/4 or nearest] / [(m+1)/(m+2)²].

| m | B_fresh | G₀ | distinct p̃(1−p̃) values | max weight ratio | threshold G₀/(G₀−2) | uniform? |
|---|---|---|---|---|---|---|
| 1 | 112 | 7 | 1 (2/9 for k = 0 or 1) | 1.00 | 1.40 | yes (all tied → fair ties → uniform) |
| 2 | 96 | 6 | 2 | 1.33 | 1.50 | yes |
| 3 | 80 | 5 | 2 | 1.50 | 1.67 | yes |
| 4 | 64 | 4 | 3 | 1.80 | 2.00 | yes |
| 5 | 48 | 3 | 3 | 2.00 | 3.00 | yes |

* **Empirically**, 100% of the 1,092 success-rate allocations in the main and pilot-cost grids are exactly
  uniform (480 / 240 / 156 / 120 / 96 for m = 1…5). This is **guaranteed by the integer structure of these
  budgets, whatever the data**. It is *not* evidence that success information is useless.

**Why it can go below 1 under reuse.** With H rounds, the per-round fresh budget is (128H − 16m)/H, e.g. 123–127 at H = 16.

1. The budget is no longer a multiple of 16, so the remainder responses go to the highest-weight prompts
   instead of random ones.
2. G₀ ≈ 7.7, so the threshold G₀/(G₀−2) ≈ 1.35 falls **below** the weight ratio for m ≥ 3 (1.5–2.0). Prompts with
   p̃ near 1/2 then get 9–10 responses and certain-looking prompts get 7.

At H = 16, success-rate counts range over 7–8 for m = 1–2, 7–9 for m = 3, 7–10 for m = 4 and 6–10 for m = 5.
Against the correct comparator, **uniform with the same per-round budgets** (exact expectation over the random
remainder placement; `history_with_amortised_uniform.csv`):

| H = 16 | success-rate vs uniform at same per-round budget | improved vs same | oracle vs same |
|---|---|---|---|
| m = 1 | 1.000 (all weights equal) | 0.972 | 0.849 |
| m = 2 | 0.996 | 0.946 | 0.845 |
| m = 3 | 0.968 | 0.926 | 0.844 |
| m = 4 | 0.952 | 0.908 | 0.841 |
| m = 5 | 0.941 | 0.894 | 0.839 |

**Conclusion.**

* Success-rate information does help when the budget allows a non-uniform integer allocation: 3–6% lower variance
  at per-round budgets near 128.
* Its ratio to uniform C = 128 (0.990–0.998 at H = 16, m = 3–5) is not significantly below 1. The CIs are
  [0.958, 1.022] at m = 5.
* The score-aware rule is better at every (H, m): about 4–5 points better against the same comparator.

---------------------------------------------------------------------------------------------------

## 5. Units and scaling of absolute variances

* **Units.** Squared Euclidean norm in the 16,384-dimensional CountSketch image of ∇θ log π for the last block.
  Rewards ∈ {0,1}, so the units are (nats per parameter-unit)², i.e. the units of ‖∇θ log π‖².
  * Per-response ‖s‖²: mean 3.09×10⁵, median 2.79×10⁵.
  * Mean ψ_q + κ_q over eval prompts: 6.76×10⁴.
  * L(uniform, B = 64) = N⁻² Σ_q (ψ_q/4 + κ_q/12) = **713.6**. This was reconstructed independently from the eval
    coefficients and matches both tables exactly.
* **The ×10³ discrepancy.** The main table printed `L/1e3` (0.714) under the header "L ×10³". That reads as
  "L multiplied by 10³" and is wrong. **There is no numerical error; it was a label bug.** The column now
  prints 713.6 with units in the header. fig1's right panel no longer rescales, and fig4's axes, which plot values divided by 10³, are now
  labelled "(thousands)".
* **Why the two tables still differ for some methods.** Example: improved 653.5 vs 657.9. The main table
  averages L over all 120 pilot allocations per batch. The direct-check table uses only the first pilot draw
  (seed 2026) per batch. For uniform and the oracle the two coincide exactly (713.6, 566.2).
* **Ratios** are unit-free. They are evaluated on the same eval pool for numerator and denominator (paired).
  The main ratio is a mean over batches of per-batch ratios.

**CountSketch (`llm_core.CountSketch`).**

* Construction: bucket h(j) is uniform on [0, 16384) and sign σ(j) ∈ {±1}. Both are drawn i.i.d. from
  `torch.Generator(seed 12345)` for the 46,799,360 parameters, fixed for all responses.
* Implementation: `index_add_` of σ⊙g into 16,384 bins. This is linear, so all inner products, the Gram
  matrices, d and the estimator identities transform exactly.
* Unbiasedness: E_S⟨Sx, Sy⟩ = ⟨x, y⟩.
* **Measured on all 18,816 responses**, ‖Ss‖² / ‖s‖²_exact has mean **0.99990**, SD **0.01102** (1%–99%: 0.974–1.026).
  The theoretical SD for dense vectors is √(2/D) = 0.01105. The sketch preserves norms as designed.
* One sketch is shared by all responses, so its distortion is a fixed random linear map. Ratios between methods
  are therefore not biased by it.

---------------------------------------------------------------------------------------------------

## 6. Audit of the data pipeline and statistics

| check | result |
|---|---|
| U-statistics: exact enumeration test (`tests/test_math.py::test_unbiased_coefficients_exact_expectation`) | pass |
| U-statistics: Monte Carlo (20,000 samples, n = 4 and 8, p ∈ {0.1, 0.5, 0.9}, reward-dependent score means and scales, D = 6; `ustat_monte_carlo.csv`) | U-stat means equal truth within 1–2 MC SE in all 12 cases, e.g. p = 0.9, n = 4: ψ −0.74 vs −0.74, κ 3.17 vs 3.18. Plug-in is badly biased: κ 5.86 vs 3.18 and ψ −4.03 vs −0.74 at n = 4. |
| U-statistic L vs direct disjoint-group variance (54 allocations) | ratio 1.000, range 0.987–1.013 |
| vs repeated vector estimates / MSE vs independent g_ref − Var(g_ref) | 1.013 / 1.010 |
| reference-pool vs eval-pool coefficients (96 prompts, independent pools) | Pearson 0.95 for w = ψ+κ (ψ 0.94, κ 0.95); paired t p = 0.25 (no systematic shift) |
| pools | 168 responses per prompt from **one** `generate` call (one recorded seed). Pools fixed by index before generation: pilot 0–39, reference 40–103, eval 104–167. Verified disjoint and complete for all 112 prompts. |
| pool use in code | pilot pool → allocation only. Reference pool → oracle coefficients and g_ref only. Eval pool → evaluation only. No pilot response enters any fresh estimate. Pilot draws are disjoint chunks within a seed. |
| duplicate sequences | 9 within-pool and 25 cross-pool exact duplicate token sequences out of 18,816. These are short deterministic answers that i.i.d. sampling at T = 0.7 legitimately reproduces; they are not copies. |
| prompts | 112 unique GSM8K indices; dev ∩ eval = ∅; selection by seeded permutation, no outcome filtering |
| sampling config stored in every shard | exactly one config: T = 0.7, top-k 0, top-p 1.0, repetition penalty 1.0, max 512, do_sample |
| sampling vs scoring policy (smoke test) | max per-token |log π_gen − log π_teacher-forced| = 8×10⁻⁵; no −∞ entries in the processed sampling distribution |
| **E[s] = 0 test** (a score is mean-zero only if it is the gradient of the policy that actually sampled y; hidden top-k/top-p would break this). Unbiased ‖E s‖² from all 168 responses per prompt. | 112 prompts: mean ‖E s‖²/E‖s‖² = −1.2×10⁻⁵, median |·| = 6.7×10⁻⁴. 5.4% of prompts have |z| > 2 (5% expected). Combined z = 0.16. **Consistent with the sampling policy.** |
| EOS / truncation | every non-truncated response ends in a sampled EOS (151645/151643) that is included in the score; every truncated response has exactly 512 tokens and no EOS. Score token counts match the saved token ids. |
| LOO estimator | `loo_direct` equals the notebook formula (test). Unbiasedness on real data: ‖ĝ_eval(64) − g_ref(64)‖² matches its expectation in all 6 batches (83.6 vs 90.2, 63.6 vs 60.6, 78.1 vs 87.2, 73.3 vs 78.9, 43.2 vs 42.4, 45.8 vs 44.4). |
| allocation solver | greedy equals the notebook's `allocate_integer` and brute force (tests); budget, floor and cap asserted on every allocation |
| verifier | 14-case self-check plus the truncation rule; 73 rewards changed by the rule (documented in `verifier_inspection.md`); rewards re-verified from text at every analysis load |
| tests | 13/13 pass |

---------------------------------------------------------------------------------------------------

## 7. What is a real LLM measurement and what is computed offline

| category | items |
|---|---|
| **Measured on the LLM (GPU)** | 18,816 sampled responses and their token counts, rewards (verifier), per-response policy-score sketches and exact ‖s‖², and per-response generation and backward-pass timings |
| **Offline evaluation (CPU, from cached measurements)** | all allocations (every method chooses counts from cached pilot responses); held-out variance of each allocation, from eval-pool U-statistics plus direct disjoint-group checks; the approximate oracle; the pilot-cost curves (charging is arithmetic on the budget, and the variance of the reduced fresh budget is evaluated on the held-out pool); floor/cap and τ ablations |
| **Simulated amortisation (offline)** | historical reuse. One cached pilot's weights are reused to allocate H successive per-round budgets, and every round is evaluated on the same held-out eval-pool coefficients at the **same frozen policy**. No parameter update, RL step or new checkpoint is involved. The experiment shows how a pilot's *cost* amortises when the policy does not change. It shows **nothing** about staleness under training. |
| **Estimated (ledger)** | per-round tokens and GPU-seconds of each method, from per-response averages (§9) |

---------------------------------------------------------------------------------------------------

## 8. Claim review (FINAL_RESULTS.md, pre-audit → corrected)

| pre-audit claim | status | corrected statement |
|---|---|---|
| Improved 0.914 ± 0.003 | SE too small | 0.914 ± 0.014 (batch SE), 95% CI [0.878, 0.950], 6/6 batches |
| "Improved is the only practical rule that beats uniform at every pilot size" | overstated | Improved **and its unshrunk τ = 0 ablation** beat uniform at every m (6/6 batches each). The plug-in is below 1 at m = 5 (0.961, not significant). |
| Original plug-in "4% worse than uniform" at m = 4 | not significant | 1.044, CI [0.887, 1.202], 3/6 batches; significantly worse for m ≤ 3 |
| "Capturing ≈ 40% of the oracle's gain" | fine as a point estimate | (1 − 0.914)/(1 − 0.789) = 41% of the *approximate-oracle* benchmark |
| Approx. oracle "upper bound", "oracle bound 12–14%" | wrong word | benchmark (estimated coefficients, out of sample); not a bound |
| "Even the oracle only breaks even at m = 1 (0.971)" | not significant | 0.971, CI [0.924, 1.017] |
| Reuse "breaks even at H ≈ 4–8" | partly | point estimates < 1 from H = 8; CIs exclude 1 only at H = 16 (0.982 [0.971, 0.993] at m = 1 to 0.940 [0.891, 0.989] at m = 5) |
| "R² = 0.995 for p(1−p)·E‖s‖²" | near-tautological | out of sample R² 0.90 vs 0.79 for p(1−p) alone |
| "Prompts with equal p differ up to 3×" | single-pool max | ordering confirmed in 70.5% of 146 pairs on an independent pool; median eval ratio 1.46 |
| "Smoothed success-rate rule reproduces uniform exactly" | conditionally true | exactly uniform at the main-grid budgets by the integer condition (§4); non-uniform and helpful under reuse |
| "Floors and caps never bind for improved" | slightly wrong | effects ≤ 0.001 |
| Ledger "measured per-response averages" for each method | ambiguous | estimated from global averages; prompt-specific estimate differs by ≤ 4.6% (§9) |
| Historical reuse "at a stationary policy" | correct, wording strengthened | "simulated amortisation at a frozen policy, not RL updates" |

---------------------------------------------------------------------------------------------------

## 9. Computational cost ledger

* **What was measured.** Total responses (18,816), tokens (5,269,597), backward passes (18,816), and GPU time
  (generation 8,547 s; scoring 2,749 s), summed from per-response records.
  * Generation time per response is **amortised**: the time of a 168-response `generate` call divided by 168.
  * Backward time is measured per response.
* **Global-average ledger** (`results/tables/llm-main-v1_cost_per_round.csv`). Per-round tokens and seconds for each
  method are computed as (#responses × mean tokens per response, 274.8) and (#responses × 0.444 s +
  #backward passes × 0.143 s), using eval-prompt averages.
  * These are **estimates, not per-allocation measurements**: no allocation was generated as its own batch.
  * They ignore which prompts receive the responses.
* **Prompt-specific estimate** (audit; `results/audit/cost_prompt_specific_m4.csv`). Each prompt's own mean token
  count and timings, weighted by the mean allocation (m = 4, B = 64):

| method | fresh tokens / round, prompt-specific | global-average estimate | GPU-s / round, prompt-specific | global-average estimate |
|---|---|---|---|---|
| uniform B = 64 | 17,585 | 17,585 | 37.6 | 37.6 |
| threshold (+ 64 pilot) | 18,063 (+2.7%) | 17,585 | 67.3 | 66.0 |
| improved (+ 64 pilot, + 64 pilot bwd) | 17,843 (+1.5%) | 17,585 | 75.8 | 75.2 |
| τ = 0 | 17,916 (+1.9%) | 17,585 | 76.0 | 75.2 |
| approx. oracle (no pilot counted) | 18,393 (+4.6%) | 17,585 | 39.6 | 37.6 |

* Allocations that move responses toward mid-difficulty prompts generate somewhat longer responses. A fully
  token-budgeted comparison would charge them 1.5–4.6% more.
* This does not change any conclusion: the variance differences are 9–21%. It is listed as a limitation.
* The oracle's 128 reference/eval responses per prompt are an offline evaluation cost and appear in no
  per-round cost.

---------------------------------------------------------------------------------------------------

## 10. Remaining limitations

1. **Subspace.** Variances are of the sketched last-block gradient (46.8 M of 1.54 B parameters), not the full model.
2. **One model, one dataset, one frozen checkpoint.** Nothing is claimed about reuse under policy updates.
3. **6 evaluation batches.** 95% intervals use df = 5. They are wide for small effects such as τ = 0 vs τ = 2 at m = 4 and plug-in vs uniform.
4. **Single dev batch.** τ selection was effectively uninformative. A larger dev set should be used for future tuning.
5. **Approximate oracle.** Coefficients are estimated from 64 responses, so the oracle is a benchmark, not a bound.
6. **Ledger.** Per-round costs are estimates from per-response averages of an offline HF fp32 pipeline.
7. **Noise-dominated regime.** ‖g_batch‖² ≈ 25–47 is comparable to the variance of a 64-response-per-prompt
   estimate. Variance, not direction error, is the metric.

---------------------------------------------------------------------------------------------------

## 11. Verified numbers for the presentation

All on 96 GSM8K prompts (6 batches × 16), Qwen2.5-1.5B-Instruct, sketched last-block gradient. Ratios are
held-out variance relative to uniform. "95% CI" means a t-interval over the 6 batches.

| quantity | value |
|---|---|
| Approx. oracle (benchmark), B = 64 | **0.789**, CI [0.729, 0.848] (−21%) |
| Improved (τ = 2, dev-selected), B = 64, m = 4 | **0.914**, CI [0.878, 0.950], 6/6 batches |
| Smoothed τ = 0 (ablation), B = 64, m = 4 | 0.902, CI [0.850, 0.953], 6/6 batches |
| Improved, m = 1 / 2 / 3 / 5 (same fresh B) | 0.976 / 0.948 / 0.928 / 0.916 (all CIs < 1) |
| Original plug-in, m = 1 / 4 / 5 | 2.53 / 1.04 (n.s.) / 0.96 (n.s.) |
| Threshold (midterm), m = 4 | 1.39, CI [1.23, 1.56] |
| Pilot charged, C = 128, best practical (improved, m = 1) | 1.138, CI [1.128, 1.148]: no practical method beats uniform |
| Approx. oracle, pilot cost of m = 1 | 0.971, CI [0.924, 1.017] (n.s.) |
| Simulated reuse H = 16 (frozen policy), improved | 0.982 (m = 1) … 0.940 (m = 5); all CIs < 1 |
| Simulated reuse H = 8, improved | 0.981–0.990; CIs include 1 |
| Variance-coefficient prediction, out of sample | R² 0.79 for p(1−p) vs 0.90 for p(1−p)·E‖s‖² |
| Same-p heterogeneity, out of sample | 70.5% ordering agreement; median ratio 1.46 |
| Validation | U-stat vs direct variance 1.000 (0.987–1.013); E[s] = 0 test passes (combined z = 0.16); sketch norm ratio 0.9999 ± 0.011 |
