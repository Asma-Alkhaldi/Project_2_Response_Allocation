# Final results — adaptive response allocation for LLM policy-gradient estimation

> **Note on paths (added for the GitHub release).** This document was written in the original working folder and its
> content is unchanged apart from removing one absolute local path. Path mapping to this repository:
> `scripts/`, `configs/`, `tests/` → `adaptive_allocation/…`; `results/<x>` → `results/adaptive/<x>`;
> `results/figures/` → `figures/adaptive/`; `cache/` → `adaptive_allocation/cache/` (not in git); `logs/` → `results/adaptive/logs/`
> (only a subset of logs is included). For current commands see the repository [README](../../README.md).

**Asma Alkhaldi** (adaptive / unequal allocation, pilot estimator, pilot cost, historical reuse, floors & caps).
Joint project with Lakshanya Ananda Murugan (static (N, G) allocation). Generated 2026-12-02.

All LLM numbers are **measured** on real Qwen2.5-1.5B-Instruct responses to GSM8K problems
(6 evaluation batches × 16 prompts + 1 development batch; 18,816 responses, each with a
policy-score backward pass). Synthetic numbers are labelled *synthetic*. Revised after the final audit (`FINAL_AUDIT.md`): ± values are now
batch-level SEs over the 6 evaluation batches, and 95 % CIs are t-intervals with df = 5. "Variance" always means the
trace variance of the sketched **last-transformer-block** gradient estimate (not the full-model gradient).

---------------------------------------------------------------------------------------------------

## Executive summary

**Setup.** 96 GSM8K evaluation prompts in 6 independent batches of N = 16. Each batch has its own prompts, its own
pilot pool and its own 64-response held-out evaluation pool. Variance is that of the sketched last-transformer-block
gradient of Qwen2.5-1.5B-Instruct.

**Unequal counts can reduce policy-gradient variance relative to uniform counts at the same fresh budget.**

* **Approximate oracle (a benchmark, not a bound).** Coefficients come from an independent 64-response reference
  pool. At B = 64 it reaches **0.789** (95 % CI [0.729, 0.848]), i.e. −21 %.
* **Midterm rules do not realise this.**
  * The threshold rule is 39 % worse than uniform (1.391, CI [1.23, 1.56]).
  * The original plug-in is 2.5× worse at m = 1. At m = 4 it is indistinguishable from uniform
    (1.044, CI [0.89, 1.20]).
* **Smoothed, score-aware estimators beat uniform** at every pilot size, in 6/6 batches each:
  * **dev-selected improved estimator** (Laplace-smoothed success rate, batch-shrunk score energy with τ = 2,
    fair tie-breaking): **0.914** at m = 4 (CI [0.878, 0.950]), ≈ 41 % of the oracle benchmark's gain;
  * **unshrunk τ = 0 ablation**: 0.902, slightly better in post-hoc evaluation (§ Main results, FINAL_AUDIT §2).

**Charging the pilot and reusing it.**

* **Pilot charged, fresh pilot every round** (same total C = 128): no practical method beats uniform. The best is
  τ = 0 / improved at m = 1, 1.109 / 1.138.
  * Both beat uniform at the same reduced budget (1.166).
  * Even the oracle benchmark is only 0.971 at m = 1 (CI includes 1).
* **Simulated reuse of one pilot for H rounds at the frozen policy** (offline cost amortisation, not RL training):
  * the improved method's point estimates cross 1 between H = 4 and 8;
  * at H = 16 it gives a significant 1.8–6.0 % reduction (0.982 at m = 1 to 0.940 at m = 5; all CIs below 1).

**Success probability alone is a weaker signal than success plus score energy.**

* Out of sample, p(1−p) explains R² = 0.79 of the variance coefficients and p(1−p)·E‖s‖² explains 0.90.
* Score energy varies 3.8× across prompts and is anti-correlated with success (r = −0.67).
* A smoothed success-rate-only rule returns exactly uniform counts at the main-grid budgets. This is an integer
  effect, proved in FINAL_AUDIT §4. It gives only 3–6 % reductions at the near-128 per-round budgets of the reuse
  experiment.

---------------------------------------------------------------------------------------------------

## What is measured and what is computed offline

| category | items |
|---|---|
| **Measured on the LLM (GPU)** | 18,816 sampled responses; token counts; verifier rewards; per-response policy-score sketches; exact ‖s‖²; per-response generation and backward-pass timings |
| **Offline evaluation (CPU, cached measurements)** | every allocation (counts chosen from cached pilot responses); held-out variance of each allocation (eval-pool U-statistics, checked by direct disjoint-group variance); approximate oracle; pilot-cost charging; floor/cap and τ ablations |
| **Simulated amortisation** | historical reuse: one pilot's weights allocate H successive per-round budgets, all evaluated at the **same frozen policy**. There are no parameter updates and no RL steps. |
| **Estimated** | per-round tokens and GPU-seconds of each method (from per-response averages; see *Computational cost*) |

**Uncertainty.** "±" is the batch-level SE: SD of the 6 per-batch values divided by √6. It includes prompt, pilot and
eval-pool noise. Conditional components are reported in `FINAL_AUDIT.md` §3:

* the pilot-level SE uses seed-2026 draws only, since seed 2027 re-partitions the same pilot responses and is not
  an independent run;
* the eval-pool SE is a jackknife.

## Estimators (exact formulas: FINAL_AUDIT §1)

* **Original plug-in.** Uses p̂ = k/m and ‖d̂‖² = ‖(1/m)Σ r_i s_i‖² with the diagonal included.
  * This term is biased upward by (E[rQ]−‖d‖²)/m, about 75× the true ‖d‖² at m = 4.
  * Then ψ̂ = mean((r−p̂)²Q) − ‖d̂‖² and κ̂ = p̂(1−p̂)·mean(Q) + ‖d̂‖², both clipped at 0.
* **Improved.** p̃ = (k+1)/(m+2); Q̃ = (m·mean(Q) + τ·Q̄_batch)/(m+τ); ψ̃ = κ̃ = p̃(1−p̃)·Q̃.
  * The noisy squared mean-gradient term is set to 0 rather than estimated (median ‖d‖²/[p(1−p)EQ] = 0.017).
  * The rule assumes E[(r−p)²Q] ≈ p(1−p)E[Q].
  * Then v(G) = w/(G−1): only weight ratios matter.
* **Reference and evaluation coefficients.** Exactly unbiased U-statistics with all diagonal terms removed. The
  oracle clips them at 0; the evaluation does not.

---------------------------------------------------------------------------------------------------

## Work completed since the midterm

**Reused from the original notebook (unmodified; executed from the .ipynb by `scripts/notebook_core.py`):**
the finite model (`binary_moments`, `loo_from_counts`, `within_variance`), the direct LOO / pair-kernel
estimators, all exact enumeration checks (15 sequence checks + 12 binomial checks re-run on every load),
the greedy integer allocator `allocate_integer`, the restricted-count DP `allocate_restricted`,
`threshold_allocation`, `restricted_oracle`, `conditional_loss`, and the fixed-batch and pilot-cost cells
(re-executed for Experiment 1; they reproduce midterm Table 3, e.g. threshold 1.43 / 1.81 / 3.93 and plug-in
7.12 at scale 1, m = 1–3).

**Improved:**
1. Pilot estimator: Laplace-smoothed success probability p̃ = (k+1)/(m+2) (no zero coefficients after
   all-failure or all-success pilots), plus — for LLMs — shrinkage of the per-prompt score energy
   E‖s‖² toward the batch-pooled pilot mean, τ selected on development prompts only.
2. Tie-breaking: greedy allocation now breaks (numerical) ties by the smaller current count, then by a seeded
   random draw (the notebook used slot order).
3. Floors and caps are parameters (floor ∈ {2,3,4}, cap ∈ {8,16,32}); infeasible configurations are reported.

**Newly implemented:**
* Real-LLM pipeline (`scripts/llm_core.py`, `generate_responses.py`): reproducible prompt selection, chat
  template, **clean sampling policy** (the checkpoint's `generation_config.json` silently sets top-k = 20,
  top-p = 0.8, repetition penalty 1.1 — all explicitly disabled), resumable per-prompt shards on 2 GPUs.
* GSM8K verifier with extraction audit and a truncation rule (`verify_rewards.py`).
* Policy-score extraction: exact per-response gradient of the temperature-0.7 sequence log-probability
  (response tokens only, sampled EOS included) w.r.t. the last transformer block + final norm (46.8 M
  parameters), compressed by a fixed CountSketch to 16,384 dimensions; one backward pass per response.
* General (non-Bernoulli) **unbiased U-statistic estimators** of ψ_q and κ_q (proved unbiased by exact
  enumeration in `tests/test_math.py`), used for the approximate oracle and the held-out evaluation.
* Held-out evaluation of any allocation, three ways (U-statistic L; direct variance over disjoint fresh groups;
  repeated vector-valued ĝ_t and MSE vs an independent reference gradient), with jackknife SEs.
* Experiments 2–5 on the LLM, an estimator-quality diagnostic, cost ledger, figures, 13 automated tests.
* Final scientific audit (`FINAL_AUDIT.md`, `scripts/audit.py`): batch-level uncertainty, τ ablation, success-rate
  analysis, units, sketch, pool and sampling-policy checks; all corrections are listed there (§0).

**Experiments completed:** Exp 1 (synthetic, improved estimator), Exp 2 (real-LLM allocation comparison),
Exp 3 (pilot cost), Exp 4 (historical reuse, stationary policy), Exp 5 (floor/cap ablation), prompt-level
heterogeneity analysis, computational cost accounting. Not done: changing-checkpoint reuse (no compatible
checkpoints available and training is out of scope).

---------------------------------------------------------------------------------------------------

## Experimental setup

| item | value |
|---|---|
| Model | `Qwen2.5-1.5B-Instruct`, frozen, fp32 weights (same precision for sampling and gradients), SDPA, TF32 off, eval mode |
| Dataset | GSM8K `main/train` (problems play the role of RL training prompts) |
| Prompt selection | `numpy.random.default_rng(2026).permutation(7473)`; ranks 0–15 = **dev** (tuning only); ranks 16–111 = **6 eval batches** of N = 16 (no filtering on outcomes). IDs `gsm8k-train-<index>` in `results/tables/llm-main-v1_per_prompt.csv` |
| Prompt format | Qwen chat template; system: "Please reason step by step, and put your final answer within \boxed{}." |
| Sampling | T = 0.7, top-p = 1, top-k off, repetition penalty 1.0, ≤ 512 new tokens; torch seed `2026·1000003 + 1009·idx + chunk` |
| Response pools (per prompt, i.i.d., fixed by index before generation) | pilot 40 (idx 0–39), reference 64 (40–103), evaluation 64 (104–167) |
| Verifier | last `\boxed{}` → "answer is" phrase → last number; numeric normalisation; truncated responses only credited via a completed `\boxed{}`. Reward ∈ {0,1} |
| Gradient space | ∇θ log π(y\|q) for θ = `model.layers.27.*` ∪ `model.norm.weight` (46,799,360 params), mapped by a fixed CountSketch S ∈ R^{16384×46.8M} (seed 12345). S is linear and fixed, so the estimator identities hold exactly for S s; E_S‖Sx‖² = ‖x‖² (measured ratio over all 18,816 responses 0.9999 ± 0.011, theory √(2/D) = 0.011) |
| Estimator | LOO advantages, no std normalisation, equal prompt weights (eq. 2, 7) |
| Batch / budgets | N = 16, fresh B = 64 (main), total C = 128 (pilot cost), pilot m ∈ {1,…,5}, floor 2, cap 16 |
| Pilot draws | disjoint chunks of the 40-response pilot pool → 40, 20, 13, 10, 8 **independent** pilots per prompt for m = 1…5; two analysis seeds (2026, 2027) give two different partitions of the same pool (not independent of each other) |
| Approximate oracle | greedy / DP on clipped U-statistic ψ, κ from the 64-response reference pool |
| Evaluation | U-statistic ψ, κ from the **held-out** 64-response evaluation pool (unbiased for L(G) of any allocation chosen without it); checked against direct disjoint-group variance and repeated vector estimates |
| Hardware | 10× RTX A5000 24 GB shared server; **used only GPU 2 and GPU 0** (the only idle ones); one worker per GPU; other users' jobs untouched |

Smoke test (GPU 2, `results/smoke/smoke_report.json`): max per-token |log π_generate − log π_teacher-forced|
= 8×10⁻⁵, no −∞ entries in the processed sampling distribution (no hidden truncation), score reproducibility
2.7×10⁻⁵ max abs, all scores finite, parameters bit-identical after scoring.

---------------------------------------------------------------------------------------------------

## Main results (Experiment 2: fixed batches, fresh B = 64, pilot m = 4)

| Method | Var/uniform (same B=64) ± batch SE | per batch (0–5) | Var/uniform C=128 (pilot charged) | held-out L (sketch-norm² units, mean over batches) |
|---|---|---|---|---|
| Uniform | 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 2.317 | 713.6 |
| Threshold {2,4,8} (midterm) | 1.391 ± 0.064 | 1.363 / 1.546 / 1.553 / 1.387 / 1.379 / 1.120 | 3.224 | 1005.6 |
| Success-rate only (smoothed p) | 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 2.317 | 713.6 |
| Plug-in (original, slot-order ties) | 1.044 ± 0.061 | 1.046 / 1.058 / 1.328 / 0.966 / 0.910 / 0.956 | 2.419 | 762.1 |
| Plug-in + fair ties | 1.044 ± 0.061 | 1.046 / 1.058 / 1.328 / 0.966 / 0.910 / 0.956 | 2.419 | 762.1 |
| Smoothed, no score shrinkage (τ=0) | 0.902 ± 0.020 | 0.926 / 0.944 / 0.933 / 0.849 / 0.927 / 0.830 | 2.089 | 645.3 |
| **Improved** (smoothed + shrunk τ=2 + fair ties) | 0.914 ± 0.014 | 0.929 / 0.947 / 0.940 / 0.874 / 0.924 / 0.867 | 2.117 | 653.5 |
| Approx. oracle, {2,4,8} | 0.827 ± 0.032 | 0.903 / 0.883 / 0.874 / 0.727 / 0.844 / 0.729 | 1.915 | 594.7 |
| Approx. oracle, integers 2..16 | 0.789 ± 0.023 | 0.831 / 0.833 / 0.837 / 0.713 / 0.794 / 0.724 | 1.827 | 566.2 |

Direct checks on the held-out eval pool (practical methods: first pilot draw, seed 2026), averaged over batches:

| Method | U-stat L | direct disjoint-group var | vector trace var (T reps) | MSE vs g_ref − Var(g_ref) | ratio vs uniform ± jackknife SE |
|---|---|---|---|---|---|
| Uniform | 713.6 | 714.4 | 720.1 (T=16–16) | 716.9 | 1.000 ± 0.000 |
| Threshold {2,4,8} (midterm) | 1045.3 | 1046.9 | 1085.7 (T=8–8) | 1083.8 | 1.466 ± 0.032 |
| Success-rate only (smoothed p) | 713.6 | 714.4 | 720.1 (T=16–16) | 716.9 | 1.000 ± 0.000 |
| Plug-in (original, slot-order ties) | 830.1 | 830.0 | 839.3 (T=10–12) | 837.2 | 1.125 ± 0.018 |
| Plug-in + fair ties | 830.1 | 830.0 | 839.3 (T=10–12) | 837.2 | 1.125 ± 0.018 |
| Smoothed, no score shrinkage (τ=0) | 643.9 | 642.2 | 648.1 (T=10–12) | 645.3 | 0.897 ± 0.007 |
| **Improved** (smoothed + shrunk τ=2 + fair ties) | 657.9 | 658.0 | 662.0 (T=10–12) | 659.2 | 0.915 ± 0.005 |
| Approx. oracle, {2,4,8} | 594.7 | 597.8 | 598.5 (T=8–8) | 595.0 | 0.827 ± 0.021 |
| Approx. oracle, integers 2..16 | 566.2 | 566.9 | 574.6 (T=6–10) | 570.9 | 0.789 ± 0.019 |

*Rows 1–7 average over 10 independent m = 4 pilot draws × 2 partition seeds per batch (the seeds re-partition the
same pilot pool). "per batch" lists the 6 per-batch means. ± = batch-level SE (df = 5).*

*"held-out L" is the eval-pool U-statistic variance in squared sketch-norm units. It is averaged over all pilot
allocations, so it differs slightly from the first-draw values in the second table. The pre-audit table's
"L ×10³ = 0.714" was the same 713.6 divided by 10³ under a misleading header.*

*The second table evaluates one allocation per batch in three independent ways. They agree to within 0.2 % (direct
disjoint groups, ratio 1.000, range 0.987–1.013), 1.3 % (vector-valued repeated estimates) and 1.0 % (MSE vs an
independent reference gradient minus its variance). Its ± is the eval-pool jackknife SE only.*

* **Potential gain exists.** Approximate oracle 0.789 (CI [0.729, 0.848]); restricted {2,4,8} oracle 0.827. These are
  benchmarks: their coefficients are 64-response estimates evaluated out of sample.
* **Threshold rule (midterm) is harmful.** 1.391, worse than uniform in 6/6 batches, p = 0.002. It gives 2 responses
  to the hardest prompts and up to 8 to mid-range ones, but real coefficients are much flatter in p.
* **Original plug-in is unreliable.** Significantly worse than uniform for m ≤ 3 (2.53 at m = 1, 1.59 at m = 2, 1.24
  at m = 3). Indistinguishable from uniform at m = 4 (1.044, CI [0.89, 1.20], 3/6 batches below 1) and at m = 5
  (0.961, CI [0.88, 1.05], 5/6). Fair tie-breaking changes nothing: real scores give no exact ties.
* **Smoothed estimators beat uniform at every pilot size, in 6/6 batches.**
  * Improved (τ = 2): 0.976 / 0.948 / 0.928 / 0.914 / 0.916 for m = 1…5, all CIs below 1.
  * Unshrunk τ = 0 ablation: 0.952 / 0.927 / 0.912 / 0.902 / 0.895.
  * The improved estimator beats the threshold rule at every m and the plug-in at m ≤ 3. Against the plug-in at
    m = 4 the difference is −0.13, p = 0.06.
* **Score-energy shrinkage did not help on evaluation.** τ = 0 beats τ = 2 by 1.2–2.5 points, significantly at
  m = 1, 2, 3, 5 (m = 4: CI [−0.028, +0.004]).
  * τ = 2 was selected on a single dev batch where all τ ∈ [0, 8] were within 0.6 % of each other. The selection
    was effectively uninformative.
  * Shrinkage further flattens weights that are already too flat: estimated weight CV 0.40 (τ = 2) vs 0.50 (τ = 0)
    vs 1.05 (reference).
  * τ = 2 stays the pre-registered primary method; τ = 0 is reported as an ablation (`fig9_tau_ablation`,
    FINAL_AUDIT §2).
* **Prediction agrees with measurement.** Allocations scored with the *reference* coefficients agree with the
  held-out ranking: Spearman 0.94 over 123 allocations per batch (0.77 in batch 5).
* **Unbiasedness check.** ‖ĝ_eval(64) − g_ref(64)‖² matches its expectation under unbiasedness in all 6 batches.

---------------------------------------------------------------------------------------------------

## Pilot cost analysis (Experiment 3: C = 128 = 16 m + B_fresh)

Pilot cost (C = 128 total; ratio to uniform with all 128 responses, no pilot. ± = batch-level SE over the 6 evaluation batches, all methods):

| m | B_fresh | Uniform (reduced B) | Threshold {2,4,8} (midterm) | Success-rate only (smoothed p) | Plug-in (original, slot-order ties) | Smoothed, no score shrinkage (τ=0) | Improved (smoothed + shrunk τ=2 + fair ties) | Approx. oracle, integers 2..16 | Approx. oracle, {2,4,8} |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 128 | 1.000 | — | — | — | — | — | 0.852 ± 0.019 | 1.000 |
| 1 | 112 | 1.166 ± 0.000 | 1.326 ± 0.039 | 1.166 ± 0.000 | 2.950 ± 0.231 | 1.109 ± 0.015 | 1.138 ± 0.004 | 0.971 ± 0.018 | 1.068 ± 0.009 |
| 2 | 96 | 1.397 ± 0.001 | 1.527 ± 0.031 | 1.397 ± 0.001 | 2.222 ± 0.196 | 1.295 ± 0.019 | 1.324 ± 0.011 | 1.136 ± 0.023 | 1.222 ± 0.028 |
| 3 | 80 | 1.743 ± 0.002 | 1.957 ± 0.119 | 1.743 ± 0.002 | 2.159 ± 0.154 | 1.590 ± 0.028 | 1.617 ± 0.019 | 1.397 ± 0.038 | 1.485 ± 0.029 |
| 4 | 64 | 2.317 ± 0.003 | 3.224 ± 0.149 | 2.317 ± 0.003 | 2.419 ± 0.142 | 2.089 ± 0.044 | 2.117 ± 0.031 | 1.827 ± 0.052 | 1.915 ± 0.073 |
| 5 | 48 | 3.460 ± 0.009 | 3.911 ± 0.113 | 3.460 ± 0.009 | 3.324 ± 0.114 | 3.096 ± 0.065 | 3.168 ± 0.059 | 2.770 ± 0.097 | 2.942 ± 0.125 |

Same pilot sizes, ratio to uniform at the SAME reduced fresh budget (isolates allocation quality from pilot cost):

| m | Threshold {2,4,8} (midterm) | Success-rate only (smoothed p) | Plug-in (original, slot-order ties) | Smoothed, no score shrinkage (τ=0) | Improved (smoothed + shrunk τ=2 + fair ties) | Approx. oracle, integers 2..16 | Approx. oracle, {2,4,8} |
|---|---|---|---|---|---|---|---|
| 1 | 1.138 | 1.000 | 2.531 | 0.952 | 0.976 | 0.833 | 0.916 |
| 2 | 1.093 | 1.000 | 1.591 | 0.927 | 0.948 | 0.814 | 0.875 |
| 3 | 1.123 | 1.000 | 1.238 | 0.912 | 0.928 | 0.802 | 0.852 |
| 4 | 1.391 | 1.000 | 1.044 | 0.902 | 0.914 | 0.789 | 0.827 |
| 5 | 1.131 | 1.000 | 0.961 | 0.895 | 0.916 | 0.801 | 0.850 |

* **Before charging the pilot** (second table), the smoothed rules beat uniform at every m. Threshold never does.
  The plug-in does only at m = 5 (n.s.).
* **After charging the pilot** (first table), every practical method is above 1 at every m.
  * The smoothed rules are the best practical methods and beat *uniform at the same reduced budget*: at m = 1,
    improved 1.138 and τ = 0 1.109 vs 1.166; at m = 4, 2.117 / 2.089 vs 2.317.
  * Allocation recovers part, but never all, of the pilot cost.
* **No break-even pilot size for practical methods.** The approximate-oracle benchmark (free coefficient
  information) is 0.971 at m = 1, CI [0.924, 1.017], not significantly below 1, and 1.136 at m = 2.
  * The real LLM batch has less exploitable heterogeneity than the synthetic scale-4/8 settings: the oracle
    benchmark gain at C = 128 is 15 % (0.852, CI [0.80, 0.90]) versus 46–59 % synthetic.
* **The pilot cost grows super-linearly in m** because v(G) is convex. Losing 16 m fresh responses costs 17 %, 40 %,
  74 %, 132 % and 246 % of variance for m = 1…5, while the best allocation gain is ≈ 20 %.
* **Equal response counts are not equal compute.** Reward-only methods (threshold, success-rate) need no pilot
  backward passes; score-based methods need N·m extra backward passes per round (see *Computational cost*).

---------------------------------------------------------------------------------------------------

## Historical estimate reuse (Experiment 4 — simulated amortisation at a frozen policy)

**What this experiment is.** It simulates measurement-cost amortisation offline at one frozen checkpoint. It is
**not** RL training and contains no parameter updates.

* One cached pilot of m responses per prompt is reused for H rounds. The cumulative budget is H·C, so each round
  gets (H·C − 16 m)/H fresh responses.
* Every round's variance is evaluated with held-out coefficients of the same frozen policy.

Historical reuse (simulated amortisation, frozen policy) — Improved (smoothed + shrunk τ=2 + fair ties): mean per-round variance / uniform C=128 (rows m, columns H; ± = batch SE)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 1.138 ± 0.004 | 1.048 ± 0.005 | 1.009 ± 0.005 | 0.990 ± 0.004 | 0.982 ± 0.004 |
| 2 | 1.324 ± 0.011 | 1.104 ± 0.010 | 1.020 ± 0.008 | 0.984 ± 0.008 | 0.966 ± 0.008 |
| 3 | 1.617 ± 0.019 | 1.181 ± 0.014 | 1.038 ± 0.014 | 0.981 ± 0.012 | 0.954 ± 0.012 |
| 4 | 2.117 ± 0.031 | 1.278 ± 0.021 | 1.065 ± 0.018 | 0.982 ± 0.017 | 0.946 ± 0.016 |
| 5 | 3.168 ± 0.059 | 1.395 ± 0.024 | 1.092 ± 0.022 | 0.987 ± 0.019 | 0.940 ± 0.019 |

Historical reuse (simulated amortisation, frozen policy) — Approx. oracle, integers 2..16: mean per-round variance / uniform C=128 (rows m, columns H; ± = batch SE)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 0.971 ± 0.018 | 0.906 ± 0.020 | 0.876 ± 0.019 | 0.863 ± 0.019 | 0.858 ± 0.019 |
| 2 | 1.136 ± 0.023 | 0.971 ± 0.018 | 0.906 ± 0.020 | 0.876 ± 0.019 | 0.863 ± 0.019 |
| 3 | 1.397 ± 0.038 | 1.046 ± 0.021 | 0.935 ± 0.018 | 0.888 ± 0.018 | 0.870 ± 0.019 |
| 4 | 1.827 ± 0.052 | 1.136 ± 0.023 | 0.971 ± 0.018 | 0.906 ± 0.020 | 0.876 ± 0.019 |
| 5 | 2.770 ± 0.097 | 1.252 ± 0.029 | 1.012 ± 0.019 | 0.919 ± 0.020 | 0.882 ± 0.018 |

Historical reuse (simulated amortisation, frozen policy) — Plug-in (original, slot-order ties): mean per-round variance / uniform C=128 (rows m, columns H; ± = batch SE)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 2.950 ± 0.231 | 2.900 ± 0.235 | 2.879 ± 0.237 | 2.869 ± 0.238 | 2.863 ± 0.238 |
| 2 | 2.222 ± 0.196 | 2.053 ± 0.206 | 1.989 ± 0.210 | 1.960 ± 0.211 | 1.946 ± 0.212 |
| 3 | 2.159 ± 0.154 | 1.788 ± 0.168 | 1.672 ± 0.173 | 1.622 ± 0.176 | 1.600 ± 0.177 |
| 4 | 2.419 ± 0.142 | 1.675 ± 0.165 | 1.491 ± 0.171 | 1.419 ± 0.174 | 1.389 ± 0.175 |
| 5 | 3.324 ± 0.114 | 1.666 ± 0.151 | 1.398 ± 0.160 | 1.302 ± 0.163 | 1.262 ± 0.165 |

Historical reuse (simulated amortisation, frozen policy) — Success-rate only (smoothed p): mean per-round variance / uniform C=128 (rows m, columns H; ± = batch SE)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 1.166 ± 0.000 | 1.084 ± 0.001 | 1.043 ± 0.001 | 1.021 ± 0.000 | 1.010 ± 0.000 |
| 2 | 1.397 ± 0.001 | 1.166 ± 0.000 | 1.069 ± 0.002 | 1.034 ± 0.001 | 1.017 ± 0.001 |
| 3 | 1.743 ± 0.002 | 1.227 ± 0.011 | 1.089 ± 0.007 | 1.024 ± 0.008 | 0.998 ± 0.007 |
| 4 | 2.317 ± 0.003 | 1.337 ± 0.014 | 1.120 ± 0.010 | 1.033 ± 0.011 | 0.991 ± 0.011 |
| 5 | 3.460 ± 0.009 | 1.463 ± 0.023 | 1.146 ± 0.017 | 1.038 ± 0.013 | 0.990 ± 0.013 |

**Against the matching comparator.** Mean per-round variance relative to *uniform with the same per-round fresh
budgets* (the pilot cost is spread evenly; exact expectation over the random remainder placement;
`results/audit/history_with_amortised_uniform.csv`), H = 16:

| m | success-rate only | improved | approx. oracle |
|---|---|---|---|
| 1 | 1.000 | 0.972 | 0.849 |
| 2 | 0.996 | 0.946 | 0.845 |
| 3 | 0.968 | 0.926 | 0.844 |
| 4 | 0.952 | 0.908 | 0.841 |
| 5 | 0.941 | 0.894 | 0.839 |

* **At H = 1** (fresh pilot every round) nothing beats uniform (previous section).
* **With reuse**, the amortised pilot cost is 16 m / H responses per round.
  * The improved method's point estimates fall below 1 between H = 4 and H = 8 (H = 4: 1.009–1.092; H = 8:
    0.981–0.990). At H = 8 every CI includes 1.
  * At **H = 16** the gain is significant for every m: 0.982 [0.971, 0.993] at m = 1 to 0.940 [0.891, 0.989] at m = 5.
  * With long reuse a larger pilot is better, because better estimates are paid for only once.
* **The approximate-oracle benchmark** (m = 1 cost) reaches 0.858 at H = 16. The remaining gap is estimation
  quality, not pilot cost.
* **The original plug-in** never goes below 1 on average (1.26–2.86 at H = 16).
* **The success-rate-only rule** is exactly uniform at H = 1, by the integer condition in FINAL_AUDIT §4. Under
  reuse it goes slightly below 1 (0.990–0.998 at H = 16 for m = 3–5, n.s.). The reason:
  * per-round budgets of 123–127 are not multiples of 16, and G₀ ≈ 7.7 makes the uniformity threshold
    G₀/(G₀−2) ≈ 1.35 smaller than the smoothed weight ratios (1.5–2.0);
  * its counts then range over 6–10.
  * Against the matching comparator it gains 3–6 % for m ≥ 3, less than the score-aware rule.
* **Scope.** One frozen checkpoint; the same prompt batch every round. Whether old estimates stay useful after
  parameter updates, and how often to refresh them, was **not** tested.

---------------------------------------------------------------------------------------------------

## Floor and cap ablation (Experiment 5)

Floor/cap ablation — Improved (smoothed + shrunk τ=2 + fair ties) (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | — | 1.138 | 1.325 | 1.617 | 2.117 | 3.168 |
| 2, 16 | — | 1.138 | 1.324 | 1.617 | 2.117 | 3.168 |
| 2, 32 | — | 1.138 | 1.324 | 1.617 | 2.117 | 3.168 |
| 3, 8 | — | 1.138 | 1.325 | 1.617 | 2.117 | 3.460 |
| 3, 16 | — | 1.138 | 1.324 | 1.617 | 2.117 | 3.460 |
| 3, 32 | — | 1.138 | 1.324 | 1.617 | 2.117 | 3.460 |
| 4, 8 | — | 1.138 | 1.325 | 1.617 | 2.317 | — |
| 4, 16 | — | 1.138 | 1.324 | 1.617 | 2.317 | — |
| 4, 32 | — | 1.138 | 1.324 | 1.617 | 2.317 | — |

Floor/cap ablation — Approx. oracle, integers 2..16 (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | 1.000 | 1.048 | 1.210 | 1.421 | 1.830 | 2.770 |
| 2, 16 | 0.852 | 0.971 | 1.136 | 1.397 | 1.827 | 2.770 |
| 2, 32 | 0.848 | 0.978 | 1.136 | 1.397 | 1.827 | 2.770 |
| 3, 8 | 1.000 | 1.045 | 1.158 | 1.409 | 1.916 | 3.460 |
| 3, 16 | 0.799 | 0.927 | 1.100 | 1.387 | 1.916 | 3.460 |
| 3, 32 | 0.797 | 0.925 | 1.100 | 1.387 | 1.916 | 3.460 |
| 4, 8 | 1.000 | 1.042 | 1.169 | 1.465 | 2.317 | — |
| 4, 16 | 0.794 | 0.929 | 1.129 | 1.462 | 2.317 | — |
| 4, 32 | 0.792 | 0.929 | 1.129 | 1.462 | 2.317 | — |

Floor/cap ablation — Plug-in (original, slot-order ties) (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | — | 2.254 | 2.221 | 2.159 | 2.419 | 3.324 |
| 2, 16 | — | 2.950 | 2.222 | 2.159 | 2.419 | 3.324 |
| 2, 32 | — | 2.950 | 2.222 | 2.159 | 2.419 | 3.324 |
| 3, 8 | — | 1.672 | 1.630 | 1.768 | 2.170 | 3.460 |
| 3, 16 | — | 1.811 | 1.629 | 1.768 | 2.170 | 3.460 |
| 3, 32 | — | 1.811 | 1.629 | 1.768 | 2.170 | 3.460 |
| 4, 8 | — | 1.423 | 1.445 | 1.660 | 2.317 | — |
| 4, 16 | — | 1.445 | 1.445 | 1.660 | 2.317 | — |
| 4, 32 | — | 1.445 | 1.445 | 1.660 | 2.317 | — |

Infeasible: floor 4 with m = 5 (B_fresh = 48 < 4·16). "—" at m = 0 means no pilot, so the row does not apply.
For floor f and fresh budget B = f·N every rule is forced to uniform (floor 3, m = 5 → 3.460 = uniform).

* **Improved estimator: insensitive to floors and caps.** Ratios change by ≤ 0.001 (e.g. 1.325 vs 1.324 with cap 8
  at m = 2), except where the floor forces uniform. Its counts stay close to B/N (m = 1: 6–9; m = 4: 3–6; m = 5: 2–4).
* **Original plug-in: higher floors substantially reduce the damage of noisy estimates.** At m = 1 the ratio goes
  2.950 → 1.811 → 1.445 for floor 2 → 3 → 4; cap 8 also helps at m = 1 (2.254). It still never beats uniform-C = 128.
* **Approximate oracle.**
  * Cap 8 removes the whole gain at C = 128 (1.000, since the mean count is already 8). Cap 32 adds nothing over 16.
  * A higher floor improves the out-of-sample oracle (C = 128: 0.852 → 0.799 → 0.794 for floors 2, 3, 4). With
    finite reference pools, the floor regularises against over-confident coefficient estimates for
    near-deterministic prompts.

---------------------------------------------------------------------------------------------------

## Prompt-level heterogeneity and estimator quality

96 evaluation prompts, coefficients from the 64-response reference pool (`results/tables/llm-main-v1_per_prompt.csv`,
`..._diagnostics.json`, `..._same_p_pairs.csv`, `results/llm/llm-main-v1_estimator_quality_summary.csv`).

| quantity | value |
|---|---|
| mean success rate p_q | 0.805 (sd 0.258); 41.7 % of prompts have p ≥ 0.95 (18.8 % p = 1 in 64 samples), 3.1 % p ≤ 0.05, 28.1 % in [0.2, 0.8] |
| score energy E‖s‖² | 1.45×10⁵ – 5.48×10⁵ (CV 0.31); corr(p, E‖s‖²) = −0.67; corr(response length, ‖s‖²) ≈ 0.26 within prompt; E‖s‖² for successes ≈ 0.89 × failures (median) |
| ψ_q, κ_q | CV 1.05 / 1.06; ψ/κ median 1.02; ‖d_q‖² / [p(1−p)E‖s‖²] median 0.017 (the mean-gradient term is negligible in this space) |
| what explains ψ+κ | out of sample (eval-pool ψ+κ predicted from reference-pool quantities): R² = 0.79 for p(1−p) alone, **0.90 for p(1−p)·E‖s‖²** (ceiling: reference ψ+κ itself, 0.90). In-sample values (0.90 / 0.995) are near an identity, since ψ+κ = E[(r−p)²Q] + p(1−p)E[Q], and are not used as evidence |
| same success rate, different coefficients | 146 pairs with \|Δp\| ≤ 0.02 (0.1 < p < 0.95): reference-pool ψ+κ ratio median 1.31, max 3.02; the **independent eval pool confirms the ordering in 70.5 %** of pairs (chance 50 %), median eval ratio 1.46 |

**Example.** `gsm8k-train-7229` (p = 0.83, E‖s‖² = 2.06×10⁵, ψ+κ = 5.1×10⁴) vs `gsm8k-train-2450` (p = 0.81,
E‖s‖² = 4.68×10⁵, ψ+κ = 15.3×10⁴): same success rate, 3× the reference-pool variance coefficient (a single-pool estimate); the oracle assigns 4 vs 6
responses, a success-rate rule necessarily assigns both prompts the same count. Also `gsm8k-train-0329` (p = 0.91) vs
`gsm8k-train-5678` (p = 0.89): 2.2× → 3 vs 7 responses.

**Who receives responses** (mean count at B = 64, by reference success rate; uniform = 4):

| p_q | n | approx. oracle | improved (mean over 20 m = 4 pilots) | threshold | plug-in |
|---|---|---|---|---|---|
| ≤ 0.05 | 3 | 2.33 | 4.12 | 2.00 | 2.00 |
| 0.05–0.2 | 1 | 4.00 | 4.15 | 2.00 | 2.00 |
| 0.2–0.5 | 8 | 5.75 | 4.56 | 4.50 | 3.75 |
| 0.5–0.8 | 19 | 6.05 | 4.41 | 5.68 | 4.58 |
| 0.8–0.95 | 25 | 4.48 | 4.09 | 4.40 | 4.40 |
| ≥ 0.95 | 40 | 2.50 | 3.63 | 3.05 | 3.72 |

The oracle takes responses away from near-certain prompts (42 % of the batch) and gives them to mid-range,
high-score-energy prompts (Spearman of oracle counts with p: −0.79, with E‖s‖²: +0.72; improved: −0.71 / +0.91). The improved rule moves in the right direction but **under-reacts**: the Laplace prior pulls
p̃ toward 1/2, so easy prompts keep 3.6 responses (oracle 2.5) — the main remaining gap.

**Pilot-estimator quality** (Spearman of the estimated per-prompt weight ψ̂+κ̂ with the reference ψ+κ, averaged
over pilot draws and batches):

| m | plug-in (original) | success-rate only | improved (τ=2) | smoothed, τ=0 | plug-in zero estimates | all-fail pilots | all-success pilots |
|---|---|---|---|---|---|---|---|
| 1 | 0.03 | constant | 0.42 | 0.42 | 20 % | 20 % | 80 % |
| 2 | 0.28 | 0.34 | 0.54 | 0.54 | 11 % | 11 % | 70 % |
| 3 | 0.44 | 0.46 | 0.60 | 0.60 | 8 % | 8 % | 64 % |
| 4 | 0.53 | 0.51 | 0.62 | 0.63 | 7 % | 7 % | 58 % |
| 5 | 0.58 | 0.51 | 0.65 | 0.66 | 6 % | 6 % | 54 % |

Smoothing eliminates zero estimates entirely and improves the ranking quality at every m; at m = 1 the smoothed
success variance p̃(1−p̃) = 2/9 is identical for success and failure, so the improved rule ranks prompts by the
observed score energy alone — which already carries a correlation of 0.42 with the true weights.

---------------------------------------------------------------------------------------------------

## Interpretation and unexpected findings

1. **Why the oracle benchmark gains less than in the finite model.** v_q(G) ≈ w_q (1/G + 1/[G(G−1)]) with
   w_q ≈ p(1−p)E‖s‖² (ψ ≈ κ because ‖d_q‖² is negligible). The optimum G_q grows only like √w_q, and the floor of 2
   limits what can be taken from near-deterministic prompts. The real batch has 42 % near-certain prompts but a
   ≤ 3.8× range of score energy, versus a 16–64× score-scale ratio in the midterm scale-4/8 settings.
2. **Why the original plug-in fails on LLMs — a different mechanism than in the midterm.** In the finite model
   the failure was all-*failure* pilots giving zero coefficients plus slot-order ties. On GSM8K the dominant
   pattern is all-*success* pilots (54–80 %). For those, ‖mean(r s)‖² keeps the diagonal ‖s_i‖² terms and
   estimates ‖d‖² ≈ E‖s‖²/m — two orders of magnitude above the true ‖d_q‖² — so κ̂ is huge exactly for the
   *easiest* prompts. At m = 1 a single success gives κ̂ = ‖s‖² while a single failure gives 0: the rule
   allocates by luck of one sample (rank correlation 0.03). Zero estimates after all-failure pilots also occur
   (20 % at m = 1). Exact ties never occur with real scores, so fair tie-breaking is irrelevant here (it fixes
   the synthetic m = 1 artefact: 7.12 → 1.19).
3. **Why the threshold rule fails.** It encodes "p ∈ [0.2, 0.8] matters, others do not". Real weights are
   ≈ p(1−p)E‖s‖², whose success factor is still 36 % of its maximum at p = 0.1 or 0.9, and hard prompts have the largest
   score energy. Giving them 2 responses and mid-range prompts 8 over-concentrates the budget.
4. **Is success probability sufficient?** It is a useful but incomplete signal.
   * Out of sample, p(1−p) explains R² 0.79 of the coefficients and p(1−p)·E‖s‖² explains 0.90.
   * Same-p prompts differ (70.5 % of same-p pairs ordered consistently across independent pools).
   * After smoothing with few pilot responses, p̃(1−p̃) takes at most 3 values whose ratio (≤ 2.0) stays below the
     integer threshold G₀/(G₀−2), so the smoothed success-rate rule returns *exactly* uniform at all main-grid
     budgets (FINAL_AUDIT §4).
   * It does allocate non-uniformly, and helps by 3–6 %, at near-128 per-round budgets.
   * Score information (one backward pass per pilot response) gives a further 4–5 points.
5. **Does smoothing help?** Yes. It removes zero coefficients and the biased ‖d̂‖² term, and turns an unreliable rule
   (2.53 at m = 1, 1.04 at m = 4) into one that beats uniform at every m (0.976 at m = 1, 0.914 at m = 4).
   It does not solve everything:
   * the estimated weights are under-dispersed (CV 0.40–0.50 vs 1.05 for the reference weights);
   * the uniform Beta(1,1) prior is miscalibrated for a model with 80 % accuracy, so an empirical-Bayes prior fitted
     on dev pilots is the obvious next step;
   * shrinking score energy toward the batch mean (τ = 2) makes the under-dispersion worse, which is why τ = 0 is
     better on the evaluation batches.
6. **Synthetic-model limitations that also appear with the LLM:** all-zero/biased plug-in coefficients from tiny
   pilots, the dominance of pilot cost at H = 1, and the need for score (not only success) information.
   **Not reproduced:** slot-order tie artefacts (no exact ties), and the large oracle gains of high score-scale
   settings.
7. **Unexpected:** (a) the hidden sampling defaults (top-k 20, top-p 0.8, repetition penalty 1.1) in the
   checkpoint's generation config — left in place, the score would not be the gradient of the sampling policy;
   (b) the batch gradient in the measured subspace is so small relative to per-response score noise
   (‖g_ref‖² ≈ 25–47 vs its own sampling variance ≈ 21–45 at 64 responses per prompt) that all methods are
   operating in a strongly noise-dominated regime; (c) higher count floors *improve* the approximate oracle.

---------------------------------------------------------------------------------------------------

## Synthetic model (Experiment 1, *synthetic*)

`scripts/run_synthetic_experiments.py` re-executes the original notebook cells (fixed batch, pilot-cost) at
score scales 1, 4, 8 and seeds 2026, 2027, then evaluates new estimators on the same exact conditional variance
(1,000 independent pilots; ratio to uniform with C = 128; mean of 2 seeds; `results/synthetic/`):

| scale | m | uniform (reduced B) | threshold | plug-in (orig.) | plug-in + fair ties | smoothed, slot ties | **smoothed + fair ties** | exact oracle |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1.194 | 1.429 | 7.120 | 1.194 | 1.194 | 1.194 | 1.051 |
| 1 | 2 | 1.477 | 1.812 | 6.176 | 4.785 | 1.477 | 1.477 | 1.295 |
| 1 | 4 | 2.717 | 4.577 | 4.006 | 4.006 | 2.717 | 2.717 | 2.325 |
| 4 | 1 | 1.179 | 1.376 | 6.408 | 1.179 | 0.691 | **0.691** | 0.607 |
| 4 | 2 | 1.434 | 1.739 | 5.298 | 4.133 | 0.839 | **0.839** | 0.744 |
| 4 | 3 | 1.828 | 3.492 | 3.999 | 3.979 | 1.060 | 1.058 | 0.968 |
| 4 | 4 | 2.506 | 4.051 | 3.391 | 3.391 | 1.498 | 1.498 | 1.342 |
| 8 | 1 | 1.177 | 1.370 | 6.321 | 1.177 | 0.508 | **0.508** | 0.494 |
| 8 | 2 | 1.429 | 1.730 | 5.188 | 4.051 | 0.610 | **0.609** | 0.557 |
| 8 | 3 | 1.816 | 3.444 | 3.879 | 3.860 | 0.786 | **0.782** | 0.724 |
| 8 | 4 | 2.480 | 3.988 | 3.202 | 3.202 | 1.045 | 1.044 | 1.022 |

* Reproduction: the notebook cells reproduce midterm Table 3 (threshold 1.43/1.81/3.93, plug-in 7.12 at scale 1;
  differences ≤ 0.08 elsewhere come from Monte Carlo pilot draws).
* Plug-in coefficients are exactly zero for 100 % / 68 % / 43 % of (pilot, prompt) pairs at m = 1 / 2 / 4.
* **Fair tie-breaking alone** fixes the m = 1 artefact (7.12 → 1.19 = uniform at the reduced budget).
* **Smoothing** removes zero coefficients; with it the estimated rule tracks the exact oracle within 2–14 %
  and **beats uniform-with-C = 128 after paying for the pilot** at scales 4 and 8 for m ≤ 2 (scale 8: m ≤ 3) — the
  midterm's "no implementable rule beats uniform" becomes false in the finite model. At scale 1 (no score
  heterogeneity) smoothing correctly reverts to uniform. With smoothing there are no exact ties, so the two
  tie rules coincide.

---------------------------------------------------------------------------------------------------

## Figure guide

All figures are PNG + PDF in `results/figures/`, each with its plotted numbers in `<name>_data.csv`.

| file | what it shows / how to read | main takeaway & key numbers | limitations |
|---|---|---|---|
| `fig1_llm_allocation_comparison` | Left: held-out gradient variance / uniform at fresh B = 64 (pilot m = 4) for all methods; bars = mean over 6 batches, dots = batches, error bars = 95 % t-interval over batches. Right: per-batch allocation variance from U-statistics vs direct disjoint-group variance (squared sketch-norm units; diagonal = agreement). | Oracle benchmark 0.79, oracle{2,4,8} 0.83, τ=0 0.90, improved 0.91, plug-in 1.04 (n.s.), threshold 1.39. Right panel: two independent variance measurements coincide (Prop. 3.1 holds on real data). | Pilot cost not charged; sketched last-block gradient. |
| `fig2_pilot_cost` | Variance / uniform-with-C = 128 vs pilot size m (log y); black line = uniform with all 128 responses; grey squares = uniform at the reduced fresh budget (hidden under success-rate-only, which coincides). | Every practical curve is above 1; improved (1.14 at m = 1) is below uniform-reduced; only the oracle benchmark dips below 1 (0.97 at m = 1, CI includes 1). No break-even pilot for practical methods. | Error bars = 95 % t-interval over 6 batches; H = 1. |
| `fig3_per_prompt_allocation` | Counts per prompt at B = 64 for uniform, improved (mean over 20 m = 4 pilots) and the oracle, batches 0–1, sorted by oracle count; labels give reference p and E‖s‖². | Oracle: 5–6 for mid-p / high-energy prompts, 2–3 for near-certain ones; improved moves the same way but less. | Two of six batches shown (CSV has all). |
| `fig4_prompt_heterogeneity` | Histogram of p_q; E‖s‖² vs p_q; ψ+κ vs p(1−p) (all 112 prompts; y in thousands). | 42 % of eval prompts near-certain; E‖s‖² falls with p (r = −0.67); at equal p(1−p), ψ+κ spreads (up to 3× in the reference pool; 70.5 % of same-p orderings confirmed on the eval pool). | Reference-pool estimates (64 responses) include sampling noise. |
| `fig5_synthetic_improved_estimator` | Finite model, ratio to uniform C = 128 vs m for scales 1, 4, 8. | Smoothed + fair ties tracks the exact oracle and beats uniform after pilot cost at scales 4/8 for small m; plug-in 5–7× worse. | *Synthetic*; known score scale a_q. |
| `fig6_history_reuse` | Simulated reuse: mean per-round variance / uniform C = 128 vs reuse horizon H; left improved (inset zoom H ≥ 4), right original plug-in; dashed = oracle benchmark with m = 1 cost; bars = 95 % t-interval. | Improved point estimates cross 1 between H = 4 and 8; significant 0.94–0.98 at H = 16. Plug-in never crosses. | Offline amortisation at a frozen policy, not RL updates. |
| `fig7_computational_cost` | Per-round GPU-seconds split into fresh/pilot generation and fresh/pilot backward passes; backward-pass counts. | 128 responses/round for all C = 128 methods (≈ 35 k tokens, estimated from the global mean); score-based pilots add 16 m backward passes (≈ 2.3 s per m per round). Prompt-specific token use differs by up to +4.6 % (FINAL_AUDIT §9). | Our offline HF fp32 pipeline; RL systems differ. |
| `fig8_floor_cap_ablation` | Variance / uniform C = 128 vs m for floor ∈ {2,3,4} × cap ∈ {8,16,32}; left original plug-in, right oracle. | Higher floors cut the plug-in's damage (2.95 → 1.45 at m = 1) and improve the out-of-sample oracle (0.85 → 0.79 at m = 0); cap 8 kills the oracle gain at C = 128. Improved: ≤ 0.001 effect (stated in title). | m = 5 with floor 4 infeasible. |
| `fig9_tau_ablation` | Variance / uniform (same fresh B) vs shrinkage τ for m = 1…5; left 6 eval batches with 95 % t-intervals (post hoc), right the dev batch used for selection. | Eval: less shrinkage is better (τ = 0 0.90 vs τ = 2 0.91 at m = 4); dev: all τ ≤ 8 within 0.6 %, so the selection was uninformative. | Post-hoc analysis; τ = 2 remains the primary method. |

---------------------------------------------------------------------------------------------------

## Computational cost

| total | value |
|---|---|
| prompts / generated responses | 112 / 18,816 (all independent samples; no response is counted twice) |
| generated tokens | 5,269,597 (280 per response; 3.3 % truncated at 512; 3.2 % with no extractable answer) |
| backward passes (policy scores) | 18,816 (one per response, last-block gradient, batch 1) |
| generation GPU time | 8,547 GPU-s (2.37 GPU-h), 0.44 s/response amortised (fp32 HF generate, 168 responses/batch) |
| policy-score extraction GPU time | 2,749 GPU-s (0.76 GPU-h), 0.143 s/response |
| GPUs actually used | GPU 2 and GPU 0 (RTX A5000), one worker each, 14:28–16:07 (≈ 3.3 GPU-h wall) |
| storage | 64 KiB per response (16,384 fp32 sketch) → 1.2 GB scores + 55 MB response JSON |
| offline evaluation (CPU) | all LLM analyses ≈ 8 min; allocation itself: 0.07 ms (uniform) – 2.3 ms (greedy) per batch |
| one-time reference/eval pools | 128 responses × 112 prompts (offline evaluation cost, **not** part of any method's per-round cost) |

Per-round practical cost (N = 16, C = 128; `results/tables/llm-main-v1_cost_per_round.csv`). **These are estimates**:
#responses × the global mean tokens per response (274.8), and #responses × 0.444 s (amortised generation) +
#backward passes × 0.143 s. No allocation was generated as its own batch.

| method | pilot resp. | fresh resp. | pilot bwd | fresh bwd | tokens | GPU-s / round |
|---|---|---|---|---|---|---|
| uniform, C = 128 | 0 | 128 | 0 | 128 | 35.2 k | 75.2 |
| threshold / success-rate, m = 1 | 16 | 112 | 0 | 112 | 35.2 k | 72.9 |
| improved / plug-in, m = 1 | 16 | 112 | 16 | 112 | 35.2 k | 75.2 |
| threshold / success-rate, m = 4 | 64 | 64 | 0 | 64 | 35.2 k | 66.0 |
| improved / plug-in, m = 4 | 64 | 64 | 64 | 64 | 35.2 k | 75.2 |
| uniform, reduced B = 64 (no pilot) | 0 | 64 | 0 | 64 | 17.6 k | 37.6 |

Score-based pilots need the same backward passes per response as fresh responses, so for equal response counts
they cost the same as uniform-C = 128 compute; reward-only pilots are cheaper per round but produce worse
allocations. With reuse over H rounds the pilot's generation and backward cost is divided by H.

**Prompt-specific check** (each prompt's own mean token count and timings, weighted by the mean allocation, m = 4, B = 64;
`results/audit/cost_prompt_specific_m4.csv`). Allocations that favour mid-difficulty prompts generate longer responses.
Fresh tokens per round:

* uniform 17,585;
* improved 17,843 (+1.5 %);
* τ = 0 17,916 (+1.9 %);
* threshold 18,063 (+2.7 %);
* approximate oracle 18,393 (+4.6 %).

GPU-s per round: improved 75.8 vs 75.2 from global averages. These differences are small relative to the 9–21 % variance
differences, but a fully token-budgeted comparison would charge them.

---------------------------------------------------------------------------------------------------

## Limitations

1. **Gradient subspace.** All variances are of the CountSketch image of the last-block gradient (46.8 M of
   1.54 B parameters). Full-model variance coefficients may be distributed differently across prompts.
2. **Finite reference / evaluation pools.** ψ, κ for the oracle come from 64 responses per prompt. The oracle
   is therefore *approximate*, a benchmark rather than a bound, and its allocation is evaluated on an independent
   pool (out of sample). Eval-pool noise in method ratios is small: jackknife SE ≈ 0.4 % for the 6-batch mean of
   improved/uniform.
3. **Few independent replicates.** Uncertainty rests on 6 evaluation batches (df = 5). Batch-to-batch variation
   dominates pilot and eval-pool noise by 3–5×. Small effects are not resolved: τ = 0 vs τ = 2 at m = 4, plug-in vs
   uniform at m = 4–5, and reuse at H = 8. The two analysis seeds re-partition the same 40-response pilot pool and are
   not independent replicates. τ was selected on a single 16-prompt dev batch that could not discriminate.
4. **Signal-to-noise.** ‖g_batch‖² (≈ 45 in sketch units) is comparable to the sampling variance of even a
   64-response-per-prompt reference estimate, so MSE relative to g_ref is dominated by the estimator's
   variance; we therefore treat variance (not direction error) as the primary metric.
5. **Dataset/model.** One model, one dataset (GSM8K train, on which instruction-tuned models were likely
   trained), mean accuracy ≈ 0.78; harder datasets would produce more all-failure prompts and possibly more
   heterogeneity.
6. **Frozen checkpoint.** No claim is made about reuse across policy updates.
7. **Cost ledger.** Per-round tokens and seconds are estimates from per-response averages of our offline pipeline
   (HF `generate`, fp32, batch 168) — an RL system with vLLM / bf16 would have a different gen:backward ratio.
8. **Scale.** N = 16, C = 128 as in the midterm; 96 evaluation prompts. Larger N would change the relative
   pilot cost (16 m responses) only through N·m/C.

---------------------------------------------------------------------------------------------------

## Presentation-ready takeaways

1. **Unequal counts can reduce LLM policy-gradient variance; the potential is real but moderate.**
   * The approximate oracle, a benchmark with independently estimated ψ_q, κ_q, cuts held-out variance by 21 % at
     B = 64 (CI 15–27 %) and by 15 % at C = 128, on Qwen2.5-1.5B / GSM8K.
   * Three independent variance measurements agree to ≈ 1 %.
2. **The midterm estimators fail on real data; smoothing fixes the direction.**
   * Threshold: +39 %. Original plug-in: +153 % at m = 1, indistinguishable from uniform at m ≥ 4. The plug-in is
     driven by all-success pilots and a biased ‖d̂‖² term.
   * Smoothed, score-aware estimators beat uniform at every pilot size in 6/6 batches: −8.6 % at m = 4 (CI −5 % to
     −12 %) for the dev-selected τ = 2, and −9.8 % for the unshrunk τ = 0 ablation.
3. **Success rate is useful but not enough.**
   * Out of sample, variance coefficients are explained better by p(1−p)·E‖s‖² (R² 0.90) than by p(1−p) (R² 0.79).
   * Hard prompts have larger score energy.
   * With few pilot responses, a smoothed success-only rule cannot move integer counts at all.
4. **A fresh pilot every round never pays off** at N = 16, C = 128.
   * The best practical result is 1.11–1.14× uniform.
   * Even the oracle benchmark is not significantly below uniform at 1 pilot response per prompt.
5. **Simulated reuse of one pilot at a frozen policy pays off over long horizons.**
   * Point estimates cross break-even at H ≈ 4–8 rounds; the reduction is significant at H = 16 (2–6 %).
   * This is cost amortisation, not training: whether it survives policy updates is the open question.

**Suggested structure for the ≈ 7-minute portion**
* 0:00–0:45 — What changed since the midterm: from the finite model to a frozen LLM; three midterm problems
  (zero coefficients, ties, pilot cost) and the fixes (smoothing, fair ties, reuse).
* 0:45–2:00 — Real-LLM setup (one slide): model, sampling policy (note the hidden top-k/top-p!), prompts and
  disjoint pools, last-block CountSketch gradient, held-out evaluation, 6 independent batches. Use fig1-right as
  validation.
* 2:00–3:30 — Main result: fig1-left (oracle benchmark −21 %, improved −9 %, threshold +39 %, plug-in ≈ 0 to +153 %
  depending on m). Then the heterogeneity slide fig4 answering "is success rate enough?" with the out-of-sample R².
* 3:30–4:45 — Why methods fail or succeed: all-success pilots and the biased ‖d̂‖² term; under-dispersed smoothed
  weights (fig3, and fig9: less shrinkage is better).
* 4:45–6:00 — Pilot cost: fig2 (no break-even at H = 1) → fig6 (simulated reuse, significant at H = 16).
* 6:00–7:00 — Conclusions and limitations (subspace, one frozen checkpoint, 6 batches, simulated reuse) and next
  steps (empirical-Bayes prior, tuning on more dev batches, refresh rules across checkpoints). Back-up slides: fig5
  (synthetic), fig7 (cost), fig8 (floors/caps), fig9 (τ).

---------------------------------------------------------------------------------------------------

## Reproduction

```bash
cd ML_project   # original working folder; see the repository README for the current layout
python -m venv --system-site-packages .venv && .venv/bin/pip install matplotlib scipy pyarrow pypdf pytest
.venv/bin/python -m pytest tests -q                                   # 13 tests
.venv/bin/python scripts/smoke_test.py --gpu 2                        # results/smoke/smoke_report.json
# generation + verification + policy scores (resumable; one worker per authorised GPU)
.venv/bin/python scripts/generate_responses.py --config configs/main_experiment.yaml --gpu 2 --worker 0 --num-workers 2 &
.venv/bin/python scripts/generate_responses.py --config configs/main_experiment.yaml --gpu 0 --worker 1 --num-workers 2 &
wait
.venv/bin/python scripts/rescore_cached.py                            # final verifier (truncation rule; now built into generate_responses.py, and the loader re-verifies from text)
.venv/bin/python scripts/run_synthetic_experiments.py                 # Experiment 1
.venv/bin/python scripts/run_llm_experiments.py --stage tune          # dev prompts only -> tuned_hyperparameters.json
.venv/bin/python scripts/run_llm_experiments.py --stage main,pilot_cost,history,hetero,cost,ablation
.venv/bin/python scripts/estimator_quality.py
.venv/bin/python scripts/generate_figures.py llm-main-v1
.venv/bin/python scripts/summarize_results.py
.venv/bin/python scripts/run_llm_experiments.py --stage resummarize   # summaries (batch-level SEs) from raw CSVs
.venv/bin/python scripts/audit.py                                     # final audit -> results/audit/
```
or `GPUS="2 0" ./run_experiments.sh`. Configuration: `configs/main_experiment.yaml` (snapshot in
`results/llm/llm-main-v1_config_snapshot.json`). Execution log: `logs/EXECUTION_LOG.md`.

**Output files.** Consolidated table `results/tables/llm-main-v1_consolidated_results.csv`; markdown tables
`results/tables/llm-main-v1_tables.md`; per-prompt success rates, score energies, ψ, κ and allocations
`results/tables/llm-main-v1_per_prompt.csv`; same-p pairs `results/tables/llm-main-v1_same_p_pairs.csv`;
diagnostics `results/tables/llm-main-v1_diagnostics.json`; runtime/token costs
`results/tables/llm-main-v1_cost_per_round.csv`, `..._cost_totals.json`; raw per-pilot-draw rows
`results/{llm,pilot_cost,history_reuse}/*_raw.csv`; verifier audit `results/tables/verifier_inspection.md`;
synthetic `results/synthetic/`; raw responses and scores `cache/`.
