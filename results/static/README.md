# Results: Static Response Allocation

Output of `01_response_allocation.ipynb` (run name `lakshanya-static-seed-2027-3`, seed 2027).

```
results/
└── lakshanya-static-seed-2027-3/   finite-model results (synthetic, CPU)
content/
└── llm_data_mixed_48x32/           LLM analysis results (Qwen2.5-1.5B, 24 GSM8K + 24 MATH-500 prompts)
```

**Units.** Errors are squared gradient norms (sketch units for the LLM). Lower means a more accurate gradient estimate at that checkpoint. **SE** is the Monte Carlo standard error.

**Checkpoint index.** In the `static_t*`, `moments` and `summary` files, `t0`–`t4` are the five original policy settings:

| Index | θ |
|---|---|
| t0 | (0, 0) |
| t1 | (0.5, −0.25) |
| t2 | (−0.5, 0.25) |
| t3 | (−2, 0) |
| t4 | (1, 0) |

The `revision_*` files also include θ = (2.5, 0) and (1, 6), and list θ explicitly.

---

## 1. Run information

| File | Contents |
|---|---|
| `settings.json` | Every setting used: seed, base success rates, score scale, θ values, budgets, repetitions |
| `environment.json` | Python, NumPy and Matplotlib versions and platform |
| `runtime.json` | Total notebook run time (seconds) |
| `prompt_registry.json` | The four prompt types: direction vector `a`, offset `b`, success rate at θ = 0 |
| `fixed_batch.json` | The 16-slot prompt batch used for unequal allocation (each prompt type 4 times) |
| `data_dictionary.json` | Short description of every output file |

## 2. Original study

| File | Contents |
|---|---|
| `summary.csv` | One row per comparison (27 rows): experiment, checkpoint, method, N, response counts, `exact_or_mean_conditional_mse`, `observed_mse`, `mc_se`, `mean_gradient_error`, repetitions |
| `moments.csv` | Per prompt and checkpoint: success rate `p`, true gradient `d_0, d_1`, `psi`, `kappa`, and population `V`, `Psi`, `K` |
| `exact_checks.csv` | Exact-enumeration checks of the leave-one-out estimator (largest errors about 1e-16, i.e. exact) |
| `static_t{0-4}_G{2,4,8}.npz` | Raw static runs: `prompt_indices`, `success_counts` (20,000 × N), `gradients` (20,000 × 2), `squared_errors` (20,000) |
| `unequal_{uniform, threshold, estimated_integer, oracle_restricted, oracle_integer}.npz` | Unequal-allocation runs: `allocation`, `pilot_success_counts`, `success_counts`, `gradients`, `squared_errors`, `target` |
| `counts.csv` | Responses assigned to each prompt slot by each method, with pilot and true success rates |
| `pilot_cost_m{2,4,6}.npz` | 1,000 repeated pilots of size m: pilot counts, assigned counts, conditional MSE for the threshold and estimated rules |
| `cost_ledger.csv` | Pilot versus fresh responses at total budget 128, and the MSE ratio to uniform |
| `allocation_comparisons.png` / `.pdf` | Static error versus G; fixed-batch methods; pilot plus fresh cost |

## 3. Extended static analysis

| File | Contents |
|---|---|
| `revision_budget_sweep.csv` | 105 rows, one per (θ, B, G) with B = 64, 128, 256 and G = 2–32: `K_over_V`, `exact`, `measured`, `mc_se`, `gap_in_se`, `B_times_exact` |
| `revision_budget_sweep.png` | Left: error versus G per budget. Right: B × error, where the budgets coincide, so the best G does not depend on B |
| `revision_8v16.csv` | Per θ: `K_over_V`, `G_cont = 1 + sqrt(K/V)`, the required threshold (21), the (8,8) vs (16,4) gap (%), and Ψ's share of the error (%) |
| `revision_8v16.png` | Error versus G for K/V = 2, 3, 10, 21, 50 |
| `revision_prompt_sets.csv` | Default, diverse (high V) and homogeneous (low V) prompt sets: V, Ψ, K, K/V, exact and measured error for B = 64, 128 and G = 2–16 |

## 4. LLM analysis (`content/llm_data_mixed_48x32/`)

| File | Contents |
|---|---|
| `revision_llm_budget_sweep.csv` | 12 rows, one per (B, G) with B = 64, 128, 256 and G = 2, 4, 8, 16 |
| `revision_llm.png` | Left: pool prediction (lines) against measurement (points ± 2 SE). Right: the original metric against the true-policy prediction |

| Column | Meaning |
|---|---|
| `pred_true_policy` | Predicted error for fresh policy samples (V, Ψ, K from the reference pool) |
| `pred_pool` | Exact predicted error for resampling from the held-out pool |
| `pred_pool_plus_mismatch` | `pred_pool` + ‖g_pool − g_ref‖² (the prediction for the original metric) |
| `measured_vs_ref_target`, `se_ref` | Measured error against the reference-pool target (original metric) |
| `measured_vs_pool_target`, `se_pool` | Measured error against the held-out pool target (corrected metric) |
| `z_old_metric`, `z_pool_metric` | (measured − predicted) / SE; values within ±2 mean agreement |

The per-prompt LLM data (`q000.npz`–`q047.npz`: rewards, response lengths and 8,192-dimensional sketched scores for both pools) is about 100 MB and is not included. Regenerate it with the notebook.

---

## Key numbers

| Result | Value | File |
|---|---|---|
| Finite model K/V range | 2.67–4.43 | `revision_8v16.csv` |
| Best G changes with budget? | No, at any θ | `revision_budget_sweep.csv` |
| Configurations beyond 2 SE | 5 of 105 (chance level) | `revision_budget_sweep.csv` |
| Diverse / homogeneous K/V | 2.01 / ≈7.9×10⁴ | `revision_prompt_sets.csv` |
| LLM: V (reference pool) | −87 ± 106 (Ψ = 40,822, K = 43,111) | notebook output |
| LLM: V (held-out pool) | 1,165 (≈ Ψ/32 = 1,037) | notebook output |
| LLM: target mismatch | 88.0 | notebook output |
| LLM: largest \|z\| | 1.7 | `revision_llm_budget_sweep.csv` |
| LLM: (8,8) vs (16,4), B = 64 | 748.0 vs 784.4 (−4.6%) | `revision_llm_budget_sweep.csv` |

---

## Reproducibility

**What reproduces exactly**
- All finite-model files are **deterministic**. Running the notebook with `SEED = 2027` and the settings in `settings.json` regenerates them bit for bit on the same NumPy version (see `environment.json`).
- Each experiment draws its random numbers from its own child stream of `np.random.SeedSequence(SEED)`. Streams are created in the order the cells run, so **run the cells top to bottom without skipping** to get identical numbers.
- The exact error formulas (`exact` columns) do not depend on the seed at all; only the Monte Carlo columns do.

**What reproduces only approximately**
- **LLM sampling is stochastic**: response generation is not seeded, so a new run gives different responses and slightly different numbers. The conclusions should hold, and our own two runs differed by only a few percent.
- **Fixed parts of the LLM setup**:
  - Prompt selection (`SEED = 0` shuffle of the GSM8K test set and MATH-500).
  - The CountSketch map (seed 12345).
  - The model (`Qwen/Qwen2.5-1.5B-Instruct`), the prompt template and the reward rule.
- **Resampling** in the LLM analysis is seeded (`np.random.default_rng(0)`), so re-analysing the same `.npz` data gives identical tables.
- **GPU nondeterminism** (float16 autocast) can change score vectors in the last digits; this does not affect the results.

**To reproduce**
1. Finite model: run the notebook on CPU with the settings in `settings.json`. It takes about 15 seconds (`runtime.json`).
2. LLM: run the generation cell on a GPU with `DATASET = 'mixed'`, `N_PROMPTS = 48`, `M_POOL = 32` (about 1 hour on a T4), then the analysis cell (about 1–2 minutes on CPU).

**Budget accounting.** Budgets count responses, not tokens or GPU time. MATH-500 responses are longer than GSM8K responses.
