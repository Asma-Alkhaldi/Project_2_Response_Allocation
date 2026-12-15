# Adaptive response allocation: code

Author: Asma Alkhaldi. This folder is the code root of the adaptive (unequal per-prompt) allocation experiments.
For the method, setup, results and full reproduction instructions, see the [repository README](../README.md).

All commands are run from this folder. Outputs go to `../results/adaptive/` and `../figures/adaptive/`. The large
GPU cache goes to `cache/` (not in git). Override any of these with `RA_RESULTS_DIR`, `RA_FIGURES_DIR`,
`RA_CACHE_DIR` and `RA_LOG_DIR` (see `scripts/paths.py`).

## Pipeline

```text
download_assets.py ─► generate_responses.py (GPU) ─► cache/responses/*.json, cache/policy_scores/*.npz
                                                             │
run_synthetic_experiments.py (Exp. 1, CPU) ◄─ notebook       ▼
run_llm_experiments.py --stage tune,main,pilot_cost,history,ablation,hetero,cost   (CPU)
estimator_quality.py ─► summarize_results.py --md ─► audit.py ─► generate_figures.py
```

`run_experiments.sh` runs everything in this order (`GPUS="0 1" ./run_experiments.sh`).

## Files

| File | Purpose |
|---|---|
| `configs/main_experiment.yaml` | the reported run `llm-main-v1` (prompt split, pools, sampling, sketch, budgets, seeds) |
| `configs/smoke_test.yaml` | settings for the one-GPU smoke test |
| `notebooks/01_response_allocation.ipynb` | joint midterm notebook (finite synthetic model). **Not modified**: its cells are executed by `notebook_core.py` and their functions reused |
| `scripts/paths.py` | all file locations (environment-variable overrides) |
| `scripts/download_assets.py` | downloads Qwen2.5-1.5B-Instruct and GSM8K at the pinned revisions |
| `scripts/inspect_environment.py` | records Python/torch/CUDA/GPU versions → `environment.json` |
| `scripts/llm_core.py` | prompt selection, model loading, clean sampling config, CountSketch policy-score extraction |
| `scripts/verify_rewards.py` | GSM8K answer extraction and binary reward (with truncation rule); `python scripts/verify_rewards.py` self-checks |
| `scripts/smoke_test.py` | throughput, memory, sampling vs. teacher-forced log-prob consistency, gradient checks |
| `scripts/generate_responses.py` | sampling + rewards + policy scores, one resumable shard per prompt; `--stage all/generate/score` |
| `scripts/notebook_core.py` | runs the midterm notebook cells in an isolated scratch directory and returns their namespace |
| `scripts/gradient_estimator.py` | LOO estimator, disjoint-group empirical variance |
| `scripts/variance_estimators.py` | unbiased U-statistic, original plug-in and improved (smoothed + shrunk) estimators of ψ, κ |
| `scripts/allocation_methods.py` | greedy allocation with floor/cap and fair ties, uniform, threshold rule, restricted oracle |
| `scripts/llm_analysis.py` | cache loading, pool splits, pilot draws, method dispatch, held-out evaluation |
| `scripts/run_synthetic_experiments.py` | Experiment 1 (finite model, improved estimator vs. midterm rules and exact oracle) |
| `scripts/run_llm_experiments.py` | Experiments 2–5: `tune` (dev only), `main`, `pilot_cost`, `history`, `ablation` (floor/cap), `hetero`, `cost`, `resummarize` |
| `scripts/estimator_quality.py` | pilot estimates vs. reference coefficients (Spearman, zero-estimate rates) |
| `scripts/summarize_results.py` | consolidated tables, diagnostics, markdown tables |
| `scripts/audit.py` | final audit: paired tests/CIs, τ grid, uncertainty decomposition, success-rate analysis, sketch/unit checks |
| `scripts/generate_figures.py` | fig1–fig9 (+ data CSVs) |
| `tests/test_math.py` | 13 tests (exact-enumeration unbiasedness, allocation optimality/feasibility, verifier) |

## Seeds and splits

* Prompt selection: `np.random.default_rng(2026).permutation(7473)` over GSM8K train. Ranks 0–15 are the development batch; ranks 16–111 are 6 evaluation batches of 16.
* Generation: chunk *c* of the prompt with dataset index *i* uses torch seed `2026·1000003 + 1009·i + c`.
* Pools per prompt by response index: pilot 0–39, reference 40–103, evaluation 104–167.
* CountSketch seed 12345 (D = 16,384); analysis seeds 2026 and 2027; tie-breaking draws are seeded.
* Synthetic experiment: score scales 1, 4, 8 × seeds 2026, 2027 (run names `asma-final-synth-scale{s}-seed{seed}`).

## Differences from the working copy that produced the results

The code was cleaned up for release. The computations are unchanged; every analysis output was regenerated
byte-for-byte or to numerical equality (see the validation table in the main README). The only changes:

* file locations come from `scripts/paths.py` instead of being hard-wired to the old folder layout;
* `generate_responses.py` applies the verifier's truncation rule directly. In the original run it was applied
  afterwards by a separate `rescore_cached.py`. The analysis loader re-verifies every reward from the saved text,
  so results do not depend on this;
* thin wrapper scripts (`extract_policy_scores.py`, `run_pilot_cost.py`, `run_history_reuse.py`) were replaced by
  the equivalent `--stage` options;
* comments and docstrings were shortened, and one unused local variable was removed.
