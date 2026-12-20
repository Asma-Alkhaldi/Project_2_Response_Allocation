# Allocating Responses Across Training Problems

**EN.601.779 Machine Learning: Advanced Topics, Johns Hopkins University: Project 2**

Authors: **Lakshanya Ananda Murugan** (static response allocation) and **Asma Alkhaldi** (adaptive response allocation).

In group-based policy-gradient methods for LLMs (GRPO-style training with leave-one-out baselines), every training
prompt is sampled several times and the group of responses gives that prompt's gradient term. This project asks how a
fixed **response budget** should be split across prompts to make the gradient estimate as accurate as possible.
Should every prompt get the same number of responses, and if not, how can a good unequal allocation be found cheaply?

This repository has the code, configurations, cached results and figures for the **adaptive (unequal) allocation**
part of the project. All LLM experiments are **offline experiments at a frozen model checkpoint**:
responses and policy scores are sampled from a fixed Qwen2.5-1.5B-Instruct model. No reinforcement-learning
training (no parameter update) was done.

> **Status of the static part.** Lakshanya Ananda Murugan's static-allocation implementation and results are not in
> this repository yet. [`static_allocation/`](static_allocation/README.md) and [`results/static/`](results/static/README.md)
> are reserved for her contribution. The shared midterm notebook, which contains the original static-allocation
> study on the synthetic model, is in [`adaptive_allocation/notebooks/`](adaptive_allocation/notebooks/).

---

## Contents

1. [Research questions](#1-research-questions)
2. [Author contributions](#2-author-contributions)
3. [Problem formulation](#3-problem-formulation)
4. [Static vs. adaptive allocation](#4-static-vs-adaptive-allocation)
5. [Score-aware greedy allocation (proposed method)](#5-score-aware-greedy-allocation-proposed-method)
6. [Repository structure](#6-repository-structure)
7. [Model, data and experimental setup](#7-model-data-and-experimental-setup)
8. [Installation and hardware](#8-installation-and-hardware)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Main results](#10-main-results)
11. [Computational cost](#11-computational-cost)
12. [Limitations](#12-limitations)
13. [References](#13-references)
14. [Generative AI usage disclosure](#14-generative-ai-usage-disclosure)

---

## 1. Research questions

1. **Potential.** On a real LLM, how much gradient variance can unequal per-prompt response counts save compared
   with uniform counts at the same response budget?
2. **Estimation.** Can that gain be realized from a small *pilot* of m responses per prompt? Why do the midterm
   rules (the threshold rule and the plug-in estimator) fail, and what fixes them?
3. **Signal.** Is a prompt's success rate enough to decide its count, or does its policy-score energy carry extra
   information?
4. **Cost.** Does the gain survive when the pilot responses are charged to the budget, and does reusing one
   pilot over several rounds amortize that cost? This is simulated at a frozen checkpoint.

## 2. Author contributions

| Author | Contribution | Location |
|---|---|---|
| Lakshanya Ananda Murugan | **Static response allocation**: choosing the common response count G, comparing fixed (N, G) configurations, estimating the prompt-level (V) and response-level (Ψ, K) variance components, and static rankings across checkpoints. | [`static_allocation/`](static_allocation/README.md) (implementation pending) |
| Asma Alkhaldi | **Adaptive response allocation**: pilot-based per-prompt variance estimators, the score-aware greedy allocation, the real-LLM pipeline (sampling, verification, policy-score extraction), pilot-cost and pilot-reuse analysis, floor/cap ablations, statistical audit. | [`adaptive_allocation/`](adaptive_allocation/README.md), [`results/adaptive/`](results/adaptive/) |

The midterm notebook [`01_response_allocation.ipynb`](adaptive_allocation/notebooks/01_response_allocation.ipynb)
is shared joint work (finite synthetic model; static and unequal allocation). The adaptive code runs its cells
unchanged and reuses their functions.

## 3. Problem formulation

A batch has N prompts q = 1,…,N. Prompt q gets G_q ≥ 2 responses y_{q,1..G_q} with binary rewards r ∈ {0,1}
and policy scores s = ∇_θ log π_θ(y | q). The leave-one-out (LOO) group estimator, with no standard-deviation
normalization and equal prompt weights, is

$$
\hat d_{q,G}=\frac1G\sum_{i=1}^{G}A_i\,s_i,\qquad A_i=r_i-\frac{1}{G-1}\sum_{j\ne i}r_j,\qquad
\hat g=\frac1N\sum_{q=1}^N \hat d_{q,G_q}.
$$

With p_q = E[r], d_q = E[r s] (the per-prompt gradient) and Q = ‖s‖², its within-prompt variance is

$$
v_q(G)=\mathbb E\|\hat d_{q,G}-d_q\|^2=\frac{\psi_q}{G}+\frac{\kappa_q}{G(G-1)},\qquad
\psi_q=\mathbb E[(r-p_q)^2Q]-\|d_q\|^2,\quad \kappa_q=p_q(1-p_q)\,\mathbb E[Q]+\|d_q\|^2 .
$$

For a fixed batch, the **allocation problem** with a fresh-response budget B is

$$
\min_{G_1,\dots,G_N\in\mathbb Z}\; L(G)=\frac1{N^2}\sum_{q=1}^N v_q(G_q)
\quad\text{s.t.}\quad \sum_q G_q=B,\;\; G_{\min}\le G_q\le G_{\max}.
$$

v_q is convex and decreasing in G, so the marginal gains
Δ_q(G) = v_q(G) − v_q(G+1) = ψ_q/[G(G+1)] + 2κ_q/[G(G²−1)] decrease in G. Adding responses one at a time to the
prompt with the largest gain is therefore **exactly optimal** for known (ψ_q, κ_q). The difficulty is that ψ_q and
κ_q are unknown and must be estimated from a pilot of m responses per prompt. With a total budget C, those pilot
responses cost N·m of it (`C = N m + B_fresh`).

## 4. Static vs. adaptive allocation

| | Static allocation (Lakshanya) | Adaptive allocation (Asma, this code) |
|---|---|---|
| Decision | one common G for all prompts; trade-off between N and G at B = N·G | a different G_q per prompt within one batch |
| Information used | population-level components (prompt variance V, Ψ, K) | per-prompt pilot estimates of ψ_q, κ_q |
| Error criterion | E‖ĝ − g‖² = [G V + Ψ + K/(G−1)] / B (includes prompt sampling) | conditional variance L(G) of a fixed batch (no prompt-sampling term) |
| Extra cost | none | pilot responses (N·m) and, for score-based rules, N·m backward passes |

## 5. Score-aware greedy allocation (proposed method)

From a pilot of m responses for prompt q (k successes, score energies Q_i = ‖s_i‖²):

* **Smoothed success probability (Laplace):** p̃_q = (k+1)/(m+2). An all-failure or all-success pilot no longer gives a zero coefficient.
* **Regularized policy-score energy:** Q̃_q = (m·mean_i Q_i + τ·Q̄_batch)/(m+τ). This shrinks each prompt's energy
  toward the batch-pooled pilot mean Q̄_batch.
* **Coefficients:** ψ̃_q = κ̃_q = p̃_q(1−p̃_q)·Q̃_q. The noisy squared-mean term ‖d_q‖² is set to 0; on our reference
  data its median ratio ‖d‖²/[p(1−p)E Q] is 0.017.
* **Allocation:** greedy on the marginal gains Δ_q(G) with floor 2 and cap 16. Ties are broken by the smaller
  current count, then by a seeded random draw.

The shrinkage **τ = 2 was selected on the 16 development prompts only** (grid τ ∈ {0,…,16, ∞}; Laplace vs. Jeffreys
prior; [`tuned_hyperparameters.json`](results/adaptive/llm/llm-main-v1_tuned_hyperparameters.json)), so it is
the pre-registered primary method. τ = 0 (no shrinkage) is reported as an ablation, and τ = ∞ gives the
success-rate-only rule.

**Baselines.** Uniform counts. Midterm **threshold rule**: 8 responses if the pilot success rate is in [0.2, 0.8],
otherwise 2, restricted to {2, 4, 8}. Midterm **original plug-in**: p̂ = k/m and the diagonal-inclusive ‖d̂‖², which
is biased upward; slot-order ties. **Approximate oracle**: greedy on unbiased U-statistic ψ, κ from an
*independent* 64-response reference pool. It is a benchmark, not a bound.

Exact estimator formulas and their biases are in [`FINAL_AUDIT.md` §1](results/adaptive/FINAL_AUDIT.md).

## 6. Repository structure

```text
Project_2_Response_Allocation/
├── README.md                     this file
├── requirements.txt              pinned dependencies (versions used for the reported runs)
├── .gitignore
├── static_allocation/            Lakshanya's static-allocation code
│   ├── README.md                 notes for the static-allocation experiments
│   └── 01_static_response_allocation.ipynb   static response-allocation notebook
├── adaptive_allocation/          self-contained code root for the adaptive experiments
│   ├── README.md                 script-by-script documentation
│   ├── run_experiments.sh        full pipeline (GPU generation + CPU analysis)
│   ├── configs/
│   │   ├── main_experiment.yaml  the reported run (llm-main-v1)
│   │   └── smoke_test.yaml
│   ├── notebooks/
│   │   └── 01_response_allocation.ipynb   midterm notebook (unchanged; its cells are executed by scripts/notebook_core.py)
│   ├── scripts/                  pipeline and analysis code (see adaptive_allocation/README.md)
│   └── tests/test_math.py        13 tests: estimator unbiasedness by exact enumeration, allocation, verifier
├── results/
│   ├── adaptive/
│   │   ├── FINAL_RESULTS.md      full results report
│   │   ├── FINAL_AUDIT.md        statistical / scientific audit
│   │   ├── llm/                  main comparison, dev tuning, floor/cap ablation, estimator quality (raw + summary CSVs)
│   │   ├── pilot_cost/           pilot-cost-inclusive evaluation
│   │   ├── history_reuse/        simulated pilot reuse
│   │   ├── tables/               consolidated tables, per-prompt table, diagnostics, cost ledger
│   │   ├── audit/                paired comparisons, CIs, τ grid, uncertainty decomposition, …
│   │   ├── synthetic/            Experiment 1 (finite model) incl. notebook-reproduced midterm outputs
│   │   ├── smoke/                GPU smoke test report (policy consistency, throughput)
│   │   ├── responses/            all 18,816 generated responses + rewards (compressed JSON, 4.8 MB)
│   │   ├── logs/                 execution log and final analysis logs
│   │   └── environment.json      Python / torch / CUDA / GPU versions
│   └── static/                   Lakshanya's static-allocation results
│       ├── README.md             results documentation
│       ├── summary.csv           headline summary table
│       ├── static_t{0–4}_G{2,4,8}.npz   static runs: 5 settings × group sizes G = 2, 4, 8 (15 files)
│       ├── unequal_*.npz         unequal-allocation runs: uniform, threshold, estimated_integer,
│       │                         oracle_integer, oracle_restricted
│       ├── pilot_cost_m{2,4,6}.npz      pilot-cost runs (m = 2, 4, 6)
│       ├── counts.csv, moments.csv, exact_checks.csv, cost_ledger.csv
│       ├── revision_8v16.csv / .png, revision_budget_sweep.csv / .png, revision_prompt_sets.csv
│       ├── allocation_comparisons.png / .pdf   main comparison figure
│       ├── prompt_registry.json, fixed_batch.json, data_dictionary.json
│       ├── settings.json, runtime.json, environment.json   run config and environment
│       └── results (10).zip      archive of the above
└── figures/
    └── adaptive/                 fig1–fig9 (PNG + PDF + the CSV behind each figure)
```

## 7. Model, data and experimental setup

| Item | Value |
|---|---|
| Model | [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; frozen, fp32, eval mode |
| Dataset | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) `main/train` (7,473 problems), revision `740312add88f781978c0658806c59bc2815b9866` |
| Prompts | `np.random.default_rng(2026).permutation(7473)`: ranks 0–15 = **development** batch (only used to choose τ), ranks 16–111 = **96 evaluation prompts in 6 batches of N = 16**; no filtering on outcomes |
| Prompt format | Qwen chat template, system prompt "Please reason step by step, and put your final answer within \boxed{}." |
| Sampling | temperature 0.7, top-p 1, top-k off, repetition penalty 1.0, ≤ 512 new tokens. The checkpoint's default generation config (top-k 20, top-p 0.8, rep. 1.1) is explicitly overridden. Torch seed per chunk: `2026·1000003 + 1009·dataset_index + chunk` |
| Responses | 168 per prompt, split by index into **independent pools**: pilot 40 (idx 0–39), reference 64 (40–103), held-out evaluation 64 (104–167). Total **18,816 responses, 5,269,597 generated tokens** |
| Reward | GSM8K verifier: last `\boxed{}` → "answer is" phrase → last number; numeric normalization. Truncated responses get credit only for a completed `\boxed{}` |
| Policy score | exact per-response gradient of log π(y\|q) at T = 0.7 (response tokens incl. EOS) for the **last transformer block (`model.layers.27.*`) + final norm** (46,799,360 parameters), compressed to **16,384 dimensions** with a fixed CountSketch (seed 12345). The sketch is linear, so all estimator identities hold exactly for the sketched score. **Reported variances are of this sketched gradient, not the full-model gradient.** |
| Budgets | N = 16; fresh budget B = 64 (main); total budget C = 128 (pilot cost); pilot size m ∈ {1,…,5}; floor 2, cap 16 |
| Pilot draws | disjoint chunks of the 40-response pilot pool give 40/20/13/10/8 independent pilots per prompt for m = 1…5. Analysis seeds 2026 and 2027 re-partition the same pool, so they are **not** independent replicates |
| Evaluation | unbiased U-statistic ψ, κ from the held-out evaluation pool, checked against direct disjoint-group variance and repeated vector estimates |
| Uncertainty | batch-level SE over the 6 evaluation batches; 95 % CIs are t-intervals with df = 5; paired t-tests across batches |

## 8. Installation and hardware

Tested environment (`results/adaptive/environment.json`): Linux, Python 3.13.12, PyTorch 2.11.0+cu130 (CUDA 13.0),
Transformers 5.5.0, 2× NVIDIA RTX A5000 (24 GB).

```bash
git clone https://github.com/Asma-Alkhaldi/Project_2_Response_Allocation.git
cd Project_2_Response_Allocation
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the torch wheel for your CUDA version first if needed
```

**Hardware.**

* *Analysis-only reproduction* (sections 9.1–9.2): CPU only, under 1 GB of disk, a few minutes.
* *Full reproduction* (section 9.3): one or more CUDA GPUs with ≥ 24 GB memory. Peak use was ~18 GB per GPU at
  generation batch 168 in fp32. You also need ~10 GB of disk (6.2 GB model, 1.2 GB policy-score cache).
  On 2× RTX A5000 the generation and scoring took about 3.3 GPU-hours (≈ 1.7 h wall clock). The CPU analysis
  after that takes about 10–15 minutes.

**Model and data download** (needed only for full reproduction or the cache-based steps).
The script pins the exact revisions above:

```bash
cd adaptive_allocation
python scripts/download_assets.py      # -> adaptive_allocation/Qwen2.5-1.5B-Instruct/ and adaptive_allocation/gsm8k/
```

Sources (public, no login needed):

* Dataset: GSM8K, <https://huggingface.co/datasets/openai/gsm8k>. Only `main/train-00000-of-00001.parquet` is used.
* Model: Qwen2.5-1.5B-Instruct, <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>.

The data and model files are not stored in this repository.

If they are stored elsewhere, set `model_path` / `dataset_path` in `configs/main_experiment.yaml`.
Absolute paths are used as given; relative paths are resolved against `adaptive_allocation/`.

**Configurable locations** (environment variables, defaults in brackets):
`RA_CACHE_DIR` [`adaptive_allocation/cache`], `RA_RESULTS_DIR` [`results/adaptive`],
`RA_FIGURES_DIR` [`figures/adaptive`], `RA_LOG_DIR` [`adaptive_allocation/logs`].
Point these at a scratch folder to regenerate outputs without overwriting the committed results.

## 9. Reproducing the results

All commands are run from `adaptive_allocation/`. There are three levels:

| Level | Needs | Time | Reproduces |
|---|---|---|---|
| 9.1 Tables & figures from committed results | this repo only, CPU | < 1 min | all summary CSVs (with batch SEs) and fig1–fig9 |
| 9.2 Synthetic experiment + tests | this repo only, CPU | < 1 min | Experiment 1, the midterm Table 3 numbers, 13 unit tests |
| 9.3 Full pipeline | GPU, model + data | ~2 h wall on 2 GPUs + ~15 min CPU | everything: responses, rewards, policy scores, all LLM experiments, audit |

### 9.1 Lightweight reproduction from committed raw results (CPU, no model)

```bash
cd adaptive_allocation
export RA_RESULTS_DIR=/tmp/ra_check/results RA_FIGURES_DIR=/tmp/ra_check/figures
mkdir -p /tmp/ra_check && cp -r ../results/adaptive /tmp/ra_check/results

python scripts/run_llm_experiments.py --stage resummarize   # rebuild summary CSVs (batch-level SEs) from the raw CSVs
python scripts/generate_figures.py                          # fig1–fig9 (PNG/PDF + data CSV)
```

The rebuilt main, pilot-cost, history and floor/cap summaries and all nine figure-data CSVs should match the
committed ones (`results/adaptive/...`, `figures/adaptive/...`). Leave out the two `export`/`cp` lines to write in place.

### 9.2 Synthetic experiment and tests (CPU, no model)

```bash
python -m pytest tests -q                       # 13 passed
python scripts/verify_rewards.py                # verifier self-check (14 cases)
python scripts/run_synthetic_experiments.py     # Experiment 1 -> $RA_RESULTS_DIR/synthetic/ (~10 s)
```

`run_synthetic_experiments.py` runs the unchanged midterm notebook cells at score scales 1, 4, 8 and seeds 2026,
2027 (reproducing midterm Table 3). It then compares the new estimators against the exact conditional variance over
1,000 pilots.

### 9.3 Full reproduction (GPU)

```bash
cd adaptive_allocation
python scripts/download_assets.py
GPUS="0 1" ./run_experiments.sh                 # one generation worker per listed GPU
```

`run_experiments.sh` runs these steps (they can also be run one by one):

```bash
python scripts/inspect_environment.py                       # -> results/adaptive/environment.json
python -m pytest tests -q
python scripts/smoke_test.py --gpu 0                        # throughput, memory, sampling/gradient policy consistency

# 1. sample 168 responses per prompt, verify rewards, extract CountSketch policy scores (resumable, one worker per GPU)
python scripts/generate_responses.py --config configs/main_experiment.yaml --gpu 0 --worker 0 --num-workers 2 &
python scripts/generate_responses.py --config configs/main_experiment.yaml --gpu 1 --worker 1 --num-workers 2 &
wait
# 2. Experiment 1 (synthetic)
python scripts/run_synthetic_experiments.py
# 3. LLM experiments, CPU only from here on: tune (dev only) -> main -> pilot_cost -> history -> ablation -> hetero -> cost
python scripts/run_llm_experiments.py --config configs/main_experiment.yaml --stage all
python scripts/estimator_quality.py
python scripts/summarize_results.py --md
python scripts/audit.py                                     # paired tests, CIs, τ grid, uncertainty decomposition
python scripts/generate_figures.py
```

`generate_responses.py --stage score` re-extracts only the policy scores from cached responses.
`--stage generate` only samples.

**Re-running the analysis with your own GPU cache.** Once `adaptive_allocation/cache/` exists, steps 2–3 are
deterministic given the seeds in the config. Re-running them on the original cache reproduced the committed audit
(11 CSVs + JSON), estimator quality, summary tables, synthetic results and figures exactly (section *Validation*
below). Generated text can differ slightly across GPU types or library versions, so a new GPU run will give
statistically equivalent but not bit-identical numbers.

**Cached artifacts.**

* `results/adaptive/responses/llm-main-v1_responses.tar.gz` holds all 18,816 responses with token ids, rewards and
  verifier fields (`tar xzf … -C adaptive_allocation/cache/responses/`).
* The 1.2 GB policy-score cache (`cache/policy_scores/llm-main-v1/*.npz`, 112 files × 11 MB) is too large for Git.
  It can be regenerated from the responses with `generate_responses.py --stage score` (≈ 0.8 GPU-hours), or obtained
  from the authors on request.

### Validation performed for this release

| Check | Result |
|---|---|
| Python syntax (`py_compile`) of all scripts and tests; `bash -n run_experiments.sh` | passed |
| Notebook JSON structure (nbformat 4, 19 cells) | passed |
| Unit tests `pytest tests` | 13 passed |
| Verifier self-check | 14/14 cases |
| 9.1 `--stage resummarize` vs committed summaries (4 files) | identical |
| 9.1 `generate_figures.py` vs committed figure data (9 files) | identical |
| 9.2 synthetic experiment vs committed `synthetic_improved_estimator.csv` | identical |
| From original cache: `summarize_results.py --md`, `estimator_quality.py`, `audit.py` vs committed outputs | identical |
| From original cache: `run_llm_experiments.py --stage all` (tune, main, pilot_cost, history, ablation, hetero, cost; 9 min CPU) vs committed raw + summary CSVs | identical (only wall-clock timing columns differ); τ = 2 re-selected |
| Headline numbers in this README vs `results/adaptive/llm/llm-main-v1_main_B64_summary.csv` and `audit/paired_comparisons.csv` | match |
| GPU generation / scoring | **not re-run** (expensive; results from the original run are used) |

## 10. Main results

All values are held-out **variance relative to uniform allocation**, mean over the 6 evaluation batches
(lower is better). Detailed tables are in [`FINAL_RESULTS.md`](results/adaptive/FINAL_RESULTS.md) and the
audit in [`FINAL_AUDIT.md`](results/adaptive/FINAL_AUDIT.md).

### 10.1 Equal fresh-response budget (Experiment 2; B = 64, pilot m = 4 not charged)

| Method | Relative variance | ± batch SE | Batches better than uniform |
|---|---:|---:|---:|
| Uniform | 1.000 | – | – |
| **Proposed score-aware greedy (τ = 2, dev-selected)** | **0.914** | 0.014 | 6/6 |
| No shrinkage (τ = 0, ablation) | 0.902 | 0.020 | 6/6 |
| Success-rate only (τ = ∞) | 1.000 | 0.000 | – (exactly uniform counts) |
| Original plug-in (midterm) | 1.044 | 0.061 | 3/6 |
| Threshold rule (midterm) | 1.391 | 0.064 | 0/6 |
| Approximate oracle (benchmark) | 0.789 | 0.023 | 6/6 |

The proposed method reduces variance by **8.6 %** at an equal fresh budget: 95 % CI for the ratio **[0.878, 0.950]**,
paired t-test across batches **p = 0.0017** (≈ 0.002, df = 5). That is about 41 % of the approximate oracle's 21 % gain.
Over pilot sizes m = 1…5 the proposed method gives 0.976 / 0.948 / 0.928 / 0.914 / 0.916, with all CIs below 1.
The original plug-in is 2.53× worse than uniform at m = 1.

![Allocation comparison](figures/adaptive/fig1_llm_allocation_comparison.png)

### 10.2 Shrinkage ablation (τ)

τ = 0 beats τ = 2 by 1.2–2.5 points on the evaluation batches (post hoc). On the single development batch all
τ ∈ [0, 8] were within 0.6 % of each other, so that batch could not tell them apart. Shrinkage also flattens weights
that are already too flat: weight CV is 0.40 (τ = 2) vs 0.50 (τ = 0) vs 1.05 (reference). τ = 2 stays the primary
method; see [`fig9_tau_ablation`](figures/adaptive/fig9_tau_ablation.png) and FINAL_AUDIT §2.

### 10.3 Pilot-size ablation and pilot-cost-inclusive evaluation (Experiment 3; total C = 128 = 16 m + B_fresh)

| m | Uniform (reduced B) | Proposed (τ = 2) | τ = 0 | Original plug-in | Threshold | Approx. oracle |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.166 | 1.138 | 1.109 | 2.950 | 1.326 | 0.971 |
| 2 | 1.397 | 1.324 | 1.295 | 2.222 | 1.527 | 1.136 |
| 4 | 2.317 | 2.117 | 2.089 | 2.419 | 3.224 | 1.827 |
| 5 | 3.460 | 3.168 | 3.096 | 3.324 | 3.911 | 2.770 |

The ratio is to uniform with all 128 responses and no pilot. **When a fresh pilot is paid for every round, no practical
method beats uniform**, although the smoothed rules beat uniform at the same reduced budget. Even the oracle
benchmark is only 0.971 at m = 1, and its CI includes 1.

![Pilot cost](figures/adaptive/fig2_pilot_cost.png)

### 10.4 Simulated pilot reuse at a frozen checkpoint (Experiment 4)

One pilot is reused for H rounds. The cumulative budget is H·C and the pilot cost is amortized as 16 m / H per round.
This simulates cost amortization offline; **it is not RL training**, and the policy is the same in every round.

| m | H = 1 | H = 4 | H = 8 | H = 16 |
|---|---:|---:|---:|---:|
| 1 | 1.138 | 1.009 | 0.990 | **0.982** |
| 4 | 2.117 | 1.065 | 0.982 | **0.946** |
| 5 | 3.168 | 1.092 | 0.987 | **0.940** |

These are values for the proposed method relative to uniform C = 128. At H = 16 every pilot size gives a significant
1.8–6.0 % reduction. Whether the estimates stay useful after parameter updates was **not** tested.

![History reuse](figures/adaptive/fig6_history_reuse.png)

### 10.5 Score-energy analysis: is success rate enough?

* Out of sample, p(1−p) explains R² = 0.79 of the per-prompt variance coefficients ψ+κ, and **p(1−p)·E‖s‖² explains 0.90**.
* Score energy varies 3.8× across prompts and is anti-correlated with success (r = −0.67).
* Among 146 prompt pairs with almost the same success rate, the reference ψ+κ ratio has median 1.31 (max 3.02).
  The independent evaluation pool confirms the ordering in 70.5 % of pairs.
* A smoothed success-rate-only rule returns **exactly uniform counts** at the main budgets. This is an integer
  effect, proved in FINAL_AUDIT §4.

![Prompt heterogeneity](figures/adaptive/fig4_prompt_heterogeneity.png)

### 10.6 Gradient and variance validation

* Sampling/gradient policy consistency (smoke test): max per-token |log π_generate − log π_teacher-forced| = 8×10⁻⁵,
  with no hidden truncation.
* CountSketch norm preservation over all 18,816 responses: ‖Ss‖²/‖s‖² = 0.9999 ± 0.011 (theory √(2/D) = 0.011).
* U-statistic variance agrees with direct disjoint-group variance (fig1, right panel). The ranking of allocations
  under reference coefficients matches the held-out ranking (Spearman 0.94).
* ‖ĝ_eval − g_ref‖² matches its expectation under unbiasedness in all 6 batches. Unbiasedness of the U-statistic
  estimators is proved by exact enumeration in `tests/test_math.py`.

### 10.7 Count floor and cap ablation (Experiment 5)

The proposed estimator is insensitive to floor ∈ {2,3,4} and cap ∈ {8,16,32}: ratios change by ≤ 0.001 except where
the floor forces uniform counts. Higher floors limit the damage of the original plug-in (m = 1: 2.950 → 1.811 → 1.445).
Cap 8 removes the oracle's entire gain at C = 128. See [`fig8_floor_cap_ablation`](figures/adaptive/fig8_floor_cap_ablation.png).

### 10.8 Synthetic model (Experiment 1)

On the midterm's finite model, the notebook cells reproduce midterm Table 3 (threshold 1.43 / 1.81 / 3.93, plug-in
7.12 at scale 1). Fair tie-breaking alone fixes the m = 1 plug-in artifact (7.12 → 1.19). With smoothing, the estimated
rule tracks the exact oracle within 2–14 % and beats uniform-with-C = 128 *after* paying for the pilot at score
scales 4 and 8 (e.g. 0.691 at scale 4, m = 1; 0.508 at scale 8, m = 1). See
[`fig5_synthetic_improved_estimator`](figures/adaptive/fig5_synthetic_improved_estimator.png).

### 10.9 Statistical uncertainty

"±" values are batch-level SEs over the 6 evaluation batches, and CIs are t-intervals with df = 5. Batch-to-batch
variation is 3–5× larger than pilot noise and evaluation-pool noise (jackknife SE ≈ 0.4 %). The decomposition is in
[`audit/uncertainty_decomposition.csv`](results/adaptive/audit/uncertainty_decomposition.csv) and all paired tests are in
[`audit/paired_comparisons.csv`](results/adaptive/audit/paired_comparisons.csv). Differences that are not resolved:
τ = 0 vs τ = 2 at m = 4, plug-in vs uniform at m = 4–5, and reuse at H = 8.

## 11. Computational cost

| Quantity | Value |
|---|---|
| Prompts / generated responses | 112 / 18,816 |
| Generated tokens | 5,269,597 (mean 280 per response; 3.3 % truncated at 512 tokens) |
| Backward passes (policy scores) | 18,816 (one per response) |
| Generation | 8,547 GPU-s (2.37 GPU-h), 0.44 s/response amortized (fp32 HF `generate`, batch 168) |
| Policy-score extraction | 2,749 GPU-s (0.76 GPU-h), 0.143 s/response |
| Storage | 64 KiB per response sketch → 1.2 GB scores; responses 4.8 MB compressed |
| CPU analysis | all LLM analyses ≈ 8 min; one greedy allocation ≈ 2.3 ms per batch |

The per-round cost ledger ([`tables/llm-main-v1_cost_per_round.csv`](results/adaptive/tables/llm-main-v1_cost_per_round.csv),
[`fig7`](figures/adaptive/fig7_computational_cost.png)) shows that equal response counts are not equal compute.
Score-based pilots add N·m backward passes per round, while reward-only pilots need none. Per-round
numbers are estimates from per-response averages of this offline pipeline.

## 12. Limitations

1. **Gradient subspace.** Variances are for the CountSketch image of the last-block gradient (46.8M of 1.54B
   parameters), not the full model.
2. **One frozen checkpoint.** No RL training was performed. Pilot reuse is simulated at a fixed policy, and reuse
   across parameter updates is untested.
3. **Few independent replicates.** 6 evaluation batches (df = 5). τ was chosen on one 16-prompt development batch
   that could not tell the values apart.
4. **Approximate oracle.** The coefficients come from finite 64-response reference pools, so the oracle is a
   benchmark rather than a bound.
5. **One model and one dataset.** GSM8K train is easy for this model (mean accuracy ≈ 0.8). Harder tasks may show
   more heterogeneity.
6. **Cost model.** Timings come from an fp32 Hugging Face pipeline. An RL system using vLLM or bf16 would have a
   different ratio of generation to backward cost.
7. **Static part.** The static-allocation contribution is not in this repository yet.

## 13. References

1. Shao, Z. et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO), 2024. arXiv:2402.03300.
2. Kool, W., van Hoof, H., Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!* ICLR Deep RL Meets Structured Prediction Workshop, 2019.
3. Ahmadian, A. et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (RLOO), ACL 2024.
4. Williams, R. J. *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* Machine Learning 8, 1992.
5. Cobbe, K. et al. *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021. arXiv:2110.14168.
6. Qwen Team. *Qwen2.5 Technical Report*, 2024. arXiv:2412.15115.
7. Charikar, M., Chen, K., Farach-Colton, M. *Finding Frequent Items in Data Streams* (CountSketch), ICALP 2002.
8. Hoeffding, W. *A Class of Statistics with Asymptotically Normal Distribution* (U-statistics), Ann. Math. Statist. 19, 1948.
9. Course handout and midterm report: *Project 2: Allocating Responses Across Training Problems*, EN.601.779, Johns Hopkins University.

## 14. Generative AI usage disclosure
Claude (Anthropic), through Claude Code, was used to assist with code development, debugging, cleanup, experiment execution, and repository organization. It also helped improve the grammar, clarity, and technical documentation of `FINAL_RESULTS.md` and `FINAL_AUDIT.md`.

The research question, methodology, experimental design, and analytical decisions are the authors' own contributions. All reported results are derived from saved experimental outputs and reviewed by the author.
