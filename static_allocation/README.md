# Static response allocation (Lakshanya Ananda Murugan)
Part of *Project 2: Allocating Responses Across Training Problems* (with Asma Alkhaldi)

This notebook studies **static response allocation** for LLM policy gradients. With a fixed budget of `B = N × G` responses, should we sample many prompts with few responses each, or few prompts with many?

The error of a static split is

```
E(N, G) = [ G·V + Ψ + K/(G−1) ] / B
```

- **V** is between-prompt variance. It is multiplied by G, so it penalises having few prompts.
- **Ψ** is single-response noise. It is the same for every split, so it never changes the ranking.
- **K** is the finite-group correction from the leave-one-out baseline. It is divided by G−1, so it penalises having few responses per prompt.

The best split therefore depends only on **K/V**:
- `(32, 2)` wins if K/V < 3,
- `(16, 4)` wins if 3 < K/V < 21,
- `(8, 8)` wins if K/V > 21.

---

## Requirements

| Part | Needs |
|---|---|
| Finite-model sections | Python 3.10+, `numpy`, `pandas`, `matplotlib`, CPU (about 1 minute) |
| LLM data generation | `torch`, `transformers`, `datasets`, `math-verify`, CUDA GPU (a Colab T4 is enough; about 1 hour) |
| LLM analysis | CPU (about 1–2 minutes), plus the saved `.npz` files |

```bash
pip install numpy pandas matplotlib torch transformers datasets math-verify
```

---

## Notebook structure

### Part 1: Original study (CPU)

| Section | What it does |
|---|---|
| **Settings** | Seed, base success rates `[0.01, 0.25, 0.25, 0.50]`, score scale 4, five policy settings θ, budgets. Creates `results/<RUN_NAME>/`. |
| **Finite policy and leave-one-out estimate** | Four prompt types q001–q004 with `p_q = sigmoid(a_qᵀθ + b_q)` and score `s = a_q(r − p_q)`. Defines exact `d_q`, `ψ_q`, `κ_q` and the leave-one-out estimator. |
| **Exact checks** | Enumerates every possible response sequence to confirm that the estimator is unbiased and that its variance equals `ψ/G + κ/(G(G−1))`. |
| **Static allocation** | At each θ, compares G = 2, 4, 8 at B = 64: exact error versus 20,000 Monte Carlo repetitions. |
| **Exact count assignment / Unequal allocation / Pilot cost** | Handout baselines for unequal allocation (used in the joint report). |
| **Figures and saved records** | Writes `summary.csv`, the figures and `data_dictionary.json`. |

### Part 2: Extended static analysis

| Cell | Hardware | What it does |
|---|---|---|
| **Helpers** | CPU | Exact static error and a Monte Carlo simulator for any finite prompt set. Adds two more settings, θ = (2.5, 0) and (1, 6), for seven in total. |
| **Change 1: larger budgets** | CPU | B = 64, 128, 256 with G = 2–32. Shows that a bigger budget scales every error equally, so the best G does not change. |
| **Change 3: when (8,8) is favored** | CPU | Shows that `(8, 8)` needs K/V > 21, equivalently `G_cont = 1 + sqrt(K/V) > 5.6`, and that the error curve is flat near its optimum. |
| **Change 4: prompt sets (synthetic)** | CPU | Default, *diverse* (high V) and *homogeneous* (low V) prompt sets. Each lands in a different regime of the rule. |
| **LLM data generation** | **GPU** | Samples two independent pools of 32 responses per prompt, grades them, computes sketched score vectors and saves `q###.npz` per prompt. |
| **LLM analysis** | CPU | Estimates V, Ψ, K; corrects for finite-pool resampling; runs the budget sweep; reports V per dataset. |

---

## How to run

### 1. Finite-model experiments
1. In **Settings**, set a new `RUN_NAME`. The cell refuses to overwrite an existing results folder.
2. Run every cell down to the end of **Change 4 (synthetic)**.
3. Outputs go to `results/<RUN_NAME>/`.

### 2. LLM experiment
1. Switch to a GPU runtime (Colab: Runtime → Change runtime type → T4 GPU).
2. In the **LLM data generation** cell, choose a dataset:

   | Setting | Prompts | Use |
   |---|---|---|
   | `DATASET = 'gsm8k'`, `N_PROMPTS = 24` | 24 GSM8K | Original setup |
   | `DATASET = 'mixed'`, `N_PROMPTS = 48` | 24 GSM8K + 24 MATH-500 (levels 1–5) | Configuration in the report |

3. Run the cell. It writes to `llm_data_<DATASET>_<N_PROMPTS>x32/`. It is **resumable**: prompts already saved are skipped, so you can re-run it after a disconnect.
4. In the **LLM analysis** cell, set `DATA_DIR` to that folder and run it.

> **Colab:** everything under `/content` is deleted when the session ends. Back up the data:
> ```python
> from google.colab import drive; drive.mount('/content/drive')
> !cp -r /content/llm_data_mixed_48x32 /content/drive/MyDrive/
> ```

### 3. Download the results
The last cell zips `results/` and the LLM analysis outputs into `results.zip`.

---

## LLM setup

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, frozen (no training) |
| Sampling | Temperature 1.0, no top-p, top-k or repetition penalty, so responses are exact policy samples |
| Max new tokens | 300 (GSM8K), 512 (mixed) |
| Prompt | Problem + "Please reason step by step, and put your final answer within `\boxed{}`." |
| Reward | 1 if the last `\boxed{}` answer matches the gold answer (numeric match, then string normalisation, then `math-verify`), else 0 |
| Score vector | Gradient of the response log-probability over the last 2 transformer blocks and final norm (93.6M parameters), compressed by CountSketch to 8,192 dimensions (fixed seed 12345) |
| Pools | Two independent pools of 32 responses per prompt. The **reference** pool estimates V, Ψ, K; the **held-out** pool measures error. |
| Resampling | 2,000 gradient estimates per (B, G); prompts and responses drawn uniformly with replacement |

### Why the analysis has two predictions
Resampling from a finite pool of 32 responses changes the error model in two ways:
1. Each prompt's pool gradient is itself an estimate, so the effective between-prompt variance is about **V + Ψ/32**.
2. The reference-pool target differs from the held-out pool's mean, which adds a constant **‖g_pool − g_ref‖²** to every split.

The analysis reports both:
- **`pred_true_policy`**: what fresh policy samples would give.
- **`pred_pool`**: the exact prediction for the resampling procedure. Centring scores within each prompt gives the exact moments of the resampled population.

The z-score columns check that prediction and measurement agree.

---

## Main results

| Experiment | Finding |
|---|---|
| Finite model, 7 settings | K/V between 2.67 and 4.43; the predicted winner matches simulation at every setting; `(8, 8)` never wins |
| Larger budgets | Best G identical at B = 64, 128, 256 for every θ; 5 of 105 configurations beyond 2 SE (chance level) |
| Synthetic prompt sets | Diverse set: K/V = 2.01, `(32, 2)` best. Homogeneous set: K/V ≈ 7.9×10⁴, G = 16 best |
| LLM, mixed 48 prompts | All 12 (B, G) configurations agree within 1.7 SE; `(8, 8)` beats `(16, 4)` by 4.6% (K/V = 31.2 in the pool); V = −87 ± 106 against Ψ ≈ 40,800, so between-prompt variance is undetectable |

---

## Reproducibility
- The finite-model results are deterministic for a given `SEED` (the report uses 2027).
- LLM sampling is stochastic, so a re-run gives slightly different numbers. Prompt selection and the CountSketch map are seeded.
- Budgets are matched by response count, not tokens or GPU time.
