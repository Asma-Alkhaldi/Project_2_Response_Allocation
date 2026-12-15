# Execution log (Asma — adaptive allocation, final project)

All times local (EST), 2026-12-02.

## 14:19 Environment inspection
- 10x RTX A5000 (24 GB), shared; no scheduler; CUDA_VISIBLE_DEVICES unset.
- GPU 2 idle (13 MiB), GPU 0 ~0.6 GB / 8% util (graphics procs); GPUs 1,3-9 busy with other users' jobs
  (names omitted). **Decision: use only GPU 2 and GPU 0.** Never touched other processes.
- Python 3.13 (miniconda base), torch 2.11+cu130, transformers 5.5. Missing matplotlib/scipy/pyarrow/pypdf/pytest
  -> created project-local venv `.venv` (--system-site-packages); nothing installed system-wide.
- Model generation_config.json defaults: top_k=20, top_p=0.8, repetition_penalty=1.1 -> overridden explicitly
  (top_k=0, top_p=1, rep=1.0, T=0.7) so the sampling policy is exactly softmax(logits/0.7).

## 14:20-14:25 Reading
- Midterm report (13 pp.) and original notebook read; notebook had no saved outputs.
- Reused notebook cells by exec from the .ipynb (notebook untouched): scripts/notebook_core.py.

## 14:26 Smoke test (GPU 2) — results/smoke/smoke_report.json
- fp32 model 6.2 GB. Generation batch 64: 654 tok/s, 2.2 resp/s, mean 293 tokens, peak 9.5 GB.
- Policy consistency: max |log pi_gen - log pi_teacher-forced| per token = 8e-5; no -inf in processed scores
  (no hidden truncation); total-variation x2 between distributions 1.8e-5.
- Score extraction: 0.149 s/response (6.7/s), peak 8.3 GB; reproducibility max abs diff 2.7e-5;
  all finite; parameters unchanged; CountSketch ||Ss||^2/||s||^2 in [0.976, 1.028].
- Storage: 64 KB per response (16384 fp32).

## 14:28 Launched main generation (configs/main_experiment.yaml, run llm-main-v1)
- worker 0 -> GPU 2, worker 1 -> GPU 0, 32 prompts each, 168 responses/prompt (batch 168).
- 64 prompts (16 dev + 48 eval = 3 batches of N=16), 10,752 responses total. Expected ~65 min.
- Config change vs. prompt suggestion: gen_batch_size 168 (throughput), fp32 weights for both sampling and
  gradients (exact policy consistency; fp32 statistics).

## 14:30 Tests: tests/test_math.py — 13 passed.
## 14:34 Experiment 1 (synthetic) done: results/synthetic/ (13 s). Notebook reproduction matches midterm Table 3.
- 15:03 config change: n_eval_prompts 48 -> 96 (3 extra batches, same permutation; queued after current workers).
Wed Dec  2 03:29:26 PM EST 2026 extension launch (ranks 64-111) worker0->GPU2 worker1->GPU0
- 15:30 first 64 prompts done (10,752 responses). Rescored shards with verifier v2. Interim analysis on eval batches 0-2.

## Analysis milestones
- 14:45 dev batch complete -> hyperparameter tuning on dev only (tau in {0,..,16,inf}, prior {Laplace, Jeffreys}):
  selected tau=2, Laplace (dev ratio 0.988). results/llm/llm-main-v1_tuned_hyperparameters.json
- 14:59 eval batch 0 complete -> first full end-to-end real-LLM result (main, pilot cost, history, hetero, cost).
- 15:00 verifier change (before any final analysis): truncated responses only earn reward via a completed \boxed{}
  (manual inspection found spurious last-number matches on cut-off responses). Loader re-verifies from text.
- 15:30 interim analysis on eval batches 0-2 (logs/analysis_interim_3batches.log), ablation on 0-2.
- 15:40 estimator-quality diagnostic (scripts/estimator_quality.py).
- Debugging notes: success-rate-only allocation == uniform at every m was checked by hand (it is optimal under
  weights within a factor < ~1.8; not a bug). plugin_orig == plugin_fair on LLM data: no exact ties occur.

## Errors / resolutions
- PDF reader missing (poppler) -> pypdf text extraction in venv.
- Notebook writes into REPO_ROOT/results/RUN_NAME relative to cwd -> notebook_core execs it with cwd=cache/nbcore_scratch
  (or results/synthetic for Experiment 1) so the original results directory convention is kept and nothing is overwritten.
- No OOM occurred at generation batch 168 (peak ~18 GB on 24 GB cards).
- 16:07 extension done: 112 prompts (16 dev + 96 eval), 18,816 responses. Final analysis started.
- 16:15 final analysis, figures, tables done.
- 16:16 final pipeline done (logs/analysis_final.log); figures regenerated; FINAL_RESULTS.md written from
  results/tables/llm-main-v1_tables.md (tables pasted programmatically, no hand transcription).
- Tests re-run at end: 13 passed.

## Remaining / not done
- Changing-checkpoint reuse/refresh study: no compatible checkpoints available; training out of scope.
- Empirical-Bayes Beta prior for p (identified as the main remaining estimator improvement) — not run.
- Additional datasets / models — not run.

## 2026-12-02 — final scientific audit (prompt2.md)
- No new generation/gradient extraction; everything recomputed from cache/ by scripts/audit.py -> results/audit/.
- Pre-audit summaries and FINAL_RESULTS.md copied to results/audit/pre_audit_summaries/.
- run_llm_experiments.py: summaries now report batch-level SE (6 batches) as primary ±, pilot SE from seed 2026 only
  (`*_se_pilot`); new `--stage resummarize` recomputes summaries from the unchanged raw CSVs.
- summarize_results.py: fixed "L ×10³" header bug (printed L/1e3), added τ=0 column to pilot-cost table.
- generate_figures.py: 95% t-interval error bars, unit labels, reuse labelled as simulated amortisation, new fig9_tau_ablation.
- FINAL_AUDIT.md written; FINAL_RESULTS.md rebuilt with corrected claims (see FINAL_AUDIT.md §0). Tests: 13 passed.
