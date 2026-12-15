#!/usr/bin/env bash
# Runs the whole pipeline. Generation can be restarted: prompts already in cache/ are skipped.
# GPUS: which GPUs to use, one generation worker per GPU, e.g.  GPUS="0 1" ./run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
GPUS=(${GPUS:-0})
CFG=configs/main_experiment.yaml
mkdir -p logs

$PY scripts/inspect_environment.py > /dev/null
$PY -m pytest tests -q
$PY scripts/smoke_test.py --gpu "${GPUS[0]}"

# 1. sample responses, rewards and policy scores
n=${#GPUS[@]}; pids=()
for i in "${!GPUS[@]}"; do
  $PY scripts/generate_responses.py --config $CFG --gpu "${GPUS[$i]}" --worker "$i" --num-workers "$n" \
      > "logs/generate_worker$i.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

# 2. synthetic experiment (finite model from the notebook)
$PY scripts/run_synthetic_experiments.py

# 3. LLM experiments (CPU only from here on)
$PY scripts/run_llm_experiments.py --config $CFG --stage all
$PY scripts/estimator_quality.py
$PY scripts/summarize_results.py --md
$PY scripts/audit.py
$PY scripts/generate_figures.py
