# Figures

`adaptive/` has fig1–fig9 of the adaptive-allocation experiments, made by
`adaptive_allocation/scripts/generate_figures.py`. Each figure is saved as PNG, PDF and the CSV behind it (`*_data.csv`).
Descriptions are in [`results/adaptive/FINAL_RESULTS.md`](../results/adaptive/FINAL_RESULTS.md) (figure table).

| Figure | Content |
|---|---|
| fig1_llm_allocation_comparison | variance / uniform at B = 64 for all methods; U-statistic vs direct variance |
| fig2_pilot_cost | pilot-cost-inclusive comparison at C = 128 |
| fig3_per_prompt_allocation | counts by success rate and score energy |
| fig4_prompt_heterogeneity | success rate vs score energy; out-of-sample R² |
| fig5_synthetic_improved_estimator | Experiment 1 (finite model) |
| fig6_history_reuse | simulated pilot reuse over H rounds (frozen policy) |
| fig7_computational_cost | per-round GPU-seconds and backward passes |
| fig8_floor_cap_ablation | floor/cap ablation |
| fig9_tau_ablation | shrinkage τ ablation (evaluation and dev) |
