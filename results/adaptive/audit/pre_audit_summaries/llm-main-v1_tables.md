| Method | Var/uniform (same B=64) ± SE | per batch | Var/uniform C=128 (pilot charged) | held-out L ×10³ (mean over batches) |
|---|---|---|---|---|
| Uniform | 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 2.317 | 0.714 |
| Threshold {2,4,8} (midterm) | 1.391 ± 0.023 | 1.363 / 1.546 / 1.553 / 1.387 / 1.379 / 1.120 | 3.224 | 1.006 |
| Success-rate only (smoothed p) | 1.000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 2.317 | 0.714 |
| Plug-in (original, slot-order ties) | 1.044 ± 0.015 | 1.046 / 1.058 / 1.328 / 0.966 / 0.910 / 0.956 | 2.419 | 0.762 |
| Plug-in + fair ties | 1.044 ± 0.015 | 1.046 / 1.058 / 1.328 / 0.966 / 0.910 / 0.956 | 2.419 | 0.762 |
| Smoothed, no score shrinkage (τ=0) | 0.902 ± 0.003 | 0.926 / 0.944 / 0.933 / 0.849 / 0.927 / 0.830 | 2.089 | 0.645 |
| **Improved** (smoothed + shrunk τ=2 + fair ties) | 0.914 ± 0.003 | 0.929 / 0.947 / 0.940 / 0.874 / 0.924 / 0.867 | 2.117 | 0.654 |
| Approx. oracle, {2,4,8} | 0.827 ± 0.032 | 0.903 / 0.883 / 0.874 / 0.727 / 0.844 / 0.729 | 1.915 | 0.595 |
| Approx. oracle, integers 2..16 | 0.789 ± 0.023 | 0.831 / 0.833 / 0.837 / 0.713 / 0.794 / 0.724 | 1.827 | 0.566 |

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

Pilot cost (C = 128 total; ratio to uniform with all 128 responses, no pilot. ± = SE over independent pilot draws for pilot-based methods; for the oracle rows ± = SE of the batch mean, i.e. batch-to-batch dispersion):

| m | B_fresh | Uniform (reduced B) | Threshold {2,4,8} (midterm) | Success-rate only (smoothed p) | Plug-in (original, slot-order ties) | Improved (smoothed + shrunk τ=2 + fair ties) | Approx. oracle, integers 2..16 | Approx. oracle, {2,4,8} |
|---|---|---|---|---|---|---|---|---|
| 0 | 128 | 1.000 | — | — | — | — | 0.852 ± 0.019 | 1.000 |
| 1 | 112 | 1.166 ± 0.000 | 1.326 | 1.166 | 2.950 ± 0.042 | 1.138 ± 0.001 | 0.971 ± 0.018 | 1.068 ± 0.009 |
| 2 | 96 | 1.397 ± 0.001 | 1.527 ± 0.009 | 1.397 | 2.222 ± 0.046 | 1.324 ± 0.002 | 1.136 ± 0.023 | 1.222 ± 0.028 |
| 3 | 80 | 1.743 ± 0.002 | 1.957 ± 0.029 | 1.743 | 2.159 ± 0.043 | 1.617 ± 0.004 | 1.397 ± 0.038 | 1.485 ± 0.029 |
| 4 | 64 | 2.317 ± 0.003 | 3.224 ± 0.052 | 2.317 | 2.419 ± 0.036 | 2.117 ± 0.007 | 1.827 ± 0.052 | 1.915 ± 0.073 |
| 5 | 48 | 3.460 ± 0.009 | 3.911 ± 0.062 | 3.460 | 3.324 ± 0.023 | 3.168 ± 0.013 | 2.770 ± 0.097 | 2.942 ± 0.125 |

Same pilot sizes, ratio to uniform at the SAME reduced fresh budget (isolates allocation quality from pilot cost):

| m | Threshold {2,4,8} (midterm) | Success-rate only (smoothed p) | Plug-in (original, slot-order ties) | Improved (smoothed + shrunk τ=2 + fair ties) | Approx. oracle, integers 2..16 | Approx. oracle, {2,4,8} |
|---|---|---|---|---|---|---|
| 1 | 1.138 | 1.000 | 2.531 | 0.976 | 0.833 | 0.916 |
| 2 | 1.093 | 1.000 | 1.591 | 0.948 | 0.814 | 0.875 |
| 3 | 1.123 | 1.000 | 1.238 | 0.928 | 0.802 | 0.852 |
| 4 | 1.391 | 1.000 | 1.044 | 0.914 | 0.789 | 0.827 |
| 5 | 1.131 | 1.000 | 0.961 | 0.916 | 0.801 | 0.850 |

Historical reuse — Improved (smoothed + shrunk τ=2 + fair ties): mean per-round variance / uniform C=128 (rows m, columns H)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 1.138 ± 0.001 | 1.048 ± 0.001 | 1.009 ± 0.001 | 0.990 ± 0.001 | 0.982 ± 0.001 |
| 2 | 1.324 ± 0.002 | 1.104 ± 0.002 | 1.020 ± 0.002 | 0.984 ± 0.001 | 0.966 ± 0.001 |
| 3 | 1.617 ± 0.004 | 1.181 ± 0.003 | 1.038 ± 0.002 | 0.981 ± 0.002 | 0.954 ± 0.002 |
| 4 | 2.117 ± 0.007 | 1.278 ± 0.003 | 1.065 ± 0.003 | 0.982 ± 0.002 | 0.946 ± 0.002 |
| 5 | 3.168 ± 0.013 | 1.395 ± 0.004 | 1.092 ± 0.003 | 0.987 ± 0.003 | 0.940 ± 0.003 |

Historical reuse — Approx. oracle, integers 2..16: mean per-round variance / uniform C=128 (rows m, columns H)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 0.971 | 0.906 | 0.876 | 0.863 | 0.858 |
| 2 | 1.136 | 0.971 | 0.906 | 0.876 | 0.863 |
| 3 | 1.397 | 1.046 | 0.935 | 0.888 | 0.870 |
| 4 | 1.827 | 1.136 | 0.971 | 0.906 | 0.876 |
| 5 | 2.770 | 1.252 | 1.012 | 0.919 | 0.882 |

Historical reuse — Plug-in (original, slot-order ties): mean per-round variance / uniform C=128 (rows m, columns H)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 2.950 ± 0.042 | 2.900 ± 0.043 | 2.879 ± 0.043 | 2.869 ± 0.043 | 2.863 ± 0.043 |
| 2 | 2.222 ± 0.046 | 2.053 ± 0.047 | 1.989 ± 0.048 | 1.960 ± 0.049 | 1.946 ± 0.049 |
| 3 | 2.159 ± 0.043 | 1.788 ± 0.047 | 1.672 ± 0.048 | 1.622 ± 0.049 | 1.600 ± 0.049 |
| 4 | 2.419 ± 0.036 | 1.675 ± 0.042 | 1.491 ± 0.044 | 1.419 ± 0.045 | 1.389 ± 0.045 |
| 5 | 3.324 ± 0.023 | 1.666 ± 0.032 | 1.398 ± 0.034 | 1.302 ± 0.035 | 1.262 ± 0.035 |

Historical reuse — Success-rate only (smoothed p): mean per-round variance / uniform C=128 (rows m, columns H)

| m | H=1 | H=2 | H=4 | H=8 | H=16 |
|---|---|---|---|---|---|
| 1 | 1.166 | 1.084 ± 0.001 | 1.043 ± 0.000 | 1.021 ± 0.000 | 1.010 ± 0.000 |
| 2 | 1.397 | 1.166 | 1.069 ± 0.001 | 1.034 ± 0.001 | 1.017 ± 0.000 |
| 3 | 1.743 | 1.227 ± 0.003 | 1.089 ± 0.002 | 1.024 ± 0.002 | 0.998 ± 0.002 |
| 4 | 2.317 | 1.337 ± 0.004 | 1.120 ± 0.003 | 1.033 ± 0.002 | 0.991 ± 0.003 |
| 5 | 3.460 | 1.463 ± 0.004 | 1.146 ± 0.003 | 1.038 ± 0.003 | 0.990 ± 0.003 |

Floor/cap ablation — Improved (smoothed + shrunk τ=2 + fair ties) (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | infeasible/— | 1.138 | 1.325 | 1.617 | 2.117 | 3.168 |
| 2, 16 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.117 | 3.168 |
| 2, 32 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.117 | 3.168 |
| 3, 8 | infeasible/— | 1.138 | 1.325 | 1.617 | 2.117 | 3.460 |
| 3, 16 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.117 | 3.460 |
| 3, 32 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.117 | 3.460 |
| 4, 8 | infeasible/— | 1.138 | 1.325 | 1.617 | 2.317 | infeasible/— |
| 4, 16 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.317 | infeasible/— |
| 4, 32 | infeasible/— | 1.138 | 1.324 | 1.617 | 2.317 | infeasible/— |

Floor/cap ablation — Approx. oracle, integers 2..16 (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | 1.000 | 1.048 | 1.210 | 1.421 | 1.830 | 2.770 |
| 2, 16 | 0.852 | 0.971 | 1.136 | 1.397 | 1.827 | 2.770 |
| 2, 32 | 0.848 | 0.978 | 1.136 | 1.397 | 1.827 | 2.770 |
| 3, 8 | 1.000 | 1.045 | 1.158 | 1.409 | 1.916 | 3.460 |
| 3, 16 | 0.799 | 0.927 | 1.100 | 1.387 | 1.916 | 3.460 |
| 3, 32 | 0.797 | 0.925 | 1.100 | 1.387 | 1.916 | 3.460 |
| 4, 8 | 1.000 | 1.042 | 1.169 | 1.465 | 2.317 | infeasible/— |
| 4, 16 | 0.794 | 0.929 | 1.129 | 1.462 | 2.317 | infeasible/— |
| 4, 32 | 0.792 | 0.929 | 1.129 | 1.462 | 2.317 | infeasible/— |

Floor/cap ablation — Plug-in (original, slot-order ties) (ratio to uniform C=128 floor 2; rows floor,cap; columns m)

| floor, cap | m=0 | m=1 | m=2 | m=3 | m=4 | m=5 |
|---|---|---|---|---|---|---|
| 2, 8 | infeasible/— | 2.254 | 2.221 | 2.159 | 2.419 | 3.324 |
| 2, 16 | infeasible/— | 2.950 | 2.222 | 2.159 | 2.419 | 3.324 |
| 2, 32 | infeasible/— | 2.950 | 2.222 | 2.159 | 2.419 | 3.324 |
| 3, 8 | infeasible/— | 1.672 | 1.630 | 1.768 | 2.170 | 3.460 |
| 3, 16 | infeasible/— | 1.811 | 1.629 | 1.768 | 2.170 | 3.460 |
| 3, 32 | infeasible/— | 1.811 | 1.629 | 1.768 | 2.170 | 3.460 |
| 4, 8 | infeasible/— | 1.423 | 1.445 | 1.660 | 2.317 | infeasible/— |
| 4, 16 | infeasible/— | 1.445 | 1.445 | 1.660 | 2.317 | infeasible/— |
| 4, 32 | infeasible/— | 1.445 | 1.445 | 1.660 | 2.317 | infeasible/— |