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