# Primary M6

Every count below is copied from `experiments/results/m6_sumitomo_final/report.yaml`. That file records commit `d054a38`, the code that ran the evaluation. Tag `m6-primary` is the commit that stores the report. A learned cell is the median seed's `n_pass_feasible/n_feasible`. A classical or oracle cell is `n_pass_feasible/n_feasible`. The same fields are exported to `paper/tables/feasible_success.csv`.

| Method | In-distribution | Held-out interior | Extrap. low | Extrap. high | Held-out specs |
|---|---:|---:|---:|---:|---:|
| Graded | 521/601 | 580/655 | 432/442 | 106/150 | 436/506 |
| Pass/fail | 514/601 | 564/655 | 434/442 | 96/150 | 434/506 |
| B3-fixed | 481/601 | 557/655 | 429/442 | 107/150 | 393/506 |
| B5 | 318/601 | 279/655 | 346/442 | 53/150 | 274/506 |
| B2 | 314/601 | 329/655 | 424/442 | 22/150 | 262/506 |
| B6 | 66/601 | 57/655 | 146/442 | 0/150 | 36/506 |
| reference: ultimate-gain method, not applicable to positioning servos | 0/601 | 0/655 | 0/442 | 0/150 | 0/506 |
| Oracle | 601/601 | 655/655 | 442/442 | 150/150 | 506/506 |

Graded's in-distribution median seed is 3: 521 of 601, saved median_feasible 0.8668885191347754, case-bootstrap interval 0.8419301164725458 to 0.8935108153078203. All-cases median_all is 0.522 (522/1000). The oracle passes every tagged-feasible case. All-cases, envelope, violations, integral action, noise, and infeasible-tag passes are in `paper/tables/`, from the fields of the same report. Declared paired differences are `splits.<split>.paired`.

Vector figures drawn from saved series, without scoring: `paper/figures/m6_violations.pdf` (in-distribution `breakdown_median_seed`), `paper/figures/m6_noise.pdf` (`noise`), `paper/figures/m6_learning_curves.pdf` (the saved `eval.csv` files). Approved PNGs stay in `figures/`.

## Post-hoc

Exact McNemar p-values use `only_left` and `only_right`. Holm uses all 15 comparisons. These post-hoc tests were not in the pre-declared protocol. The same rows are `post_hoc.paired` in the report and `paper/tables/paired.csv`.

| Split | Comparison | Only graded | Only other | McNemar p | Holm p |
|---|---|---:|---:|---:|---:|
| In-distribution | graded_vs_b3 | 43 | 10 | 5.55e-06 | 2.78e-05 |
| In-distribution | graded_vs_b2 | 218 | 11 | 4.35e-51 | 4.79e-50 |
| In-distribution | graded_vs_b5 | 207 | 4 | 4.97e-56 | 6.46e-55 |
| Held-out interior | graded_vs_b3 | 51 | 15 | 1.01e-05 | 4.04e-05 |
| Held-out interior | graded_vs_b2 | 257 | 6 | 5.99e-68 | 8.39e-67 |
| Held-out interior | graded_vs_b5 | 306 | 5 | 1.14e-83 | 1.72e-82 |
| Extrapolation low | graded_vs_b3 | 3 | 6 | 0.508 | 1 |
| Extrapolation low | graded_vs_b2 | 11 | 3 | 0.0574 | 0.172 |
| Extrapolation low | graded_vs_b5 | 90 | 4 | 3.22e-22 | 2.58e-21 |
| Extrapolation high | graded_vs_b3 | 13 | 14 | 1 | 1 |
| Extrapolation high | graded_vs_b2 | 87 | 3 | 1.96e-22 | 1.77e-21 |
| Extrapolation high | graded_vs_b5 | 61 | 8 | 3.24e-11 | 2.27e-10 |
| Held-out specs | graded_vs_b3 | 43 | 4 | 2.78e-09 | 1.67e-08 |
| Held-out specs | graded_vs_b2 | 174 | 0 | 8.35e-53 | 1e-51 |
| Held-out specs | graded_vs_b5 | 166 | 4 | 4.6e-44 | 4.6e-43 |

## B3-fixed

B3-fixed replaces recorded B3 as the hand-shaped comparison. Recorded B3 paid a fixed -10 for an unstable or diverged gain. That value sits above about 69% of stable-but-poor responses, and B3 has no steady-state term. B3-fixed caps four dense terms at 10, adds steady-state error, and scores a failed run at -(4*10)-1. The winner is the default setting, every weight 1. The report is `experiments/results/m6_b3_fixed/report.yaml`, commit `2bd2a15`.

On the median seed, the unstable share is zero on every test split. Recorded B3's median seed was unstable on 4.5% of in-distribution cases, 3.6% of held-out interior cases, 6.0% of heavy-extrapolation cases, and 9.2% of held-out-spec cases. Oracle-feasible success stayed within 0.02 of recorded B3 on four splits. On the held-out interior it rose from 0.831 to 0.850. The correction removed the instability and did not close the gap with graded.

Steady-state misses on non-diverged runs, recorded B3 then B3-fixed: in-distribution 0.081 to 0.031, held-out interior 0.061 to 0.015, extrapolation low 0 to 0, extrapolation high 0.167 to 0.028, held-out specs 0.127 to 0.017.

Graded minus B3-fixed, oracle-feasible cases. Each matched line is one seed index. The hierarchical interval resamples seeds and then cases, 1,000 times, seed 401. McNemar and Holm use the median-performing seed. This Holm family is these 15 comparisons. The recorded-B3 family is unchanged.

- In-distribution: seeds +0.052, +0.082, +0.082, +0.077, +0.055. Hierarchical +0.069 (+0.047 to +0.091). Median-seed McNemar 4.69e-08, Holm 2.34e-07.
- Held-out interior: seeds +0.037, +0.047, +0.035, +0.072, +0.027. Hierarchical +0.044 (+0.025 to +0.065). Median-seed McNemar 0.00219, Holm 0.00876.
- Extrapolation low: seeds +0.036, +0.002, +0.002, +0.018, +0.009. Hierarchical +0.014 (+0.001 to +0.029). Median-seed McNemar 0.549, Holm 1.
- Extrapolation high: seeds -0.160, +0.040, -0.073, +0.120, -0.007. Hierarchical -0.016 (-0.116 to +0.077). Median-seed McNemar 1, Holm 1.
- Held-out specs: seeds +0.065, +0.079, +0.089, +0.047, +0.093. Hierarchical +0.075 (+0.050 to +0.101). Median-seed McNemar 2.61e-12, Holm 1.83e-11.


B1 is a reference from the ultimate-gain method. It is not applicable to positioning servos. On the ideal linear plant at nominal load, those gains give 82% overshoot and never settle within 2 s, and they are unstable at the maximum load. The B1 counts above are unchanged.

## Limitations

- Bit-exact reproducibility is per machine.
- The simulator's current-lag discretization differs slightly from the stability model. An independent check found 0.07% pass/fail flips.
- i_applied ignores the lag and the voltage limit.
- The voltage limit is an on/off cutoff.
- The held-out load gaps are narrow, and the held-out spec box lies inside the training ranges.

Not computed, because the per-case results were not saved:

- Two-panel success-versus-load figure. Per-case pass vectors were not saved.
- Oracle-feasible success by torque direction, torque size, and rise-time tertile for graded, B3, and B2. Per-case pass vectors were not saved.
- Heavy-extrapolation comparison of graded seed 0 with seeds 1-4. Per-case gains and violation flags were not saved.
