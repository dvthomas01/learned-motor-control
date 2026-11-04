# Primary M6

Every count below is copied from `experiments/results/m6_sumitomo_final/report.yaml`. That file records commit `d054a38`, the code that ran the evaluation. Tag `m6-primary` is the commit that stores the report. A learned cell is the median seed's `n_pass_feasible/n_feasible`. A classical or oracle cell is `n_pass_feasible/n_feasible`. The same fields are exported to `paper/tables/feasible_success.csv`.

| Method | In-distribution | Held-out interior | Extrap. low | Extrap. high | Held-out specs |
|---|---:|---:|---:|---:|---:|
| Graded | 521/601 | 580/655 | 432/442 | 106/150 | 436/506 |
| Pass/fail | 514/601 | 564/655 | 434/442 | 96/150 | 434/506 |
| B3 | 488/601 | 544/655 | 435/442 | 107/150 | 397/506 |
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
