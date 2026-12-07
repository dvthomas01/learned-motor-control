# Experiment log

One entry per training or evaluation run, including failed runs. Newest first.

Template:

```
## 2026-11-04  M6 primary
- Commit: d054a38
- Config: configs/plant_sumitomo_final.yaml, splits experiments/splits/sumitomo_final, tags experiments/results/oracle_tags_sumitomo_final
- Question: How do the frozen methods score on the test splits?
- Result: /Users/damithomas/Documents/MEng Research/Learned Motor Control/experiments/results/m6_sumitomo_final/report.yaml
- Next step: See the M6 report.

## YYYY-MM-DD  short title
- Commit:
- Config:
- Seeds:
- Question:
- Result:
- Next step:
```

## 2026-11-29  Declared: B1 substep follow-up study (not yet run)
- Agent: claude-code:lead
- Commit: this entry is committed before the study runs. The run uses a new script, scripts/part_b/b1_substeps_followup.py, committed before it runs on a clean tree; the run gets its own entry.
- Config: configs/plant_sumitomo_final.yaml, configs/part_b/adaptive.yaml, after the transfer term, payload rule, and impact grid changes are merged.
- Seeds and cases: the same seeds and generators as the first study, regenerated under the final samplers (the impact sampler change can change the random stream, so individual cases may differ): xcheck's make_cases(500, 20261129) with its gain schedules, and make_cases(200, 20261136) with backlash uniform on [2, 4] arcmin. 700 cases. The 1 arcmin re-run of all 700 schedules is reported for Part A's limitations only and does not enter the rule.
- Question: the smallest Part B substep count whose pass/fail matches a 160-substep reference.
- Rule, declared by Dami 2026-11-29 before running: compare 10, 20, 40, and 80 substeps against 160. Choose the smallest count whose flip rate against 160 is at most 0.5% in every backlash bin with at least 50 cases. For every flipped case, report how far it was from its pass threshold. Report the table and timing, then wait for Dami's approval before changing the default.
- Definitions, added by the lead before running (they pin down the rule, they don't change it):
  - Bins: backlash in arcmin [0, 1), [1, 2), [2, 3), [3, 4], the last closed. A bin with fewer than 50 cases is reported but does not enter the rule. At about 90 cases a bin allows 0 flips; at about 320 it allows 1.
  - Pass/fail: section 5.1 via episode_outcome (divergence and unsettled first, then the envelope or the holding rule, then per-segment linear stability; the certificate is not part of it), from the main simulator only. A flip is a case whose pass/fail at S substeps differs from its pass/fail at 160.
  - Distance from the pass threshold, for every flipped case, at both the S run and the 160 run: the signed normalized margin of each criterion, (limit - measured) / limit for rise time, settling time, steady-state error, hold peak, and recovery time, and (OS_max - OS) / max(OS_max, 0.01) for overshoot, with the criterion that changed named. Positive means inside the limit. A flip caused by divergence, an unsettled run, or linear stability is reported by that name instead.
  - Fallback: if none of 10, 20, 40, or 80 meets the rule, report it, keep 10, and ask Dami.
- Result: pending.
- Next: implement and merge the B1 revision, write and commit the follow-up script, run it.

## 2026-11-29  B1 substep study (backlash resolution)
- Agent: claude-code:lead
- Commit: 5308057  (clean tree: yes)
- Config: configs/plant_sumitomo_final.yaml, configs/part_b/adaptive.yaml; script scripts/part_b/b1_substeps.py (rule declared in its docstring before running)
- Seeds: 20261129 (xcheck's 500 cases), 20261136 (200 cases with backlash uniform on [2, 4] arcmin)
- Question: Does pass/fail depend on the RK4 substep count (10, 20, 40), by backlash size, and should Part B's default rise from 10?
- Result: experiments/results/part_b/b1_substeps/substeps.yaml. Flips against 40 substeps, 700 cases: [0, 1) arcmin 0/180 at 10 and 20; [1, 2) 2/320 (0.63%) at 10 and 3/320 (0.94%) at 20; [2, 3) 0/91; [3, 4] 0/109. Overall 0.29% at 10, 0.43% at 20. Part A's 1 arcmin, all 700 schedules: 0.57% at 10, 0.43% at 20. Pass rate 41.1% at 10 and 40. Time per episode 8.3 ms at 10, 9.7 ms at 20, 12.5 ms at 40 (+51%). The declared rule gives 40 (10 and 20 both exceed 0.5% in the [1, 2) bin). Not applied: 40 is the reference, so it passes by construction, and xcheck's case 382 only agrees from 160 substeps.
- Next: Dami decides whether to raise Part B to 40, given these caveats; the change needs a Part B substep hook in code, not only config.

## 2026-11-29  Merge pb-xcheck (independent cross-check for Part B, B10 item)
- Agent: claude-code:lead
- Commit: 4d9f825 (merge, --no-ff), branch head 0330c36  (clean tree: yes)
- Config: configs/plant_sumitomo_final.yaml, configs/part_b/adaptive.yaml; cases from experiments/splits/sumitomo_final/validation.npz and its oracle tags only
- Seeds: case seed 20261129
- Question: Does an independent re-implementation (no shared code) agree with adaptive/sim.py and the section 5.1 pass rule on at least 500 cases, at the 99% target?
- Result: 497/500 = 99.4%, run by default in tests/part_b/test_independent_b.py. Disagreements: cases 339 and 382 (backlash under-resolved at the main sim's 10 substeps; 339 agrees from 40, 382 from 160), case 123 (impact applied on the 1 ms grid: sampled 15.4 ms, applied 16 ms; hold peak 0.0515 against 0.05). The 60-case subset is a smoke test without an agreement assert (lead decision: one disagreement in 60 is below 99%, so the 500-case test is the gate). Certificate comparison skipped until cert's certificate_ok is on part-b. Full suite 619 pass, 1 skip; Part A regression pass. Diff review: fine to merge.
- Next: substep study.

## 2026-11-29  Merge pb-metrics (section 5.4 cost metrics, B1/B2 audit)
- Agent: claude-code:lead
- Commit: aea4164 (merge, --no-ff), branch head ab9c0c0  (clean tree: yes)
- Config: none (code and tests only)
- Question: Are the 5.4 cost metrics in, and do the B1 and B2 required tests check what the brief says?
- Result: decision_time_s, count_simulated_episodes, plot_gain_trajectories added to src/gaingen/adaptive/metrics.py. Audit in docs/agents/b1_b2_audit.md: weak items got stronger tests in tests/part_b/test_audit_b1.py and test_audit_b2.py; both bugs it found are fixed in b8fd633. Full suite 607 pass, 0 xfail; Part A regression pass. Diff review: no code findings; two commits (85f88d2, 274d28a) carry a Co-Authored-By trailer written before the Agent-trailer rule, accepted as is. count_simulated_episodes does not see calls in child processes; note before B7 uses it.
- Next: merge pb-xcheck.

## 2026-11-29  Fix B1: bumpless switching and the rigid payload switch
- Agent: claude-code:lead
- Commit: b8fd633  (clean tree: yes)
- Config: none (code, tests, and CLAUDE_PART_B.md section 4.1)
- Question: Fix the two B1 bugs found by the metrics audit and xcheck: the K_p/K_d transfer matched the old filter only with a still measurement, and a rigid-plant payload switch broke omega_m = N omega_L.
- Result: schedule.bumpless_switch implements Dami's definition (command continuous across a gain change for any state; derivative state re-encoded to keep the filtered rate; integrator absorbs the rest), written step by step in CLAUDE_PART_B.md 4.1. Rigid payload switch conserves (J_L + J_m N^2) omega_L. 36 new tests in tests/part_b/test_b1_fixes.py; full suite 546 pass; Part A regression pass; CodeRabbit 0 findings. Physics review after the fact (section 14 came later): math exact, call site and Part A path correct. It raised for Dami: with small K_i the absorbed P jump persists as a position offset (primary plant, K_p cut to 0.25x mid-move, K_i = 0: 226% overshoot, final error -0.905 rad); the integrator jump bypasses anti-windup when saturated; the B3 draft certificate still models the old rule; a payload decrease raises kinetic energy, as momentum conservation requires.
- Next: substep study (scripts/part_b/b1_substeps.py) after pb-xcheck merges; then cert reruns stage 2 on the fixed B1.

## 2026-11-06  Part B feasibility pilot
- Commit: 578d4b5 (part-b, dirty worktree). Part A tag part-a-results is e92e952.
- Config: configs/part_b/pilot.yaml, configs/part_b/adaptive.yaml, configs/plant_sumitomo_final.yaml
- Seeds: case seed 20261106. CMA popsize 8, 8 generations, 1 restart, stop at the first pass. 200 cases.
- Question: On one sampled disturbance, does an unconstrained error-law schedule pass at least 5 more cases than a fixed-gain search, and does the same law through the projection keep two-thirds of that gain with zero certificate violations?
- Result: Gate failed. Fixed gains 48/200. Unconstrained law 0/200 with the certificate inside the pass, and 51/200 on the envelope alone. Projected law 48/200, zero violations, intervention rate 0.934. Report: experiments/results/part_b/pilot.yaml.
- Next step: Stop. No change to the disturbance set, the law, or the gate. No training until the certificate and the brief are approved.

## 2026-11-06  Part B counterexample search
- Commit: 578d4b5 (part-b, dirty worktree).
- Config: configs/part_b/pilot.yaml counterexample block. Nominal load 0.05 kg·m², step 0.4 rad, four gain phases.
- Seeds: 20261107. CMA popsize 10, 15 generations, 2 restarts. The search stopped at 160 evaluations.
- Question: Is there a schedule whose every frozen gain passes Part A's spectral-radius check while the time-varying response still grows?
- Result: Yes, within this budget. Late error 8.15 times the step. The response did not cross the divergence factor of 10. Every phase was frozen-stable. Storage rose by a factor of 22 relative to the initial value. Trace: experiments/results/part_b/counterexample_trace.npz.
- Next step: Keep the trace. Do not retune the search.

## 2026-11-04  Replication M4 and M6
- Commit: d054a38. The current-torque plant, specs.yaml, no B3, no B5, no noise sweep. B6 is alpha 4, margin 2, c 0.25.
- Question: Does the envelope comparison repeat on the second plant?
- Result: Validation oracle-feasible median is pass/fail 0.843 (510/605) against graded 0.838 (507/605). Test report: experiments/results/m6_current_torque/report.yaml. Graded feasible medians: 479/593, 469/615, 420/445, 119/166, 277/445. Pass/fail: 478/593, 482/615, 414/445, 122/166, 301/445. B2: 313/593, 213/615, 348/445, 68/166, 163/445. B6: 24/593, 19/615, 91/445, 0/166, 0/445. B1: 1/593, 0/615, 13/445, 0/166, 0/445.
- Next step: Stop.

## 2026-11-04  B3-fixed baseline correction
- Commit: 17e4bd6. Found in external review. The recorded B3 runs are kept.
- Question: Does the hand-shaped baseline pay more for an unstable gain than for a poor stable response?
- Result: Yes. B3's fixed penalty of -10 sits above about 69% of stable-but-poor responses, and B3 has no steady-state term. B3-fixed caps each of IAE, overshoot, settling time, and steady-state error at 10, stays dense with no hinge, and scores diverged, unsettled, and unstable runs at -(4*10)-1. The same six weight settings are tuned with w_ss = 1. B3-fixed replaces B3 as the headline hand-shaped comparison.
- Validation: winner default, all weights 1. Seed 0 at 1M: default 0.853, iae_x3 0.843, os_x3 0.816, ts_x3 0.823, os_ts_x3 0.826, iae_ts_x3 0.823. Five seeds at 3M, oracle-feasible bests 0.853, 0.855, 0.866, 0.843, 0.869, median 0.855. Wall 2.85 h.
- Next step: Evaluate once on the five test splits.

## 2026-11-04  B3-fixed test evaluation
- Commit: 2bd2a15. Baseline correction from external review. Post-hoc paired statistics.
- Config: configs/train_b3_fixed_sumitomo_final.yaml, winner default. Primary plant, five test splits, integral diagnostic, noise sweep.
- Question: After the failure reward is below every settled run, how does B3-fixed compare with graded?
- Result: experiments/results/m6_b3_fixed/report.yaml. Oracle-feasible median success: in-distribution 481/601 (0.800), held-out interior 557/655 (0.850), extrapolation low 429/442 (0.971), extrapolation high 107/150 (0.713), held-out specs 393/506 (0.777). Graded remains ahead on the hierarchical bootstrap except heavy extrapolation, where the interval includes zero. Recorded B3 stays in the primary M6 report. B3-fixed is the headline hand-shaped comparison.
- Next step: Stop.

## 2026-11-04  M6 primary post-hoc
- Commit: cb669fe, tag m6-primary. Declared M6 numbers were not rescored.
- Question: Which extra summaries can be computed from the saved report without a new simulation?
- Result: Post-hoc. Exact McNemar p-values and Holm correction across the 15 saved paired comparisons, from only_left and only_right. The two-panel load figure, the torque and rise-time breakdowns, and the heavy-extrapolation seed-0 comparison were not computed: per-case pass vectors, gains, and violation flags were not saved.
- Next step: Replication M6 after replication M4.

## 2026-11-04  M5 report, primary plant
- Commit: cb56bc3, dirty worktree. Validation only. No test split was scored.
- Config: plant `configs/plant_sumitomo_final.yaml`, specs `configs/specs_sumitomo_final.yaml`, tags 626/1000. Envelope subset is 18 cases.
- Question: On the frozen benchmark, how do B1, B2, B6, B3, B5, and the two envelope rewards compare?
- Result: Graded remains the headline method. Median oracle-feasible success: graded 0.914 (572/626), pass/fail 0.906 (567/626), B3 0.850 (532/626), B5 0.577 (361/626), B2 0.537 (336/626), B6 0.110 (69/626), B1 0. All-cases medians: 0.572, 0.567, 0.532, 0.361, 0.336, 0.069, 0. Envelope medians: 15/18, 15/18, 14/18, 10/18, 10/18, 5/18, 0/18. B5 seed 0 scales 0.337, 0.518, 0.580 from 1k to 5k to 20k labels. No learned method sits at the K_i floor. Simulator calls: pass/fail 12,150,400 episodes, graded 11,650,432, B3 tune 6,002,688 plus full run 8,300,160, B5 labels 33,348,512 oracle evaluations, B6 grids 18,000 step responses.
- Next step: Stop. M6 starts only after review. Replication M4 has not been started.

## 2026-11-04  B5 MLP, primary plant
- Commit: cb56bc3, dirty worktree. Validation only.
- Config: `configs/train_b5_sumitomo_final.yaml`. MLP [64, 64], 80 epochs, seeds 0–4 on 20,000 labels. Subsets 1,000 and 5,000 are seed 0 only. Selection is oracle-feasible validation success.
- Question: Does a network trained on oracle gains match the envelope policies?
- Result: No. Feasible 0.580, 0.577, 0.565, 0.594, 0.543, median 0.577. All-cases median 0.361. Envelope median 10/18. Wall time 4.4 min. Median K_i 15 A/(rad·s), floor fraction 0, and forcing the floor keeps 0.636 of the passes.
- Next step: The M5 report, then stop.

## 2026-11-04  B5 oracle labels, primary plant
- Commit: cb56bc3, dirty worktree. No validation or test cases.
- Config: `configs/train_b5_sumitomo_final.yaml`, plant `configs/plant_sumitomo_final.yaml`, specs `configs/specs_sumitomo_final.yaml`. 20,000 new training-region cases, label seed 201, default oracle budget. Each case carries `tau_ext`. The label is the oracle's best gains whether or not the case passed.
- Question: What supervised targets does the amortized oracle get, and how many simulator calls do they cost?
- Result: 11,107 of 20,000 feasible (55.5%). 33,348,512 oracle evaluations. Wall time 2.55 h. Sidecar: `experiments/results/b5_sumitomo_final/labels.csv`.
- Next step: Train the MLP on 1,000 and 5,000 prefixes (seed 0) and on all 20,000 (seeds 0–4). Selection is oracle-feasible validation success.

## 2026-11-04  B3 hand-shaped reward, primary plant
- Commit: cb56bc3, dirty worktree. Validation only.
- Config: `configs/train_b3_sumitomo_final.yaml`, plant `configs/plant_sumitomo_final.yaml`, specs `configs/specs_sumitomo_final.yaml`. Same PPO as M4, `log_std_init` -1, `tau_ext_hat` in the observation. Tuning: six declared weight settings, seed 0, 1,000,448 episodes each, scored by oracle-feasible validation success. The winner then gets seeds 0–4 at the 3M budget with the same early stop as M4.
- Question: How does the spec-normalized hand-shaped reward compare with the envelope rewards on the frozen benchmark?
- Result: The search kept the default weights, w_iae = w_os = w_ts = 1. Feasible / all / envelope on the 1M tune: default 0.850 / 0.532 / 14 of 18; iae_x3 0.845 / 0.529 / 13; os_x3 0.711 / 0.445 / 10; ts_x3 0.826 / 0.517 / 13; os_ts_x3 0.652 / 0.408 / 10; iae_ts_x3 0.813 / 0.509 / 13. Full run, feasible: 0.850, 0.850, 0.845, 0.864, 0.850 (counts 532, 532, 529, 541, 532 of 626). Median 0.850. All-cases equals those counts, median 0.532, so every B3 pass sits inside the oracle-feasible set. Envelope: 14, 13, 14, 14, 14 of 18, median 14/18. Graded M4 is higher on all three (0.914, 0.572, 15/18). Wall time of tune plus full run 2.00 h. Curves: `figures/b3_sumitomo_final_learning_curves.png`, beside `figures/m4_sumitomo_final_learning_curves.png`. B3 received this six-setting budget. The envelope reward uses fixed defaults and was not tuned. Integral diagnostic: no validation action is at the K_i floor. Median K_i is 45 A/(rad·s). Forcing the floor keeps half of the passes, and the loss is larger at heavy loads and at large |torque|, same pattern as the envelope policies. `experiments/results/b3_sumitomo_final/ki_diagnostic.yaml`.
- Next step: B5 labels, 20,000 training-region cases, seed 201, then the MLP.

## 2026-11-04  Benchmark freeze
- Commit: cb56bc3. The worktree is dirty, so this hash is HEAD and the freeze is the tree as it stands, not a separate commit.
- Config: primary plant `configs/plant_sumitomo_final.yaml`, specs `configs/specs_sumitomo_final.yaml`, splits `experiments/splits/sumitomo_final/`, tags `experiments/results/oracle_tags_sumitomo_final/` (validation 626/1000, unchanged by the budget check). B6 is alpha 4, margin 2, c 0.25.
- Question: What is locked before M5?
- Result: Plant, spec, baseline, tagging, and split definitions change only to fix a bug. New ideas go in the Future work section of the local brief. Rewards, the stability check, and the PPO hyperparameters stay as they are.
- Next step: B3 on the primary config. The hand-shaped reward gets the declared six-setting budget. The envelope reward stays on fixed defaults.

## 2026-11-04  Oracle budget check
- Commit: cb56bc3, dirty worktree. Validation only. Sample seed 201. Population 64, 200 generations, 8 restarts. Warm starts B1, 2D B2, the rigid-body rule, and final B6 (alpha 4, margin 2, c 0.25).
- Config: `configs/plant_sumitomo_final.yaml`. 374 validation cases still infeasible. 100 of them searched.
- Question: Does a larger oracle budget flip more than 2% of the remaining infeasible validation cases?
- Result: 0 of 100 flipped, so the tags stay. Wall time 27.6 min. On all 374 infeasible-tagged cases, B1, B2, and final B6 pass none. The ten learned checkpoints together pass 1. Report: `experiments/results/sumitomo_final/oracle_budget_check/report.yaml`.
- Next step: Freeze the benchmark, then B3.

## 2026-11-04  Primary M4
- Commit: cb56bc3, dirty worktree. Validation only. Tags are the large-budget set, 626 of 1000 feasible.
- Config: `configs/train_m4_sumitomo_final.yaml`, plant `configs/plant_sumitomo_final.yaml`, specs `configs/specs_sumitomo_final.yaml`. Same PPO as the 3M budget, `log_std_init` -1. Seeds 0–4, both rewards.
- Question: Which envelope reward wins the headline, and do the policies use integral action?
- Result: Graded wins. Median best-validation success is 0.914 feasible (572/626), 0.572 all cases, 0.833 on the 18-case envelope (15/18). Pass/fail is 0.906 feasible (567/626), 0.567 all cases, 0.833 on the envelope. Wall time 3.49 h. Curves are in `figures/m4_sumitomo_final_learning_curves.png`. No seed has any validation action at the K_i floor. Median K_i is about 54 A/(rad·s). Forcing K_i to the floor keeps about 0.46 of each variant's passes. The oracle loses 0.484 of its 626 passes the same way, so the policies are not ignoring integral action. Loss is larger at heavy loads and at large |torque|. Detail: `experiments/results/m4_sumitomo_final/ki_diagnostic.yaml`.
- Next step: Oracle budget check on 100 still-infeasible validation cases. No test-split evaluation.

## 2026-11-04  B6 verification and second tuning round
- Commit: cb56bc3, dirty worktree. No test-split evaluation. Primary M4 was left running.
- Config: `configs/plant_sumitomo_final.yaml`, `configs/baselines.yaml` (`pole_placement_extension`), validation tags `experiments/results/oracle_tags_sumitomo_final/`.
- Seeds: none. The extension grid is alpha 4 × margin {1.5, 2.0, 3.0} × c {1.0, 0.5, 0.25}.
- Question: Do the rigid-body gains place the designed poles, which nonideality breaks them, and does the declared second round beat the first?
- Result: No units bug. On a rigid lossless plant the discrete eigenvalues match the design once the derivative filter is fast, and the shipped filter keeps the oscillatory pair. The PID zero makes the 10–90% rise about half of 1.8/omega and pushes overshoot above OS_max, so the first grid was not rescored as a correction. Ablation of the first-round winner (alpha 4, margin 1.5, c 1), feasible validation: ideal 30/626, compliance 2/626, friction 31/626, backlash 30/626, current lag 31/626, voltage limit 23/626, saturation 65/626, load torque 36/626. Envelope 0/18 on every row. The real shaft, alone, is what collapses the rigid-body design; the full plant with that same setting is 26/626. The second round wins: alpha 4, margin 2, c 0.25, 69/626 feasible, 69/1000 all cases, 5/18 envelope. Clipping on the 1000 cases: any 38.1%, K_p 15.3%, K_i 38.1%, K_d 7.4%. Files: `experiments/results/sumitomo_final/b6_ablation.yaml`, `b6_final.yaml`.
- Next step: oracle budget check after primary M4 finishes. Warm starts use this final B6.

## 2026-11-03  Replication large-budget tags
- Commit: cb56bc3, dirty worktree. Warm starts B1, 2D B2, rigid-body rule, and B6 (alpha 2, margin 1.2). Population 32, 100 generations, 5 restarts. No method scored on a test split.
- Config: `configs/plant_current_torque.yaml`, tags in `experiments/results/oracle_tags_current_torque/`.
- Seeds: the split seeds in `configs/eval.yaml`.
- Question: How many default-budget infeasible cases become feasible with the larger budget and the four warm starts?
- Result: Validation 565 to 605 of 1000. In-distribution 556 to 593. Held-out interior 561 to 615. Extrapolation below 439 to 445 of 500. Extrapolation above 163 to 166 of 500. Held-out specs 403 to 445. That is 182 flips. Wall time about 4.0 hours.
- Next step: M4 on the primary plant, then the replication plant. Same PPO budget. No test-split evaluation.

## 2026-11-03  Replication default-budget tags and B6 grid
- Commit: cb56bc3, dirty worktree. Validation only for the B6 scores. No test-split method scores.
- Config: `configs/plant_current_torque.yaml`, `configs/specs.yaml`. Default oracle budget. B6 grid unchanged.
- Seeds: split seeds in `configs/eval.yaml`.
- Question: What fraction of replication cases are oracle-feasible at the default budget, and which B6 setting wins?
- Result: Validation 565/1000, in-distribution 556/1000, held-out interior 561/1000, extrapolation below 439/500, extrapolation above 163/500, held-out specs 403/1000. B6 winner is alpha 2, margin 1.2: 15/565 feasible (2.7%), 1/18 on the envelope. Clipping on all 1000 validation cases is 7.7%. The other eight scores are in `experiments/results/current_torque/b6.yaml`.
- Next step: large-budget pass with warm starts from B1, the 2D schedule, the rigid-body rule, and this B6 setting.

## 2026-11-03  Replication 2D gain schedule uses 7 torque bins
- Commit: cb56bc3. Seed 0, 8 workers. `configs/plant_current_torque.yaml`, `configs/specs.yaml`. Rated output torque 7.083 N·m, load torque ±2.125 N·m.
- Question: What is the smallest torque-bin count where every cell passes all of its oracle-feasible tuning points?
- Result: None of 3, 5, or 7 qualifies, so the schedule uses 7. Failing cells: 12, 25, and 25. Excluded points: 1/161, 0/253, and 0/345. The 7-bin reference rise time is 0.353 s and settling time is 0.706 s. Schedule: `experiments/results/current_torque/b2_2d/m3_b2_schedule.yaml`.
- Next step: Ziegler-Nichols, then the default-budget tagging pass. B6 is scored after those tags exist.

## 2026-11-03  Primary large-budget tags
- Commit: cb56bc3, dirty worktree. Warm starts B1, 2D B2, rigid-body rule, and B6 (alpha 4, margin 1.5). Population 32, 100 generations, 5 restarts. No method was scored on a test split.
- Config: `configs/plant_sumitomo_final.yaml`, tags in `experiments/results/oracle_tags_sumitomo_final/`.
- Seeds: the split seeds in `configs/eval.yaml`.
- Question: How many default-budget infeasible cases become feasible with the larger budget and the four warm starts?
- Result: Validation 569 to 626 of 1000. In-distribution 548 to 601. Held-out interior 580 to 655. Extrapolation below 422 to 442 of 500. Extrapolation above 127 to 150 of 500. Held-out specs 497 to 506. That is 237 flips. Wall time about 2.4 hours.
- Next step: the replication 2D schedule, then its B6 grid and tagging.

## 2026-11-03  Primary B6 grid, and default-budget tags
- Commit: cb56bc3 with a dirty worktree. Validation only for B1, B2, and B6. No test-split method scores.
- Config: `configs/plant_sumitomo_final.yaml`, `configs/specs_sumitomo_final.yaml`, `configs/baselines.yaml`. B6 grid alpha {2, 4, 8} × margin {1.0, 1.2, 1.5}. Oracle-feasible labels are the default-budget tags, so the feasible rates below can move after the large-budget pass. Envelope rates do not use those labels.
- Seeds: split seed 101 for validation. B6 has no training seed.
- Question: Which of the nine B6 settings wins on oracle-feasible validation, and how often does it clip?
- Result: alpha 4 and margin 1.5. Feasible success 26/569 (4.6%). All-cases 26/1000. Envelope 0/18. Clipping on the 1000 validation cases: any gain 31.4%, K_i 31.4%, K_p 6.2%, K_d 4.8%. The other eight scores are in `experiments/results/sumitomo_final/b6.yaml`. The same validation slice, still on the default-budget tags: B1 0/1000 all, 0/569 feasible, 0/18 envelope. B2 336/1000 all, 323/569 feasible (56.8%), 10/18 envelope. The envelope has 18 cases because T_r_max at or above 0.370 s is the slow end of the range. Default-budget oracle tags, not method scores: validation 569/1000, in-distribution 548/1000, held-out interior 580/1000, extrapolation below 422/500, extrapolation above 127/500, held-out specs 497/1000. Files under `experiments/results/oracle_tags_sumitomo_final/`.
- Next step: large-budget pass on the infeasible cases, warm-started from B1, the 2D schedule, the rigid-body rule, and this B6 setting.

## 2026-11-03  B6 pole placement and the B2 envelope, before any test evaluation
- Commit: worktree on cb56bc3 plus uncommitted tagging, validation, and B6 changes. No test split is scored in this entry.
- Config: `configs/baselines.yaml` pole_placement and gain_table.envelope. Hypothesis 1 now includes B6. The large-budget tagging warm starts are B1, the 2D schedule, the rigid-body rule, and B6. The default-budget pass does not use warm starts and is not rerun.
- Seeds: none yet. The nine-setting grid is alpha {2, 4, 8} times margin {1.0, 1.2, 1.5}, scored later on oracle-feasible validation only. A tie keeps the earliest setting, alpha then margin.
- Question: What is added to the comparison before any test number is computed?
- Result: B6 is rigid-body pole placement. J_tot = J_L_hat + J_m N^2, kT = K_t N eta, viscous terms ignored. zeta from OS_max, omega = m * max(1.8 / T_r_max, 4 / (zeta T_s_max)), then K_p, K_i, K_d from the poles (s^2 + 2 zeta omega s + omega^2)(s + alpha omega), clipped to the gain ranges. B6 does not use tau_ext_hat, because a constant load does not move the linear poles. Validation and later test reports will also give every method's success on specs at least as loose as T_r_max 0.370 s, T_s_max 0.40 s, and OS_max 0.13, with the subset size. That number is not used to pick a model or a B6 setting.
- Next step: score the nine B6 settings on the primary validation split, then the large-budget tagging pass.

## 2026-11-01  New splits for both configs, and primary Ziegler-Nichols
- Commit: cb56bc3. The worktree also has uncommitted tagging and validation changes.
- Config: primary `configs/plant_sumitomo_final.yaml` with `configs/specs_sumitomo_final.yaml`. Replication `configs/plant_current_torque.yaml` with `configs/specs.yaml`. Same split seeds and sizes as `configs/eval.yaml`. Old split directories were not overwritten.
- Seeds: validation 101, in-distribution 102, held-out interior 103, extrapolation 104 and 105, held-out specs 106.
- Question: Do the new splits keep the held-out rules and store one load torque per case?
- Result: Yes. Both sets are 1000, 1000, 1000, 500, 500, 1000. Training, validation, and in-distribution loads stay out of the held-out intervals. Interior loads sit inside them. Held-out specs sit in the spec box and out of the held-out loads. Primary step amplitudes stay inside 0.06 to pi. Replication amplitudes stay inside 0.2 to 1.6. Every case has a `tau_ext`. Primary torque is within ±16.32 N·m. Replication torque is within ±2.125 N·m. Old splits still have no torque column. Primary Ziegler-Nichols at the nominal load, linear plant: K_u 2.435 A/rad, T_u 0.363 s, gains K_p 1.461, K_i 8.062, K_d 0.0662, all inside the gain ranges. The P-only sweep is 7.3% higher in K_u. File: `experiments/results/sumitomo_final/m3_zn.yaml`. Constant load torque does not enter that linear plant.
- Next step: tagging protocol on the primary splits, 8 workers. Default budget on every case, then the large budget on the infeasible cases with warm starts from B1, the 2D schedule, and the rule.

## 2026-11-01  Primary 2D gain schedule uses 7 torque bins, and 17 cells still fail
- Commit: cb56bc3 (the search). The 1D trace stays at `experiments/results/sumitomo_final/b2_1d_search_trace.txt`.
- Config: `configs/plant_sumitomo_final.yaml`, `configs/specs_sumitomo_final.yaml`, `configs/baselines.yaml`. 10 inertia bins. Torque-bin candidates 3, then 5, then 7, uniform on [-0.3, 0.3]. 8 workers. Reference spec A 0.57 rad, OS 0.13, rise time from 0.09 s by ×1.05, one margin step, T_s = max(0.4, 2 T_r).
- Seeds: 0
- Question: What is the smallest torque-bin count where every cell passes all of its oracle-feasible tuning points?
- Result: None of 3, 5, or 7 qualifies, so the schedule uses 7 and the failing cells are reported. A point is excluded only when the oracle never meets the reference spec there. Every excluded point is a positive torque fraction (the direction of the step) at J_L from 0.079 kg·m² through 0.5. Counts: 3 bins, 29/161 excluded, 12 failing cells, reference T_r 0.370 s; 5 bins, 41/253 excluded, 14 failing cells, reference T_r 0.389 s (margin step clipped at the 0.4 s limit); 7 bins, 57/345 excluded, 17 failing cells, reference T_r 0.370 s. The 17 cells are listed in `experiments/results/sumitomo_final/b2_2d/m3_b2_schedule.yaml`. Cells with no included point take the oracle's best-margin gains and do not fail the count rule. Torque fraction, step cap, and zeta_s are unchanged.
- Next step: new splits for both configs, then Ziegler-Nichols, then the tagging protocol, primary first.

## 2026-11-01  Gate passes; 1D gain table cannot cover load torque
- Commit: the plant-correction pilot table is `experiments/results/plant_correction_pilot/summary.yaml`. The 1D search stdout is `experiments/results/sumitomo_final/b2_1d_search_trace.txt`.
- Config: Sumitomo final plant for variant (e). 200 cases, seed 0, torque seed 10001. Default oracle budget. The 1D search used 8 workers, n_bins in {5, 7, 10}, torque fractions {-0.3, 0, +0.3} of the 54.4 N·m rated output.
- Seeds: 0
- Question: Does variant (e) pass the gate, and can one gain set per inertia bin hold every training load at all three torque fractions?
- Result: The gate passes. Variant (e) is 116/200 feasible with stability required (58%) and 117/200 without (58.5%), so the stability cost is 0.5 points. Forcing K_i to the floor keeps 57 of 116 passes (50.9% lost). K_i of the passing gains: p10 0.0048, p50 26.6, p90 405 A/(rad·s). Infeasible cases: 73 rise, settle, or overshoot, 10 backlash or steady-state, 1 unclassified, 0 linear-unstable. The other variants are in the same table. The 1D search is a result, not only a crash. No rise time up to 0.4 s makes one gain set per inertia bin pass every training load at all three torques. Best counts: 7/13, 9/17, and 12/23. The loads that never pass are the heavier ones, from about 0.05 kg·m² through 0.5. A torque in the direction of the step needs integral action, and enough of it overshoots the 0.13 reference limit. Inertia-only scheduling cannot cover the load-torque range. No 1D table was built. Replication continuous current is now i_max/3 = 3.333 A (placeholder), rated output torque 7.083 N·m, load torque ±2.125 N·m.
- Next step: build the 2D schedule on the primary plant. Torque bins 3, then 5, then 7, with 10 inertia bins.

## 2026-10-30  M3 primary: B2 reference search has no feasible spec
- Commit: b30edd9 (configs and the runner). The search writes nothing on failure.
- Config: `configs/plant_sumitomo_final.yaml`, `configs/specs_sumitomo_final.yaml` for the runner, oracle budget A, `configs/baselines.yaml` gain table. The reference search itself still loads `configs/specs.yaml`. That does not change this search: A is 0.57 rad and OS_max is 0.13, both below the cap, and the rise-time limit is 0.4 s in both spec files. Torque grid is {-16.32, 0, +16.32} N·m, 0.3 of the 54.4 N·m rated output. 8 workers.
- Seeds: reference search seed 0. Diagnostic tunes used seeds 0 and 7.
- Question: Is there a reference rise time, on the ×1.05 grid from 0.09 s up to 0.4 s, that one gain set can meet at every training-region load under all three load torques, for n_bins in {5, 7, 10}?
- Result: No. All three counts raise `no T_r_max up to the limit 0.4 s is feasible at every load`. Best pass counts on the grid: 7/13 (5 bins), 9/17 (7 bins), 12/23 (10 bins). The loads that never pass are the heavier ones, from about 0.05 kg·m² through 0.5. Slowing the rise spec does not clear them. A check at J_L = 0.5, T_r 0.389 s, T_s 0.778 s, seed 0: torque -16.32 N·m passes (K_i 10.9) and zero torque passes (K_i 0.0018, at the floor). Torque +16.32 N·m fails on overshoot (0.735 against 0.13) while settling in 0.713 s. A 150-point gain grid at that same positive torque has 0 passes. The closest point is K_p 15, K_i 80, K_d 1: overshoot 0.341, settling 0.507 s, steady-state error 0.08% of A. Lower K_i brings overshoot under 0.13 and then the response does not settle inside the horizon. No table was built. n_bins stays 10, which is the fallback when no candidate works, and there is no gain schedule. Torque fraction, step cap, and zeta_s are unchanged.
- Next step: stopped. Splits, the replication config, tagging, and M4 are not started. Dami decides whether a missing B2 table still counts as the weak baseline the protocol allows.

## 2026-10-30  Sumitomo plant-correction oracle pilot
- Commit: 2f1871d (code); this commit records the table.
- Config: `plant_sumitomo_ecy.yaml` plus one change at a time. 200 cases, seed 0, torque stream seed 10001 when the load is on. Default oracle budget. No training. No splits.
- Seeds: 0
- Question: Does variant (e), all three corrections, keep a usable feasible rate, make integral action necessary, and keep the stability cost small?
- Result: Variant (a) matches the earlier Sumitomo study, 119/200 constrained and 126/200 unconstrained. Variant (e) is 116/200 (58.0%) with stability required and 117/200 (58.5%) without, so the stability cost is 0.5 percentage points. Forcing K_i to the floor keeps 57 of 116 passes (50.9% lost). K_i of the passing gains: p10 0.0048, p50 27, p90 405 A/(rad·s). Infeasible cases are mostly rise, settle, or overshoot (73), plus 10 backlash or steady-state, and 1 unclassified. None are linear-unstable. Gate: feasible rate inside 40–75%, integral loss at least 25%, stability cost under 10 points. All three hold. Do not change the torque fraction, the cap, or zeta_s. Table: `experiments/results/plant_correction_pilot/summary.yaml`.
- Next step: M3 on `plant_sumitomo_final.yaml` (variant e), then the current plant with only the load torque added.

## 2026-10-30  Plant and spec definition: held load, step cap, damping by ratio
- Commit: f3cb796 (hoist 7cebe3d, load torque e632aba, cap and damping 81968cb, observation and B2 69cb3dc)
- Config: all three options off unless a key turns them on. `plant.yaml` and `plant_sumitomo_ecy.yaml` physical numbers unchanged. `specs.yaml` `task_cap` is null. No training. No test-split eval.
- Seeds: none
- Question: Can the benchmark require integral action, and cap the step and the gearbox damping, without changing today's flag-off results?
- Result: Yes on the fingerprints. A constant output-side load torque is an argument of the step simulation, default 0. The step cap is `A_hi = min(derived, task_cap)` with the enabled value pi. Gearbox damping can be set by `zeta_s` at nominal load; absent, `c_s` stays the yaml value. The observation gains `tau_ext_hat` only when load torque is on. B2's worst case then crosses torque fractions {-fraction_max, 0, +fraction_max}. Without a held load, integral action is unnecessary and the problem reduces to PD tuning. Full suite after the merge: 333 passed. Flag-off hashes unchanged.
- Next step: oracle-only pilot on the Sumitomo plant, variants (a) through (e). Stop if variant (e) misses the gate.

## 2026-10-30  Hoist current-lag exp and clip
- Commit: 7cebe3d
- Config: unchanged. `plant.yaml` and `plant_sumitomo_ecy.yaml` defaults stay as they are. No training, no test splits.
- Seeds: none
- Question: Can `exp(-current_bw * dt_sub)` and `clip_current` move out of the RK4 substep loop without changing a single sample?
- Result: Yes. Both are constant over a control step. Sumitomo `resp.y` hash `ed8b22630fba99e0` was taken before the edit (gains 32, 95, 2.1; J_L 0.05; amplitude 0.5) and still matches. Flag-off hashes unchanged: LOSSLESS `1de222165d2aba86`, PASSIVE `3a98bd4695fb71f5`, STEP_Y `f7305831a61b058c`, STEP_X `f2ff427dd73d1eae`, STEP_I `4f5f936f490b6ab5`. `tests/test_plant.py`, `tests/test_sim.py`, and `tests/test_plant_features.py`: 62 passed.
- Next step: add output-side load torque, default zero, in a later commit.

## 2026-10-30  Oracle-miss audit recorded
- Commit: ac62360 (plant features the audit ran on); retag outputs, extra_starts, and this entry are in the audit commit.
- Config: both `plant.yaml` and `plant_sumitomo_ecy.yaml`. Validation only. Defaults unchanged. No test splits. No M5.
- Seeds: original tag seeds (eval.yaml validation 101). Learned: best.zip seeds 0–4 both variants.
- Question: Are learned/B2 passes on `oracle_feasible=False` a tagging bug, or CMA misses? After a larger oracle, what are the corrected val numbers, Ki use, Sumitomo infeasible reasons, and where Sumitomo sim time goes?
- Result: Same `closed_loop_radii` / `is_stable` / `passes` in tagging and eval (0 mismatches on tagged oracle gains). Misses were budget. Large budget (pop 32, 100 gen, 5 restarts) plus extra restarts from B1, B2, and the rigid-body rule (not learned): current 10/351 infeasible flipped (649→659); Sumitomo 6/460 (540→546). Remaining method-pass / tag-infeasible: **1** current case (899; T_r_max 0.030 s, OS_max 0.023, J_L 0.012; all pass/fail seeds pass, B2 does not) and **0** on Sumitomo. Corrected val (all / oracle-feasible): B1 0/0 both; B2 0.458/0.695 current, 0.387/0.709 Sumitomo; learned pass/fail median feas 0.959 / 0.969, all-cases 0.633 / 0.529 (headline still pass/fail). Ki: current policies 100% at floor 0.001, forcing floor changes nothing; Sumitomo median floor frac 0.996 (pass/fail) / 1.0 (graded), forcing floor keeps every pass. Oracle Ki is not at the floor (current p50 0.016, Sumitomo 0.0057); forcing floor drops 1/659 and 4/546 oracle passes, mostly light (current) or heavy (Sumitomo). Remaining infeasible: current 47 current-sat / 294 rise-settle-OS; Sumitomo 4 sat / 1 voltage / 3 backlash-or-ess / 446 rise-settle-OS; none linear-unstable. Spec times identical; A 0.2–1.6 vs 0.06–12. Profile (batch 64): sim ≈ eig ≈ 0.20 ms/env, PPO ~0.001; lag/backlash/voltage within noise. Propose (not applied): hoist `exp(-current_bw*dt_sub)` and `clip_current` out of the RK4 substep loop; bitwise-identical, small expected gain. Outputs under `experiments/results/oracle_audit/` and `experiments/results/sumitomo/oracle_audit/`. Maps: `figures/oracle_feasible_val_{current,sumitomo}.png`. Case 899 stays in the oracle-defined infeasible set: learned policies solve it and the oracle does not, so the success denominator is unchanged and the case is a footnote, not a retag.
- Next step: approved plant correction (load torque, step cap at pi, zeta_s = 0.03). Sumitomo with all three is the primary config; the current plant plus load torque only is the replication. Do not start M5. Do not eval test splits.

## 2026-10-29  Sumitomo ECY second-config study (M3+M4). M5 paused.
- Commit: 9689ee9 (dirty tree: plant features + plant_sumitomo_ecy.yaml; `--allow-dirty`)
- Config: `configs/plant_sumitomo_ecy.yaml` (PLACEHOLDER). Current `plant.yaml`, splits, and M4 3M results untouched. New splits in `experiments/splits/sumitomo/`. Same seeds, held-out rules, PPO budget, `log_std_init = -1`.
- Seeds: oracle/B2 seed 0; PPO 0–4 both envelope variants
- Question: Do the M3/M4 results hold on a more realistic actuator (ECY gearbox, 400 W servo medians, current lag / voltage limit / backlash on)?
- Result: Yes on the hypothesis-1 quantities that matter. Oracle 200-case feasible 63.0% unconstrained / 59.5% constrained (stability cost 3.5 pp) vs 71.5 / 67.5 (4.0 pp) on the current plant. Median constrained gains smaller (Kp 18 vs 78) because Kt is ~10×. B1 still 0% on validation. B2: 5 bins (first candidate that passed), val 38.7% all / 71.5% feasible vs 10-bin 45.8 / 69.3. Learned pass/fail still wins (median feas 0.972 vs graded 0.969); all-cases 0.529 vs 0.633 because only 540/1000 val cases are oracle-feasible (vs 649). Trainer wall 9.39 h (current-loop lag). Fingerprints of flag-off plant.yaml path unchanged. Comparison: `experiments/results/sumitomo/comparison.yaml`.
- Next step: Dami picks which config is primary. Do not resume M5 or eval test splits until then.

## 2026-10-28  B3 weight grid (declared before any B3 run)
- Commit: (this commit)
- Config: configs/train_b3.yaml weight_grid. Same PPO as M4 3M (`log_std_init = -1`). Tuning: seed 0, 1M episodes, at most 6 settings. Winner gets seeds 0–4 × 3M with M4 early stopping.
- Seeds: tuning seed 0; full run 0–4
- Question: Which hand-shaped weights to try, and how is the winner picked?
- Result: Six settings declared now, before any B3 training: (w_iae, w_os, w_ts) = (1,1,1) default; (3,1,1); (1,3,1); (1,1,3); (1,3,3); (3,1,3). Each scored by best validation success on oracle-feasible cases after 1M. B3 gets this tuning budget; our method (spec envelope) used fixed defaults with no tuning.
- Next step: run the 1M tuning, then the 5×3M winner.

## 2026-10-28  M4 integral-action diagnostic (3M best checkpoints, validation)
- Commit: (this commit)
- Config: best.zip via MANIFEST.csv; K_i floor 0.001 A/(rad·s). No retraining. No test splits.
- Seeds: 0–4, both variants
- Question: Where does chosen K_i sit, and do passes survive with K_i forced to the floor?
- Result: Every seed of both variants chooses K_i at the floor on 1000/1000 validation cases (p10=p50=p90=0.001). Forcing K_i to the floor leaves success unchanged (median feasible still 0.958 pass/fail, 0.951 graded; every original pass is kept). Load-band feasible success (pass/fail seed 0, typical): light 0.977, medium 0.958, heavy 0.935. Most passes survive with K_i off: steady-state error is met through the friction model. Paper limitations.
- Next step: M5 B3/B5.

## 2026-10-28  M4 3M PPO: pass/fail vs graded, paired seeds 0-4
- Commit: a1a2a23 (recorded in every output)
- Config: configs/train_m4_3m.yaml. Same PPO hparams as 250k plus `log_std_init = -1` (exploration rule). 3e6 episodes/seed, eval every 50k, early stop after 600k with no new val high, never before 1M. Training samplers only. No test splits.
- Seeds: 0–4, same seeds for both variants
- Question: With the raised budget and the pre-declared `log_std_init`, which envelope variant has the higher median best-validation success on oracle-feasible cases?
- Result: Pass/fail is the headline method under the pre-declared rule; graded is the ablation. The two are within seed variation of each other (median feasible 0.958 vs 0.951, overlapping ranges 0.948–0.966 vs 0.945–0.955). The rule was applied after two pre-declared changes: the budget was raised because both 250k curves were still rising, and the exploration rule triggered (`log_std_init = -1`). All-cases medians 0.633 vs 0.627; ranking identical. Per seed feasible / all / stop t: pass/fail 0.960/0.634/2.70M, 0.948/0.626/1.80M, 0.958/0.633/3.00M, 0.951/0.628/2.40M, 0.966/0.638/3.00M; graded 0.951/0.627/3.00M, 0.945/0.623/2.50M, 0.945/0.623/2.85M, 0.952/0.629/3.00M, 0.955/0.631/3.00M. Curves rise by ~0.5M then flatten; not still climbing at 3M. Do not extend. Trainer wall 4.21 h (process ~6.3 h). Figure: figures/m4_3m_learning_curves.png. Checkpoints listed in experiments/results/m4_3m/MANIFEST.csv (zips not in git). Validation refs: B1 0%, B2 0.458/0.693 feasible.
- Next step: M5 (B3 with log_std_init = -1, B5). Do not evaluate test splits until M6.

## 2026-10-27  M4 exploration rule applied
- Commit: (this commit)
- Config: configs/train_m4_3m.yaml; also applies to B3 later
- Seeds: n/a
- Question: Did the pre-declared first-50k clip rule trigger?
- Result: Yes. Median P(any gain at ±1) in the first-50k proxy (untrained PPO, 50k training-distribution actions per seed) is 0.681. Per-gain clip fractions are 0.316, 0.316, 0.317. Set `log_std_init = -1` for every PPO-trained method. No other hyperparameter changes.
- Next step: 3M training.

## 2026-10-27  B1 and B2 on validation
- Commit: (this commit)
- Config: B1 from experiments/results/m3_margin_zn.yaml; B2 from experiments/results/m3_noleak_b2_table.yaml. Neither tuned on validation.
- Seeds: n/a (fixed gains / table)
- Question: What is validation success (all cases and oracle-feasible) for B1 and B2?
- Result: B1 (ZN) 0/1000 all, 0/649 feasible. B2 (10-bin table) 458/1000 all (0.458), 450/649 feasible (0.693). Output: experiments/results/m4_val_baselines.yaml.
- Next step: 3M M4 vs these references on validation only. No test splits.

## 2026-10-27  M4 250k diagnostics (no new training)
- Commit: (this commit)
- Config: configs/train_m4.yaml checkpoints and TensorBoard under experiments/tb/m4_*
- Seeds: 0–4, both variants
- Question: How do reward, failure modes, action std, and bound clipping evolve, and where do gains land in the first vs last 50k?
- Result: The 250k trainer did not log reward or failure modes over time (no Monitor; one-step VecEnv). Those two are init-vs-final snapshots. TB `train/std` (median): starts at 1.0, ~0.63 (pass/fail) / 0.57 (graded) at 50k, ~0.32 / 0.29 at 250k. First-50k any-bound clip 0.681 (rule trigger). Last-50k: Kp and Kd unclipped, Ki at the floor in 97% (pass/fail) / 97% (graded) of actions; physical Ki p50 = 0.001. Failures, training-distribution median: init ~74% unstable, ~74% unsettled, 4% diverged; final unstable/unsettled/diverged ~3%/2%/0. Remaining misses are overshoot (pass/fail 0.85, graded 0.73), settle (0.50 / 0.39), rise (0.32 / 0.34). Mean reward init vs final: pass/fail −0.95 → 0.012; graded −8.71 → −2.10. Figures: figures/m4_diag_{std,clip,failures,reward,gains}.png. YAML: experiments/results/m4/diagnostics.yaml.
- Next step: 3M budget with log_std_init = -1.

## 2026-10-27  M4 exploration rule (pre-declared, before 3M runs)
- Commit: (this commit)
- Config: applies to every PPO-trained method (pass/fail, graded, and B3 later)
- Seeds: n/a
- Question: How is `log_std_init` chosen so it cannot be tuned after seeing the 3M results?
- Result: If the 250k diagnostics show more than half of actions clipped at a bound during the first 50k episodes, set `log_std_init = -1`. Otherwise keep the SB3 default. No other hyperparameter changes. Fixed before any 3M training. Trigger metric: median across seeds and variants of P(any of the 3 gains at ±1).
- Next step: diagnose the 250k runs, then apply this rule and raise the budget.

## 2026-10-27  M4 budget raise (reason logged before the 3M run)
- Commit: (this commit)
- Config: 3,000,000 episodes/seed, eval every 50k, early stop after 600k with no new validation high, never before 1M. Same seeds 0–4, both variants. Headline rule unchanged.
- Seeds: 0–4
- Question: Why raise the budget?
- Result: Both envelope variants were still improving at 250k, so the 250k winner is provisional. The budget is raised for both variants before reapplying the unchanged headline rule. If either variant is still rising at 3M, report that and do not extend the budget unprompted.
- Next step: apply the exploration rule from the diagnostics, then launch the 3M runs.

## 2026-10-27  22 retuned oracle sidecar passers
- Commit: e3d613c (retune), 685758d (summary count fix)
- Config: two-part stability; default oracle budget. Split npz not modified.
- Seeds: same per-split tagging seeds
- Question: Which previously passing tagged cases had PD-unstable saved gains, and did a retune recover them?
- Result: 22 passers (old_passed True, new_stable False on the saved gains). All 22 recovered with new PD-stable gains. Cases: validation 102, 136, 336, 625, 761; test_id 186, 392, 625, 702; heldout_interior 38, 89, 319, 374, 391, 743, 913; extrapolation_lo 165, 275, 459; heldout_specs 741, 853, 988. Feasible rates unchanged. Sidecars in experiments/results/oracle_tags/; flip list in stability_flips.csv.
- Next step: none; tagging verification approved.

## 2026-10-27  M4 PPO: pass/fail vs graded, paired seeds 0-4
- Commit: 6cbb4f3 (recorded in every output)
- Config: configs/train_m4.yaml. n_envs=64, n_steps=8, 250k episodes/seed, eval every 10k on validation. Reward yaml defaults unchanged. Training samplers only. No test splits.
- Seeds: 0–4, same seeds for both variants
- Question: Which envelope variant has the higher median best-validation success on oracle-feasible cases?
- Result: Graded wins (median feasible 0.230 vs 0.179). All-cases medians 0.149 vs 0.117; ranking identical. Per seed feasible / all: pass/fail 0.179/0.117, 0.156/0.102, 0.169/0.111, 0.185/0.121, 0.191/0.125; graded 0.257/0.168, 0.186/0.121, 0.217/0.142, 0.248/0.162, 0.230/0.149. Both stay at 0 until ~180–210k then climb; curves still rising at 250k. Wall 0.42 h. Figure: figures/m4_learning_curves.png. Checkpoints: experiments/results/m4/{variant}/seed{k}/{best,final}.zip.
- Next step: M5 (B3, B5). Do not evaluate test splits until M6.

## 2026-10-27  two-part stability refinement; retag flipped cases
- Commit: 494d6e8 (definition); tags rewritten on that hash
- Config: PD R <= 1 − 1e-9 and full-loop R < 1 + 1e-12. Default oracle budget. Split npz not modified.
- Seeds: same per-split tagging seeds as before
- Question: Do saved oracle gains still pass under the two-part check? If not, can a retune recover them?
- Result: 200-case set 0 flips. Sidecars: 35 saved-gain flips, all old_stable True → new_stable False (R_PD just above 1, R_full still inside). 22 of those were passers. Retune recovered all 22 with new PD-stable gains; the 13 already-infeasible cases stayed infeasible. Feasible rates unchanged: val 649/1000, test_id 652/1000, held-out interior 674/1000, extra lo 447/500, extra hi 172/500, held-out specs 545/1000. After retune, reanalysis flips = 0. (A summary-count bug treated Python True as not "True" and briefly printed 644 etc.; the CSV files were always 649/652/…)
- Next step: M4 training, validation only.

## 2026-10-27  tagging verification vs 59b8e1e
- Commit: (this commit)
- Config: oracle-dependent files only (plant, controller, sim, metrics, specs, rewards, stability, oracle)
- Seeds: n/a
- Question: Did tagging (HEAD 11d83db plus the uncommitted leakage fix) use the same oracle code as 59b8e1e? Was --allow-dirty passed?
- Result: plant.py, controller.py, sim.py, metrics.py, specs.py, rewards.py, stability.py, and zn.py are identical between 11d83db and 59b8e1e. oracle.py differs in git (unstable_search_score) but that file was already in the dirty tree when tagging ran and is exactly the 59b8e1e version, so the tags were produced with the committed oracle. Tags kept. --allow-dirty was not passed; no dirty-tree guard existed, so none fired. Guard added: `gaingen.runmeta.git_commit` refuses a dirty tree unless `--allow-dirty`.
- Next step: two-part stability check, then retag the flipped cases.

## 2026-10-27  oracle_feasible tagging of all saved splits
- Commit: (this commit; tagging process recorded HEAD 11d83db, working tree had the leakage fix)
- Config: default oracle budget A; pass = spec envelope AND R ≤ 1 − 1e-9. Split npz files not modified. Sidecars in experiments/results/oracle_tags/.
- Seeds: per-split seeds from configs/eval.yaml (101–106); per-case CMA seeds from SeedSequence(split seed)
- Question: What fraction of each split is oracle-feasible under the current stability definition, and where do in-distribution failures sit in (J_L, T_r_max)?
- Result: validation 649/1000 (64.9%); in-distribution test 652/1000 (65.2%); held-out interior 674/1000 (67.4%); extrapolation lo 447/500 (89.4%); extrapolation hi 172/500 (34.4%); held-out specs 545/1000 (54.5%). Wall 81 min, 8 workers. Map: figures/oracle_feasible_test_id.png — infeasible cases cluster at heavy J_L and tight T_r_max; the two empty vertical bands are the held-out interior load intervals. Each CSV has gains, R, four spec margins, objective, and which restarts passed.
- Next step: M4 plan is proposed, not started.

## 2026-10-27  B2 leakage fix: training-region tuning loads
- Commit: (this commit)
- Config: 10-bin table. Held-out [0.0135, 0.0186] and [0.0849, 0.117]. Overlapping bins (2 and 6) tune at lo, both interval endpoints, and hi.
- Seeds: 0
- Question: After removing held-out centers from B2 tuning, does the reference spec stay the same, and does 10 bins still pass at every bin?
- Result: Reference spec unchanged (T_r 0.1330 s, T_s 0.400 s, binding load 0.5). 23 search loads (was 21). 10/10 bins still pass. 50-load training-region grid 50/50. Near-ref (training loads only) 95.5% / 97.0% feasible (B1 ZN 0%). Bin-count under the same rule: 5 bins 3/5 (fail 2, 3); 7 bins 6/7 (fail 4); keep 10. Outputs: experiments/results/m3_noleak_b2_*.
- Next step: oracle_feasible tagging.

## 2026-10-27  splits written (no oracle_feasible tags)
- Commit: working tree after 11d83db
- Config: configs/eval.yaml. 10-bin B2 (n_bins selected from [5, 7, 10]). Held-out loads re-centered to [0.0135, 0.0186] (bin 2) and [0.0849, 0.117] (bin 6). Spec box T_r [0.05, 0.08] AND OS [0.05, 0.10]. B2 reference spec T_r 0.133 s, OS 0.13 is outside it.
- Seeds: val 101, test_id 102, heldout_interior 103, extra_lo 104, extra_hi 105, heldout_specs 106
- Question: Write the approved splits, with held-out loads inside single 10-bin bins and away from edges.
- Result: experiments/splits/{validation,test_id,heldout_interior,extrapolation_lo,extrapolation_hi,heldout_specs}.npz plus meta.yaml. Sizes 1000 / 1000 / 1000 / 500 / 500 / 1000. Leakage test: no train/validation sample in a held-out load interval or the spec box.
- Next step: wait. Do not tag oracle_feasible. Do not start real training.

## 2026-10-27  PPO smoke on arm64, NumPy 2
- Commit: working tree after 11d83db
- Config: configs/train_ppo.yaml (smoke budget). `.venv-arm` Python 3.11.11, `platform.machine()=arm64`, numpy 2.3.5, torch 2.14.1, SB3 2.9.2, gymnasium 1.4.0. NumPy was not downgraded. Pins in pyproject.toml.
- Seeds: 0
- Question: Does PPO train, save, and reload on this machine with NumPy 2?
- Result: `tests/test_train_smoke.py` passed (2048 steps, 1 seed, save and reload) in 26 s. x86_64 `.venv` still has torch 2.2.2, which cannot `as_tensor` NumPy 2; PPO uses `.venv-arm`.
- Next step: real training waits.

## 2026-10-27  B2 bin-count rule: keep 10
- Commit: working tree after 11d83db
- Config: `gain_table.n_bins_candidates: [5, 7, 10]` decided in advance. Oracle search uses r_fail − min(R−1, 1) for unstable candidates. Same reference spec T_r 0.1330 s.
- Seeds: 0
- Question: What is the smallest candidate bin count where every bin has stable passing gains at lo/center/hi?
- Result: 5 bins: 3/5 pass (bins 2 and 3 fail), grid 31/50, near-ref 55.0% / 55.3% feasible. 7 bins: 6/7 pass (bin 4 fails), grid 44/50, near-ref 87.0% / 87.4% feasible. 10 bins: 10/10 pass, grid 50/50, near-ref 98.5% / 99.0% feasible. Keep 10. Outputs: experiments/results/m3_bins{7,10}_*.
- Next step: re-center held-out loads and write splits.

## 2026-10-27  oracle stability gradient (search only)
- Commit: working tree after 11d83db
- Config: plant defaults unchanged. RL rewards unchanged (unstable is still a flat r_fail). Oracle/B2 search: unstable → r_fail − min(R − 1, 1); B2 uses the worst load's score.
- Seeds: 0
- Question: Does a radius slope let CMA climb back to stable passing gains for B2 bins?
- Result: 5-bin table 3/5 (was 2/5 under cap-at-0), grid 31/50 (was 25/50), near-ref 55.0% / 55.3% (was 35.5% / 35.7%). Failing bins sit just outside the unit circle (worst obj about −0.3). Outputs: experiments/results/m3_grad_b2_*.
- Next step: apply n_bins_candidates [5, 7, 10].

## 2026-10-27  rerun under corrected stability check (1e-9, drop integrator at Ki=0)
- Commit: 11d83db (definition); results on that commit. Oracle search still capped unstable at 0.
- Config: `stability.radius_margin` 1e-9. Plant and spec-range defaults unchanged.
- Seeds: 0
- Question: What moved vs the 1e-6 rerun (m3_stable_*)?
- Result: Oracle 135/200 (67.5%, was 134/200 67.0%); one flip, case 147 False→True, R=0.99999994; passer median Kp/Ki/Kd 78 / 0.113 / 1.77 (was 73.1 / 0.427 / 1.78); bound hits 5/200, 2 passers (was 3/200, 0 passers). B2 reference spec unchanged: T_r 0.1330 s, T_s 0.400 s, OS 0.13, A 0.57, binding 0.5. B2 table 2/5 bins (was 1/5), grid 25/50 (was 14/50), near-ref 35.5% / 35.7% feasible (was 20.5% / 19.8%). ZN R unchanged 0.9875 / 0.9979 / 1.0024 (unstable at max); near-ref ZN 0%. Light-load 26/30 (was 25/30); Ki=0 e_ss≤1% 30/30; Ki=0 official pass 26/30 (was 0/30, disconnected pole at 1). Outputs: experiments/results/m3_margin_*.
- Next step: oracle stability gradient, then B2 rebuild.

## 2026-10-27  correction: stability margin 1e-9, drop integrator at K_i = 0
- Commit: (this change; corrects dbf5650)
- Config: configs/plant.yaml `stability.radius_margin: 1e-9` (was 1e-6). Plant parameter defaults unchanged.
- Seeds: none (definition correction)
- Question: The 1e-6 margin was flagging slow but stable integrator poles (K_i ≈ 0.02, K_p ≈ 50–100 → pole about 1 − 2e-7 to 4e-7). K_i = 0 PD was failing on a disconnected pole at 1.
- Result: Margin is numerical only (1e-9). K_i == 0 drops the integrator from the closed-loop matrix (same as the study's pid_closed_loop_radius). Tests: small-K_i PI passes, K_i = 0 PD passes, B2 bin-2 high-gain case still fails.
- Next step: rerun oracle 200, light-load, ZN R, and B2 under the corrected check.

## 2026-10-27  study rerun under stability-as-pass
- Commit: dbf5650 (definition); results on that commit
- Config: plant defaults unchanged; `stability.radius_margin` 1e-6; oracle budget A; B2 search/table as in baselines.yaml
- Seeds: `--seed 0`, same 200 cases as m3_gain_range_check.py
- Question: With frictionless linear stability required to pass, what are oracle feasibility, B2's reference spec and table, ZN's R, and light-load e_ss reachability?
- Result: Oracle 134/200 (67.0%) feasible; passer median (K_p, K_i, K_d) = (73.1, 0.427, 1.78); 3/200 cases hit a gain bound, none of them passers. B2 reference spec unchanged: T_r 0.1330 s, T_s 0.400 s, OS 0.13, A 0.57, binding load 0.5 kg·m². The table itself is weak: only bin 0 finds one gain set stable at all three bin loads (1/5 bins); 14/50 on the reference grid; near-reference B2 20.5% (19.8% on oracle-feasible). ZN R = 0.9875 / 0.9979 / 1.0024 at min/nominal/max (unstable at max); near-reference ZN 0%. Light-load: 25/30 official passes (all 15 loose; 10/15 on the tight T_r=0.09 reference). e_ss ≤ 1% is reachable at min, nominal, and max across the A grid. With K_i=0, e_ss ≤ 1% still holds 30/30, but official pass is 0/30 because the integrator pole at 1 is not stable. Outputs: experiments/results/m3_stable_*.
- Next step: report to Dami. No real training. Splits remain a proposal only.

## 2026-10-27  reward definition: frictionless linear stability is required to pass
- Commit: (this change; study it cites is d454e8c)
- Config: configs/plant.yaml `stability.radius_margin: 1e-6` (new). Plant parameter defaults unchanged. Output-side feedback remains the default; motor-side stays a config option.
- Seeds: none (definition change). Study hashes at d454e8c: summary.csv SHA-256 e3496b151930309357914278801c6a59eb148d1c3216e12f1dcaff1114111bcb; cases.csv 7402ba06eb4b20d697c278ec934dbc085520cd121ac710990fb020dd88c40452; creep.csv 62669b65e6a76ed398b49e6736d3e6a09cb01b2ccd09498e0b5a170009f35650.
- Question: Dami, 2026-10-27: make frictionless linear stability part of the pass condition for every method. Study d454e8c showed the unconstrained oracle is 71.5% feasible but 99.5% of those gains have R ≥ 1 on the frictionless plant; requiring R ≤ 1 − 1e-6 costs about 4 points (67.5%) and drops median K_p from 197 to 78.
- Result: `gaingen.stability.closed_loop_radii` / `is_stable` is the one check. R is the spectral radius of the discrete PID loop (filter + integrator kept even at K_i = 0) on the linear plant (tanh friction, saturation, backlash off; compliance, viscous damping, eta on), exact ZOH at the control rate. Stable iff R ≤ 1 − radius_margin. Unstable gains get r_fail in pass/fail, graded, and B3; no graded stability term. Env info carries `radius` and `stable`. `oracle_feasible` is now “meets specs and is stable”; the oracle search caps unstable candidates at 0 so CMA still sees spec quality among them.
- Next step: rerun the 200-case oracle, B2 reference search + table, ZN R, and the light-load check under the new definition (study runs). VecEnv and PPO smoke. No real training, no test splits.

## 2026-10-26  M3: stability sensitivity study (no defaults changed)
- Commit: working tree on 54821d5 (helpers: variant_config, motor feedback flag defaulting to output, oracle require_linear_stability; plant.yaml default still output, 10 substeps)
- Config: configs/baselines.yaml stability_study (omega_eps x 0.25/0.5/2/4, c_s x 0.5/2, n 200, seed 0). Smaller omega_eps raises substeps so friction stiffness stays < 1 (21 and 11 vs 10).
- Seeds: same 200 cases and per-case CMA seeds as m3_gain_range_check.py --seed 0
- Question: How much do oracle feasibility, B2, and frictionless linear instability depend on omega_eps and c_s? What does requiring linear stability cost? Does motor-side feedback change the picture? Is B2's tiny K_i doing the e_ss work, or is it creep?
- Result: Tanh slope at rest, output side, is N² tau_c / omega_eps = 125 N·m·s/rad (confirmed). Oracle feasible rate stays 70.0–71.5% across all omega_eps and c_s (default 71.5%); pass/fail flips vs default are 0–3 of 200. Frictionless spectral radius ≥ 1 remains ~99% of oracle gains and 87% of B2 (lo, center, hi); c_s x0.5 makes all 15 B2 points unstable. Constrained oracle (must have radius < 1): feasible 67.5% (8 losses, no gains), passing gains smaller (median K_p 78 vs 197, K_d 1.77 vs 3.04), 0% of passers unstable. Motor-side feedback: same 71.5% feasible, 0 flips, but only 48.5% have radius ≥ 1; median K_p 779, K_d 17.6. Light-load creep: 15/15 pass at every omega_eps; median time to stay in the 1% band 0.13–0.15 s, none after 1.7 s. Default B2 on the 50-load reference grid: 48/50 with the table gains, and 48/50 with K_i set to 0; bins 0–3 have K_i 0.017–0.050, so e_ss is met by creep, not integral action. Outputs: experiments/results/m3_stability_study_summary.csv, _cases.csv, _creep.csv.
- Next step: stop and wait for Dami. Defaults unchanged.

## 2026-10-26  M3: linear closed-loop stability of oracle gains (diagnostic)
- Commit: 64b5a4f
- Config: plant defaults; for the linear plant, saturation and Coulomb friction off (as in B1). Variant: friction replaced by its tanh slope at rest (b_m + tau_c/omega_eps).
- Seeds: none (uses saved oracle gains)
- Question: Why do the B2 bin-2 gains fail only for J_L of 0.033 to 0.035 (a 2.6% error that never settles, while neighbouring loads settle in 0.1 s)? And does the same mechanism affect oracle gains in general?
- Result: The bin-2 failure is a limit cycle at about 350 rad/s. With saturation off it diverges at all three bin loads; with friction off it never settles. On the frictionless linear plant, the full discrete PID loop is unstable for 199 of 200 range-check cases, all 143 passing cases included (median spectral radius 1.026, max 1.154), for 30 of 30 light-load cases, and for 13 of the 15 B2 bin-load points. The unstable mode is the compliance mode (0.87 to 1.02 times its frequency). Even the rigid-body rule gains go unstable on that plant above a bandwidth of about 45 rad/s (radius 1.034 at 60 rad/s). With the tanh slope at rest added as viscous damping (0.05 N·m·s/rad motor side, 5,000x b_m), 138 of the 143 passing cases are locally stable. So the oracle's successes depend on friction damping the lightly damped compliance mode (zeta 0.04 to 0.09). Larger motions, where the tanh saturates, can sustain a limit cycle, as in the B2 window. Output: experiments/results/m3_linear_stability.csv.
- Next step: report to Dami before M4; the decision is his. Nothing changed.

## 2026-10-26  M3: B2 gain table
- Commit: 29bc9b6 (build and check script); results committed in 64b5a4f
- Config: configs/baselines.yaml gain_table (5 bins, check: 50 reference loads, 200 near cases, factor 1.25); oracle budget A; reference spec from experiments/results/m3_b2_reference_spec.yaml (T_r 0.1330, T_s 0.4, OS 0.13, A 0.57)
- Seeds: scripts/m3_b2_table.py --seed 0 (build and check rngs spawned from SeedSequence(0))
- Question: Build B2 (each bin tuned for its worst of lower edge, center, upper edge). How does it do at and near the reference spec?
- Result: All 5 bins pass at all three of their loads; worst-case objectives 1.741, 1.672, 1.564, 1.385, 1.085 (lightest bin to heaviest). Gains (K_p, K_i, K_d): (169, 0.021, 2.41), (104, 0.050, 2.02), (88, 0.033, 2.33), (105, 0.017, 3.54), (187, 0.49, 8.40). Reference spec on 50 log-spaced loads: 48/50 pass; it fails at 0.0328 and 0.036 kg·m² (bin 2, a limit cycle; see the stability entry). Near-reference specs (200 cases, each spec within x1.25, random training loads): oracle-feasible 99.5%; B2 success 91.0% on all cases and 91.5% on oracle-feasible ones; B1 ZN 0% (overshoot). Per bin, on feasible cases: 85, 95, 92, 100, 85%. Not the M6 evaluation (no test splits yet). Outputs: experiments/results/m3_b2_table.yaml, m3_b2_check.csv.
- Next step: score B2 in M6.

## 2026-10-26  M3: B1 Ziegler-Nichols
- Commit: 9cf48ba (run from the working tree on parent 2a5fb2b; the code was committed unchanged)
- Config: configs/baselines.yaml zn (classic rule 0.6 / 1.2 / 0.075; 200,000 frequency points; sweep horizon 6 s, 30 bisection steps); plant defaults with saturation and Coulomb friction off for tuning
- Seeds: none (deterministic)
- Question: K_u and T_u at the nominal load (0.05 kg·m²) from the discrete loop's frequency response, cross-checked with a P-only simulation sweep. Are the ZN gains inside the policy's ranges?
- Result: There is one phase crossover below Nyquist, at 30.31 rad/s. Frequency response: K_u 32.171 A/rad, T_u 0.2073 s. Sweep: K_u 32.171 A/rad (+0.00%), T_u 0.2073 s (-0.02%). The crossover comes from the zero-order-hold lag against the viscous-damping lead, not from the compliance mode. ZN gains: K_p 19.30, K_i 186.2, K_d 0.500, all inside the ranges. Sanity run on the full nonlinear plant, A in {0.2, 0.57, 1.6}: the min and nominal loads settle, except nominal at A 0.2, but overshoot is 20 to 64%. The max load is unsettled at every A (current saturated 32 to 65% of the time). Output: experiments/results/m3_zn.yaml.
- Next step: score B1 in M6 with the full protocol.

## 2026-10-26  M3: gain-range check (oracle gains vs configured bounds)
- Commit: 9cf48ba (same note as above)
- Config: oracle budget A; gain ranges K_p [0.1, 1e4], K_i [1e-3, 1e5], K_d [1e-3, 1e2]
- Seeds: the same 200 cases and per-case seeds as the budget check (--seed 0)
- Question: Do oracle gains press against the gain bounds? (Rule: report, never widen.)
- Result: 143 of 200 cases pass, versus 71.5% (143) in the budget check, so the runs are consistent. No upper-bound hit (|action| > 0.99) on any gain. K_p spans 75 to 2,060, well inside. K_i sits at its lower "off" bound in 9 cases (6 passed, 3 failed), which is the intended "term off". K_d comes closest to its upper bound: max 93.1 (action 0.988), 7 cases above action 0.9 (3 passed), all at J_L 0.17 to 0.42. The K_d action correlates with log J_L at 0.73. The 4 near-bound failures are tight-rise-time specs at heavy loads (T_r_max 0.03 to 0.09 s), probably current-limited, but not tested with a wider K_d bound. Output: experiments/results/m3_gain_range_check.csv.
- Next step: report to Dami. Ranges unchanged.

## 2026-10-26  M3: creep diagnostic for the light-load check
- Commit: e2a8dad (deterministic resimulation, no oracle rerun)
- Config: plant defaults; gains from experiments/results/m3_light_load.csv (seed 0 oracle)
- Seeds: none needed (no noise)
- Question (Dami): Does light-load success with e_ss <= 1% depend on slow creep through the tanh friction, which true stiction might not allow? "Late" means entering the 1% band for good after 1.7 s (the last 300 ms).
- Result: 0 of 26 passing cases are late. The time to enter and stay in the 1% band: min load 0.04 to 0.15 s, nominal 0.12 to 0.30 s, max 0.21 to 0.57 s. Entry happens during the transient, not through end-of-horizon creep. With K_i = 0 and the same K_p and K_d, entry time is unchanged in 24 of 26 cases. The integral term is mostly idle; the one exception is nominal, A 0.57, loose spec, where without K_i the error reaches the band only at the horizon. Risk that remains: in 11 of 26 cases the P-only friction deadband tau_c/(K_t K_p) exceeds e_ss_max (up to 4.4x, at nominal A 0.2). Those responses enter the band while still moving, so a real stiction plant might stop them earlier, outside the band. Output: experiments/results/m3_creep_check.csv.
- Next step: no change to the plant. Light-load results are not driven by late creep, but the 11 deadband > e_ss_max cases are candidates for the post-M6 stiction robustness check.

## 2026-10-26  M3: B2 reference spec search
- Commit: ff4f4c8
- Config: configs/baselines.yaml (gain_table: 5 bins; reference A 0.57, OS 0.13; rise_search step_ratio 1.05, extra_steps 1), oracle budget A
- Seeds: scripts/m3_b2_reference_search.py --seed 0 (oracle seeds spawned per step from SeedSequence(0))
- Question: The center reference spec (T_r 0.09 s) is infeasible at the heaviest bin. What is the smallest T_r_max (on the ×1.05 grid from 0.09 s, with T_s_max = max(0.4, 2 T_r_max)) that the oracle meets at the lower edge, center, and upper edge of every bin? Procedure from Dami.
- Result: 11 unique loads (bin edges 0.005, 0.01256, 0.03155, 0.07924, 0.1991, 0.5 kg·m² plus 5 centers). Trace: T_r 0.0900 and 0.0945 fail at 0.3155 and 0.5. Steps 0.0992, 0.1042, 0.1094, 0.1149, and 0.1206 fail only at 0.5. All 11 pass at 0.1266. The binding load is 0.5 kg·m², the upper edge of the heaviest bin. Reference spec, one step looser: T_r_max 0.1330 s, T_s_max 0.400 s (the 2·T_r rule never binds), OS_max 0.13, A 0.57 rad. 93 s on 8 workers. Outputs: experiments/results/m3_b2_reference_search.csv (per step and load), m3_b2_reference_spec.yaml.
- Next step: build the B2 table (worst-case oracle per bin) for this spec, after the gain-range check and B1.

## 2026-10-26  M3: B4 oracle budget check (default vs larger budget)
- Commit: 55efdd8 (run from the working tree on parent 8387e3b; the code was committed unchanged as 55efdd8)
- Config: configs/baselines.yaml (A: pop 16, 60 gens, 3 restarts; B: pop 32, 100 gens, 5 restarts; sigma0 0.3, m_cap 1), plant/specs/rewards defaults
- Seeds: scripts/m3_oracle_budget_check.py --seed 0, 200 cases (sample_specs + log-uniform loads over the full training range), each case's CMA-ES seeded from the same per-case seed for A and B
- Question: Is budget A enough? Dami's rule: fewer than 1% of cases may flip pass/fail between A and B.
- Result: 0 of 200 flips. Both budgets find 71.5% of random cases oracle-feasible. On cases both pass, the median objective gain from B is 0.0000 (max 0.129). Mean wall time per case on 8 single-thread workers: A 5.5 s, B 32.3 s. Output: experiments/results/m3_oracle_budget.csv.
- Next step: use budget A for B4 and B2. The gain-range check and B1 come next.

## 2026-10-26  M3: B4 light-load check
- Commit: 55efdd8 (same note as above)
- Config: configs/baselines.yaml budget A; specs "loose" (T_r 0.4, T_s 1.0, OS 0.25) and "reference" (T_r 0.09, T_s 0.4, OS 0.13, from configs/baselines.yaml)
- Seeds: scripts/m3_light_load_check.py --seed 0
- Question: Is e_ss <= 1% of A reachable at the min, nominal, and max training loads for A in {0.2, 0.4, 0.57, 0.8, 1.6} rad, and how much K_i does it need?
- Result: Under the loose spec, all 15 cases pass, with e_ss/A <= 0.17%. K_i is mostly near its "off" end; the only bound hit is K_i at the lower bound (nominal, A 0.2). The friction deadband tau_c/(K_t K_p) reaches 4.4x e_ss_max, yet e_ss still goes to about 0. Check: with K_i = 0 exactly, the error creeps from 0.17% at 0.5 s to 0.01% at 2 s. The tanh friction has no breakaway, so near zero speed it acts as viscous damping (tau_c/omega_eps = 0.05 N·m·s/rad, motor side). The deadband never appears, so the derived A lower bound is conservative under this model. Plant not changed. Under the reference spec, all min-load and nominal-load cases pass. At the max load (0.5 kg·m²), it fails for A >= 0.4, including the reference A of 0.57 (best t_r 0.121 s against 0.09 s), so the current limit bounds the rise time. Output: experiments/results/m3_light_load.csv.
- Next step: B2 is blocked by Dami's rule (the reference spec must be oracle-feasible in every bin), pending his decision. Ask whether a stiction model (behind a flag) is wanted.

## 2026-10-26  Reward-definition change: r_fail below the variant floor
- Commit: de9d6d8
- Config: configs/rewards.yaml (new), configs/specs.yaml (overshoot floor)
- Seeds: test property check uses np.random.default_rng(0), 20,000 settled episodes plus an all-capped worst case
- Question: Does a diverged or unsettled run always score below every settled run? With the original fixed r_fail = -2, no: the graded reward reaches -8 (4 terms x v_cap 2), so an unsettled run could outscore a settled run with large violations.
- Change (approved by Dami): r_fail = (reward floor of the active variant) - 1, computed in code from w_i and v_cap. Graded: -8 - 1 = -9. Pass/fail: 0 - 1 = -1. The cliff is intentional.
- Result: test_every_non_failed_episode_scores_strictly_above_r_fail passes for both variants; the minimum settled reward equals the floor exactly. A real diverged metrics result (inf values) gets r_fail under both variants, with NumPy floating-point errors set to raise.
- Also decided: B3 hand-shaped reward is spec-normalized. B3 weights are PLACEHOLDERs (all 1.0, diverged penalty -10) until its M5 tuning budget on the validation split. The envelope reward keeps fixed defaults (w_i = 1, v_cap = 2) and gets no tuning.
- Next step: Gymnasium env.

## 2026-10-26  Plant input validation (validation-only change)
- Commit: 92f25aa (parent 01043ce)
- Config: configs/plant.yaml (unchanged)
- Seeds: deterministic runs; noise check with np.random.default_rng(1)
- Question: Does adding input checks to `plant.derivatives`, `plant.rk4_step`, and `simulate_step` (J_L, J_m, k_s, N finite and strictly positive) change any physics output? Approved by Dami.
- Result: No. Full suite before (52 passed) and after (79 passed, 27 new rejection tests). SHA-256 fingerprints of the outputs were identical before and after:
  - scipy linear match, compliant: y hash c25c576c6a84c8bf, max error per case 3.01e-10, 1.72e-09, 6.33e-10, 3.79e-08 rad
  - scipy linear match, rigid: y hash b8339db0e1ab9dcb, max error per case 3.3e-15, 1.3e-15, 2.1e-15, 2.0e-15 rad
  - lossless energy (J_L min/nominal/max): hash 1de222165d2aba86, relative drift 3.07e-05, 4.22e-07, 5.38e-08
  - passive energy with losses: hash 3a98bd4695fb71f5, max per-step relative increase 7.5e-30
  - nonlinear batch: y hash 81bd595ea1ea7b94, i_cmd hash 54e01bfe0c41f90f; seeded noise run y hash 1f768a4cbf8340a7
- Next step: M1 metrics.
- Standing rule: if omega_eps changes (real actuator data), rerun the passivity test before anything else.
