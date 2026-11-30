# Worker brief: cert (milestone B3, CLAUDE_PART_B.md section 6)

Branch `pb-cert`, worktree `/Users/damithomas/Documents/MEng Research/lmc-cert`, cmux workspace `cert`. The lead is the session in the `lead` workspace.

## What you own

- `docs/part_b_certificate.md` (new; the old rate-bound note is `docs/part_b_rate_bound_draft.md` and stays as it is)
- `src/gaingen/adaptive/certificate.py`
- `src/gaingen/adaptive/projection.py` (new)
- `tests/part_b/test_cert*.py`
- `tests/part_b/test_projection*.py`
- `scripts/part_b/b3_*.py` (new scripts for the stage 2 checks and the counterexample search)

You import `gaingen.stability`, `gaingen.baselines.zn`, and the rest of Part A read-only and never edit them. `configs/part_b/adaptive.yaml` belongs to the lead. If you need a value added or changed there, notify the lead with the exact lines.

`scripts/part_b/counterexample.py` and `src/gaingen/adaptive/rate_bound.py` are the 2026-11-06 pilot record. Leave them alone. The new counterexample search goes in a new `scripts/part_b/b3_*.py` script.

## Starting point

`part-b` at the commit this brief was added in has a work-in-progress dwell-time Lyapunov certificate in `certificate.py` (class `CertificateModel`, with the projection inside it) and 9 linear-model tests in `tests/part_b/test_certificate.py`. That draft is not approved (decision log, 2026-11-29). You may keep it, change it, or replace it, as long as the result meets section 6.

## Stage 1

1. The derivation in `docs/part_b_certificate.md`, with every assumption stated (6.1 item 3). It must address each complication in 6.2: non-collocated feedback across the compliance, the integral term, discrete-time updates at the decision rate and the 1 kHz PID, current saturation and friction, and the feedforward equilibrium.
2. An evaluation of all three candidate approaches in 6.3 (motor-side feedback, rigid-body energy with a verified margin, frozen-time plus slow variation), with a recommendation. Write it in the same doc.
3. The K_i proposal (6.3): K_i in the energy function with explicit conditions, or K_i held after the first decision. Say which and why.
4. The projection operator in `projection.py`, vectorized, with the 6.4 unit tests: the output always satisfies the certificate; projecting twice equals projecting once; a proposal that already satisfies it passes through unchanged; the change is minimal within tolerance against a brute-force search on small cases.
5. Constant gains: the certificate accepts exactly what Part A's frozen check accepts when nothing changes (6.4).
6. Checks on the linear model.
7. Speed (6.1 item 5): projection for a batch of 64 in under 1 ms on CPU. Measure it and report the number, even if it misses.

Implement the frozen interface in `src/gaingen/adaptive/interfaces.py`: `certificate_ok(gains_prev, gains_next, state, cfg)` in `certificate.py`, `project(gains_prev, gains_proposed, state, cfg)` in `projection.py`, both taking `CertificateContext` as `cfg`, with exactly the stub signatures. `tests/part_b/test_interfaces.py` checks those signatures once your functions exist. If the interface is wrong for your certificate, notify the lead with the exact change. Don't work around it.

## Stage 2 (start whenever stage 1 is far enough along; B1 is already in `part-b`)

1. Nonlinear energy check (6.4): over at least 1,000 random gain schedules that satisfy the certificate, on the full nonlinear plant with randomized parameters, the energy function never increases beyond integration tolerance during regulation with no external input.
2. Counterexample search (6.4): CMA-ES for a gain schedule where every individual gain set passes Part A's frozen check yet the time-varying loop gains energy or diverges. Report the best one found, or none found within a stated budget. Declare the budget in the script before running it.

Both run as long jobs (see Long runs) from a committed tree. The scripts refuse a dirty tree unless `--allow-dirty`, and a run made that way doesn't count. Outputs go to a new directory, `experiments/results/part_b/b3/`, written only by the scripts. Never edit an existing results file.

Results from stage 2 go into `docs/part_b_certificate.md` with the commit hash of the run.

## Done means

Stage 1 and stage 2 both committed on `pb-cert`, with a final summary in your session covering: the recommended approach and why, the K_i proposal, the projection test results, the 1 ms timing, the nonlinear check result, the counterexample result, test counts, open questions, and anything you were unsure of. Then notify `[cert] done` and stop. B3 is a STOP milestone, so nothing you write counts as approved.

## Environment

The Python environment is shared with the main repo. Run everything from your worktree root with `PYTHONPATH=src`, so imports resolve to your branch and not to the main repo:

```bash
PY="/Users/damithomas/Documents/MEng Research/Learned Motor Control/.venv-arm/bin/python"
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_part_a_regression.py
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_cert*.py tests/part_b/test_projection*.py tests/part_b/test_interfaces.py
PYTHONPATH=src "$PY" -m pytest -q      # full suite, about 1 minute
```

## Rules for every worker

- Edit only the files you own. If you need a change elsewhere, stop and describe it in a notification. Don't make it.
- Write the failing test first, then the code. Run your own tests plus the Part A regression test before every commit.
- Small commits with clear messages, on your branch only. Never touch CLAUDE.md, CLAUDE_PART_B.md, splits, tags, or results directories.
- Nothing longer than about 10 minutes runs in your session. Long jobs go to the runs workspace (see below).
- Don't change any definition, range, threshold, or interface. If the interface is wrong, notify the lead with the exact change you need and wait.
- When done: run your full test set, commit, and post a final summary in your session: what you built, test counts, open questions, and anything you were unsure of. Then notify and stop.
- Never declare success on a test you skipped or weakened. Report it instead.

## Notifications

Use `cmux notify` only for these events, so a notification always means something:

| Event | Command |
|---|---|
| Finished the milestone | `cmux notify --title "[cert] done" --body "<what's ready>, <test count>"` |
| Blocked or needs a decision | `cmux notify --title "[cert] needs you" --body "<the question>"` |
| A test failure you can't fix | `cmux notify --title "[cert] failing" --body "<test name>"` |

To reach the lead directly, use `cmux agent message lead "<text>"`. Never type into another workspace's terminal, except to start a long job in `runs` as below.

## Long runs

Run every long job in the `runs` workspace with `nohup`, logged to a file outside the repos, ending with a notification. Start it from your worktree on a committed tree, so the output records your commit hash:

```bash
cmux send --workspace workspace:1000000004 "cd '/Users/damithomas/Documents/MEng Research/lmc-cert' && nohup sh -c 'PYTHONPATH=src \"/Users/damithomas/Documents/MEng Research/Learned Motor Control/.venv-arm/bin/python\" scripts/part_b/b3_<job>.py && cmux notify --title \"[runs] cert-<job> done\" --body \"/Users/damithomas/Documents/MEng Research/lmc-logs/cert-<job>.log\"' > '/Users/damithomas/Documents/MEng Research/lmc-logs/cert-<job>.log' 2>&1 &\n"
```

Record the commit hash in the job's output. A killed run restarts from scratch.

`cmux send` and `cmux read-screen` take a ref, not a name: `runs` is `workspace:1000000004`. `cmux agent message` and `cmux notify` work with names.
