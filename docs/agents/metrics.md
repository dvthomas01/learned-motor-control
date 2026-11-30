# Worker brief: metrics (section 5.4 and the B1/B2 audit)

Branch `pb-metrics`, worktree `/Users/damithomas/Documents/MEng Research/lmc-metrics`, cmux workspace `metrics`. The lead is the session in the `lead` workspace.

## What you own

- `src/gaingen/adaptive/metrics.py`, for additions only. The B2 functions already in it (`peak_deviation`, `recovery_time`, `limit_cycle`, `energy_growth`, `intervention_stats`, `segment_stability`, `episode_outcome`) stay exactly as they are. If the audit finds a bug in them, report it. Don't fix it.
- `tests/part_b/test_cost_metrics.py` (new), for the 5.4 functions.
- `tests/part_b/test_audit_*.py` (new), for missing B1 or B2 tests.
- `docs/agents/b1_b2_audit.md` (new).

Everything else is read-only for you, including every existing test file.

## Task 1: section 5.4 cost and practicality metrics

Implement the three stubs in `src/gaingen/adaptive/interfaces.py`, in `metrics.py`, with exactly the stub signatures:

- `decision_time_s(decide, observation, repeats)`: median wall time of one decision (policy plus projection) at batch 1 on CPU, in seconds.
- `count_simulated_episodes(run)`: runs `run()` and counts the episodes it simulates through `gaingen.sim.simulate_step` and `gaingen.adaptive.sim.simulate_schedule`, including tuning and oracle calls. Returns `(result, count)`. Callers import these functions by name, so check that your counter really sees calls made through every import path the repo uses, and test that.
- `plot_gain_trajectories(t, schedules, path)`: K_p, K_i, K_d against time for one case, one line per method.

`tests/part_b/test_interfaces.py` checks the signatures once your functions exist. If a signature is wrong for the job, notify the lead with the exact change. Don't work around it.

## Task 2: audit B1 and B2

For every required test listed under B1 and B2 in CLAUDE_PART_B.md section 11, confirm three things:

1. A test exists. Name the file and the function.
2. It really checks what the brief says. Read the assertion, not the test name. A test that checks something weaker (a looser tolerance than "bit-identical", a single case where the brief says "each", a property that holds trivially) doesn't count.
3. It passes.

Write the results to `docs/agents/b1_b2_audit.md` as a table: brief item, test, what it actually checks, verdict (covered, weak, missing), and a note. For each weak or missing item, write the test in `tests/part_b/test_audit_*.py` and commit it. If a new test fails because the code is wrong, keep the test, mark it `xfail(strict=True)` with the reason, and report the bug in the audit and in a `[metrics] needs you` notification. Don't fix the code.

The B1 list: constant schedule bit-identical to the fixed-gain path; bumpless gain changes for K_p, K_i, and K_d each; no events identical to Part A; the analytic torque-step steady-state error with K_i = 0 and no feedforward; payload change conserves angular momentum at the switch; impact momentum change equals the pulse integral; feedforward with an exact estimate leaves the integrator near zero while holding; randomization draws in range, seeded, and reproducible; batched and single-environment results identical; Part A's energy and passivity tests still pass with every new feature off.

The B2 list: recovery time and peak deviation on analytic disturbed responses with known answers; the limit-cycle detector fires on a sustained oscillation and stays silent on a decaying one; the energy-growth detector on synthetic signals; the per-segment frozen stability check; divergence and unsettled flags checked before any arithmetic.

## Done means

Both tasks committed on `pb-metrics`, with a final summary in your session covering: what you built, test counts, the audit verdicts in one line each, every bug you found, open questions, and anything you were unsure of. Then notify `[metrics] done` and stop.

## Environment

The Python environment is shared with the main repo. Run everything from your worktree root with `PYTHONPATH=src`, so imports resolve to your branch and not to the main repo:

```bash
PY="/Users/damithomas/Documents/MEng Research/Learned Motor Control/.venv-arm/bin/python"
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_part_a_regression.py
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_cost_metrics.py tests/part_b/test_audit_*.py tests/part_b/test_interfaces.py
PYTHONPATH=src "$PY" -m pytest -q      # full suite, about 1 minute
```

## Rules for every worker

- Edit only the files you own. If you need a change elsewhere, stop and describe it in a notification. Don't make it.
- Write the failing test first, then the code. Run your own tests plus the Part A regression test before every commit.
- Small commits with clear messages, on your branch only. Never touch CLAUDE.md, CLAUDE_PART_B.md, splits, tags, or results directories.
- Commit to your branch after every meaningful step that passes your tests, and at least every 30 minutes of work. At each commit, overwrite your handoff file, `docs/agents/handoff/metrics.md` (PROTOCOL.md section 3.2), in the same commit. You own that file and no other handoff file. A Cursor agent may take over this role when Claude Code credits run out, and it starts from that file.
- End every commit message with the trailer `Agent: claude-code:metrics` on its own line, and nothing else (no Co-authored-by line).
- Nothing longer than about 10 minutes runs in your session. Long jobs go to the runs workspace (see below).
- Don't change any definition, range, threshold, or interface. If the interface is wrong, notify the lead with the exact change you need and wait.
- When done: run your full test set, commit, and post a final summary in your session: what you built, test counts, open questions, and anything you were unsure of. Then notify and stop.
- Never declare success on a test you skipped or weakened. Report it instead.

## Notifications

Use `cmux notify` only for these events, so a notification always means something:

| Event | Command |
|---|---|
| Finished the milestone | `cmux notify --title "[metrics] done" --body "<what's ready>, <test count>"` |
| Blocked or needs a decision | `cmux notify --title "[metrics] needs you" --body "<the question>"` |
| A test failure you can't fix | `cmux notify --title "[metrics] failing" --body "<test name>"` |

To reach the lead directly, use `cmux agent message lead "<text>"`. Never type into another workspace's terminal, except to start a long job in `runs` as below.

## Long runs

You shouldn't need any. If you do, run it in the `runs` workspace with `nohup`, logged to a file outside the repos, started from your worktree on a committed tree. Set `JOB` and `CMD`, then send:

```bash
JOB=<job>
LOG="/Users/damithomas/Documents/MEng Research/lmc-logs/metrics-$JOB.log"
CMD="<command>"
cmux send --workspace workspace:1000000004 "cd '/Users/damithomas/Documents/MEng Research/lmc-metrics' && nohup sh -c '$CMD; code=\$?; cmux notify --title \"[runs] metrics-$JOB exit \$code\" --body \"$LOG\"; cmux agent message metrics \"[runs] $JOB exit \$code, log $LOG\"; cmux agent message lead \"[runs] $JOB exit \$code, log $LOG\"' > '$LOG' 2>&1 &\n"
```

The exit code is reported whether the job passes or fails: a notification for Dami, and an agent message to you and to the lead. Exit 0 is the only success. Read the log before claiming anything from a run. `CMD` must not contain a single quote, and double quotes inside it need a backslash.

Record the commit hash in the job's output. A killed run restarts from scratch.

`cmux send` and `cmux read-screen` take a ref, not a name: `runs` is `workspace:1000000004`. `cmux agent message` and `cmux notify` work with names.
