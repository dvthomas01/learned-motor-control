# Worker brief: xcheck (independent cross-check for Part B, the B10 item)

Branch `pb-xcheck`, worktree `/Users/damithomas/Documents/MEng Research/lmc-xcheck`, cmux workspace `xcheck`. The lead is the session in the `lead` workspace.

B1 is done. This check is the strongest evidence that it is also correct, and it should find any problem before B3 and B4 are built on it.

## What you own

- `tests/part_b/independent_sim_b.py` (new): the independent re-implementation.
- `tests/part_b/test_independent_b.py` (new): the comparison tests.

Everything else is read-only for you. Part A's `tests/test_independent_sim.py` is the model to extend. Read it and copy what you need into your own files. Don't edit it or import from it.

## The independence rule

`independent_sim_b.py` shares no code with the main simulator. It must not import from `gaingen.sim`, `gaingen.controller`, `gaingen.plant`, `gaingen.metrics`, `gaingen.stability`, or anything under `gaingen.adaptive`. It may read the yaml config files directly, and it may use NumPy and SciPy. Add a test that parses its imports and fails if any of these appear. `test_independent_b.py` imports the main code only to compare against it.

## What it must cover

Extend the independent re-implementation of the plant, the PID, and the step metrics to:

- gains that change mid-move, held for `decision_period` samples, with the bumpless transfer for K_p, K_i, and K_d derived from the brief's requirement (4.1), not copied from `schedule.py`
- the three disturbance types (4.2): load-torque step, payload change conserving angular momentum, and impact pulse
- plant randomization (4.3): `tau_c`, `zeta_s`, `k_s`, backlash, and current-loop bandwidth
- load-torque feedforward from the initial estimate (4.4)
- the section 5.1 pass rule, implemented independently
- once cert lands, the certificate decision (section 6), implemented independently from cert's derivation doc

## Comparisons and targets

- At least 500 seeded cases against `gaingen.adaptive.sim.simulate_schedule` and the main pass rule, mixing schedule shapes, event types and timings, randomized plants, and feedforward on and off. Target: at least 99% pass/fail agreement. Also report trajectory error statistics.
- Certificate decisions on at least 500 schedules once cert's `certificate_ok` exists on `part-b`. Target: identical decisions. Until then, build the harness and mark that test `skip` with the reason, and say so in your summary.

Any disagreement: report it with the case seed, both results, and the first sample where they diverge. Don't change the main code. Don't loosen a tolerance to make a case agree. If the full 500-case run takes more than about 10 minutes, run it as a long job (see Long runs) and keep a small seeded subset in the regular test file.

## Done means

Both files committed on `pb-xcheck`, with a final summary in your session covering: what you built, test counts, the agreement rates, every disagreement with its seed, open questions, and anything you were unsure of. Then notify `[xcheck] done` and stop.

## Environment

The Python environment is shared with the main repo. Run everything from your worktree root with `PYTHONPATH=src`, so imports resolve to your branch and not to the main repo:

```bash
PY="/Users/damithomas/Documents/MEng Research/Learned Motor Control/.venv-arm/bin/python"
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_part_a_regression.py
PYTHONPATH=src "$PY" -m pytest -q tests/part_b/test_independent_b.py
PYTHONPATH=src "$PY" -m pytest -q      # full suite, about 1 minute
```

## Rules for every worker

- Edit only the files you own. If you need a change elsewhere, stop and describe it in a notification. Don't make it.
- Write the failing test first, then the code. Run your own tests plus the Part A regression test before every commit.
- Small commits with clear messages, on your branch only. Never touch CLAUDE.md, CLAUDE_PART_B.md, splits, tags, or results directories.
- Commit to your branch after every meaningful step that passes your tests, and at least every 30 minutes of work. At each commit, overwrite your handoff file, `docs/agents/handoff/xcheck.md` (PROTOCOL.md section 3.2), in the same commit. You own that file and no other handoff file. A Cursor agent may take over this role when Claude Code credits run out, and it starts from that file.
- End every commit message with the trailer `Agent: claude-code:xcheck` on its own line, and nothing else (no Co-authored-by line).
- Nothing longer than about 10 minutes runs in your session. Long jobs go to the runs workspace (see below).
- Don't change any definition, range, threshold, or interface. If the interface is wrong, notify the lead with the exact change you need and wait.
- When done: run your full test set, commit, and post a final summary in your session: what you built, test counts, open questions, and anything you were unsure of. Then notify and stop.
- Never declare success on a test you skipped or weakened. Report it instead.

## Notifications

Use `cmux notify` only for these events, so a notification always means something:

| Event | Command |
|---|---|
| Finished the milestone | `cmux notify --title "[xcheck] done" --body "<what's ready>, <test count>"` |
| Blocked or needs a decision | `cmux notify --title "[xcheck] needs you" --body "<the question>"` |
| A test failure you can't fix | `cmux notify --title "[xcheck] failing" --body "<test name>"` |

To reach the lead directly, use `cmux agent message lead "<text>"`. Never type into another workspace's terminal, except to start a long job in `runs` as below.

## Long runs

Run every long job in the `runs` workspace with `nohup`, logged to a file outside the repos. Start it from your worktree on a committed tree, so the output records your commit hash. Set `JOB` and `CMD`, then send:

```bash
JOB=<job>
LOG="/Users/damithomas/Documents/MEng Research/lmc-logs/xcheck-$JOB.log"
CMD="<command>"
cmux send --workspace workspace:1000000004 "cd '/Users/damithomas/Documents/MEng Research/lmc-xcheck' && nohup sh -c '$CMD; code=\$?; cmux notify --title \"[runs] xcheck-$JOB exit \$code\" --body \"$LOG\"; cmux agent message xcheck \"[runs] $JOB exit \$code, log $LOG\"; cmux agent message lead \"[runs] $JOB exit \$code, log $LOG\"' > '$LOG' 2>&1 &\n"
```

The exit code is reported whether the job passes or fails: a notification for Dami, and an agent message to you and to the lead. Exit 0 is the only success. Read the log before claiming anything from a run. `CMD` must not contain a single quote, and double quotes inside it need a backslash.

Record the commit hash in the job's output. A killed run restarts from scratch.

`cmux send` and `cmux read-screen` take a ref, not a name: `runs` is `workspace:1000000004`. `cmux agent message` and `cmux notify` work with names.
