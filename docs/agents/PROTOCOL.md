# Agent protocol: working on this repo with Claude Code and Cursor

This repo is worked on by two agent systems: **Claude Code** (sometimes several sessions in parallel in cmux) and **Cursor**. Both follow this one protocol so either agent can pick up the other's work cold, with no translation step.

**The repo is the shared memory.** Anything not written in the files listed in section 3 doesn't exist for the other agent. Never keep a decision, result, or plan only in your own tool's memory, chat history, or notes.

**Owner:** Dami Thomas (MIT MEng, Mechatronics Research Laboratory). Only Dami approves decisions (section 6).

---

## 0. One-time setup (the first agent to read this does it, then commits)

1. Save this file as `docs/agents/PROTOCOL.md`.
2. **Create `AGENTS.md`** at the repo root, containing only:
   ```
   Read docs/agents/PROTOCOL.md fully before doing anything. It governs how every agent works in this repo.
   Project briefs: CLAUDE.md (Part A, frozen) and CLAUDE_PART_B.md (Part B, active).
   ```
3. **Create `.cursor/rules/protocol.mdc`:**
   ```
   ---
   description: Repo-wide agent protocol
   alwaysApply: true
   ---
   Read docs/agents/PROTOCOL.md fully before doing anything, and follow it exactly. Also read CLAUDE.md and CLAUDE_PART_B.md.
   ```
4. **Add this line** at the very top of `CLAUDE.md` and of `CLAUDE_PART_B.md`, changing nothing else in either file:
   `> Every agent (Claude Code or Cursor) must also follow docs/agents/PROTOCOL.md.`
5. Create `docs/agents/BOARD.md` and `docs/agents/HANDOFF.md` with the templates in section 3, if they don't exist.
6. Commit only these files, with the message: `Add shared agent protocol for Claude Code and Cursor`. Run the full suite and the Part A regression test first.

---

## 1. Sources of truth (in order of precedence)

1. **Dami's instruction** in the current session.
2. **`CLAUDE_PART_B.md`:** Part B scope, milestones, tests, gates, the decision log. Active work happens here.
3. **`CLAUDE.md`:** Part A brief. Part A is **frozen** at tag `part-a-results`. Never change its results, splits, tags, or protocol.
4. **This protocol:** how to work, record, report, and hand off.
5. **`docs/agents/BOARD.md` and `docs/agents/HANDOFF.md`:** the current state.

If two of these conflict, stop and ask Dami. Don't pick one yourself.

---

## 2. Session start (every session, every agent)

1. Read this protocol, `CLAUDE_PART_B.md`, `docs/agents/BOARD.md`, `docs/agents/HANDOFF.md`, your role's `docs/agents/handoff/<role>.md`, and the last 5 entries of `experiments/LOG.md`.
2. Run `git status`, `git log --oneline -10`, and `git worktree list`. Confirm which branch you're on and whether origin is ahead or behind.
3. Check the BOARD for **claims.** If the task or branch you're about to touch is claimed by another agent, don't touch it. Ask Dami.
4. **Claim your task** on the BOARD (section 3.1), commit, and push the BOARD change before starting work.
5. Run the full test suite and the Part A regression test. If anything fails before you've changed anything, stop and report it.
6. Post a 3 to 5 line start note to Dami: what you understood the current state to be, what you're about to do, and anything that looks off.

---

## 3. Shared state files (the knowledge base)

Every agent keeps these up to date in exactly these formats. Write plainly. No em dashes or en dashes in any document.

### 3.1 `docs/agents/BOARD.md`: who is doing what, right now
One row per active task. Update it at the start and end of every session, and whenever status changes.

```
| Task | Milestone | Agent | Branch / worktree | Status | Last commit | Tests | Updated |
|---|---|---|---|---|---|---|---|
| Certificate study | B3 | claude-code:cert | pb-cert / ../lmc-cert | in progress | abc1234 | 512 pass | 2026-11-30 |
```
- **Agent names:** `claude-code:<role>` (for example `claude-code:lead`, `claude-code:cert`) or `cursor:<role>`.
- **Status:** `claimed`, `in progress`, `blocked`, `ready for merge`, `merged`, `stopped at gate`.
- Remove a row only after its work is merged and logged.

### 3.2 Handoff files: where each role stopped
Each role keeps its own file, `docs/agents/handoff/<role>.md` (for example `lead.md`, `cert.md`, `metrics.md`, `xcheck.md`), so any agent, Claude Code or Cursor, can take over that role cold. The agent holding a role overwrites that file at every commit and at the end of every session (git keeps the history), and edits no other role's file. `docs/agents/HANDOFF.md` is the lead's overview: one line per role with a link to its file, the current next step, and what is waiting on Dami. Every role file uses this template:

```
# Handoff
Updated: <date and time>  |  By: <agent name>  |  Branch: <branch>  |  HEAD: <hash>

## Done this session
- <item, with commit hash>

## Current state
- Tests: <count> pass, Part A regression: pass/fail
- Pushed: yes/no
- Uncommitted changes: none / <list>

## In progress (not finished)
- <what, where, what remains>

## Next step (exactly one, concrete)
- <the very next action>

## Waiting on Dami
- <decisions or approvals needed, or "nothing">

## Watch out
- <surprises, flaky tests, gotchas the next agent must know>
```

### 3.3 `experiments/LOG.md`: permanent record of runs and decisions
Append only. Never edit old entries. One entry per run, study, merge, or decision:

```
## <YYYY-MM-DD> <short title>
- Agent: <agent name>
- Commit: <hash>  (clean tree: yes/no)
- Config: <files>  |  Seeds: <list>
- Question: <what this answers>
- Result: <numbers, with output file paths>
- Next: <next step>
```
Failed runs get logged too.

### 3.4 Decision log (the last section of `CLAUDE_PART_B.md`)
One line per decision that Dami approved:
`- <date>: <decision>. Approved by Dami (<where: chat, Claude, Cursor>). Commit <hash>.`

**Never write an approval Dami didn't give.** An agent's own recommendation is not a decision.

### 3.5 Agent-private memory
Claude Code memory, Cursor memories, and chat history are **not** sources of truth. If you learn something the next agent needs, write it into one of the files above.

---

## 4. Git rules (identical for both agents)

- **Branches:** Part B work lives on `part-b`. Parallel work uses separate worktrees and branches (`pb-<role>`). Only the `lead` role (Claude Code) or Dami merges into `part-b`. A Cursor agent never merges or force-pushes unless Dami tells it to.
- **One agent per branch at a time,** enforced by the BOARD claim.
- **Before every commit:** run your relevant tests, the full suite if you touched shared code, and the Part A regression test. Commit only if all pass.
- **Commits:** small and focused, with an imperative message, and a trailer on its own line naming the agent, for example `Agent: cursor` or `Agent: claude-code:cert`.
- **Never:** force-push, rewrite pushed history, move or delete tags, edit saved splits, tags, or results files, or commit secrets or large binaries (checkpoints stay out of git and are listed in manifests with SHA-256 hashes).
- **Push** your branch at the end of every session, so the other agent can see your work.
- **Dirty-tree guard:** results scripts refuse to run on uncommitted code unless passed `--allow-dirty`. Anything run with `--allow-dirty` doesn't count as a result.

---

## 5. Coding conventions

- **Python 3.11.** NumPy, SciPy, Gymnasium, Stable-Baselines3, PyTorch, pytest. New dependencies go in `pyproject.toml`, and only when needed.
- **Type hints, and short docstrings that state units (SI).** Angles are output-side unless named `_motor`.
- **No magic numbers in code.** Every parameter lives in config. Unconfirmed values are marked `# PLACEHOLDER`.
- **Write the failing test first, then the code.** Every new piece of physics gets an analytic test and a place in the independent cross-check.
- **Interfaces** in `src/gaingen/adaptive/interfaces.py` are frozen. Changing one needs the lead's and Dami's approval.
- **File ownership:** when parallel work is running, each agent edits only the files its BOARD row or brief assigns it.
- **Every random draw is seeded.** Test splits are generated once and saved.
- **Every result** records its commit hash in its output file.

---

## 6. What an agent may decide alone, and what needs Dami

**Decide alone** (and record it in HANDOFF):
- how to implement something already specified
- test design, as long as it's at least as strict as the brief
- refactors that change no behavior (proven by unchanged fingerprints or tests)
- the order of tasks within a milestone

**Stop and ask Dami before:**
- changing plant, spec, disturbance, randomization, or gain ranges
- changing any reward, the pass definition, the stability check, or the certificate
- changing the controller structure (for example, switching feedback location)
- touching saved splits, tags, or frozen results
- adding a baseline, ablation, or tuning run not declared in the brief
- anything that changes what a hypothesis compares
- starting a milestone past a **STOP** point in `CLAUDE_PART_B.md` (B3, B4, B5, B10)
- evaluating anything on a test split

**Declare before running:** tuning budgets, gates, thresholds, stopping rules, and headline rules are written into the brief or LOG and committed **before** the run they govern. Nothing is changed after seeing results.

**Never tune** on test, held-out, stress, or extrapolation splits.

---

## 7. When a result counts (acceptance criteria)

A result may be reported as a result only if all of these hold:
1. The script that produced it is committed, and it ran on a clean tree.
2. The commit hash is recorded in the output file and the LOG entry.
3. The full suite and the Part A regression test passed on that commit.
4. It's reproducible: rerunning from a clean checkout gives the same numbers on the same machine.
5. It was produced under the protocol declared beforehand (budgets, seeds, splits).

### Sanity checks before trusting any number
Fail any of these and you stop and report instead of moving on:
- **No method beats the oracle,** except rare, explained cases. Count the cases where a method passes but the oracle tag says infeasible, and report the count.
- **Rankings are consistent** across splits and seeds, or the inconsistency is explained.
- **Physics checks out:** heavier loads and faster specs are harder, more estimate noise never improves results, and energy never increases without input.
- **Learned methods** report per-seed values, the median, and the seed range. Never a single seed alone.
- **Training curves** have leveled off before a result is called final.
- **Baselines got the same information** as our method, and every reward's failure penalty sits below all of its non-failing rewards.
- **If something looks too good or too bad,** for example 0% or 100% anywhere, explain it before reporting.

---

## 8. Reporting to Dami (same format from every agent)

Every milestone report or end-of-session report uses this structure:

```
## <Milestone or task>: <one-line outcome>

**Verdict:** <done / partly done / blocked>, and what it means in plain language.

**What changed:** <bullets with commit hashes>

**Results:** <table of numbers, each with its source file>

**Checks:** tests <count> pass, Part A regression pass, sanity checks <pass, or which failed>

**Problems or surprises:** <honest list, including anything skipped or weakened>

**Needs Dami:** <decisions, or "nothing">

**Next step:** <one concrete action>
```

Rules for reports:
- Lead with what it means, then the detail.
- Never claim success on a test that was skipped or weakened. Say so.
- Distinguish facts you verified from things you assume.
- No em dashes or en dashes. Plain words.

---

## 9. Long runs

- Run anything longer than about 10 minutes inside `tmux` or `nohup`, logging to a file in `experiments/logs/`.
- Record the commit hash and config in the log's first lines.
- Notify when it finishes:
  - **If `cmux` is available** (`command -v cmux`), end the command with `&& cmux notify --title "[runs] <job> done" --body "<log path>"`.
  - **Otherwise**, write the completion into the BOARD and HANDOFF at the next session.
- A killed run restarts from scratch, never from a half-finished state, unless the brief says otherwise.
- Check the BOARD before starting a long run, so two agents don't saturate the same machine. Note running jobs on the BOARD.

---

## 10. Notifications and status messages

| Event | Claude Code in cmux | Cursor |
|---|---|---|
| Finished a task | `cmux notify --title "[<role>] done"` | BOARD status `ready for merge`, plus a report |
| Blocked or needs a decision | `cmux notify --title "[<role>] needs you"` | BOARD status `blocked`, and the question in HANDOFF "Waiting on Dami" |
| Test failure you can't fix | `cmux notify --title "[<role>] failing"` | BOARD status `blocked`, details in HANDOFF |
| Reached a STOP point | `cmux notify --title "[lead] STOP: <milestone>"` | Stop, write the report, and set BOARD status to `stopped at gate` |

---

## 11. Session end (every session, every agent)

1. Finish or cleanly pause the current step. Don't leave half-edited files uncommitted.
2. Run the tests (section 4). Commit with the agent trailer.
3. Update the BOARD row, and append LOG entries for any run or decision.
4. Overwrite your role's `docs/agents/handoff/<role>.md` using the template. The lead also updates the overview in `docs/agents/HANDOFF.md`.
5. Push your branch.
6. Post the section 8 report to Dami.

**If you run out of time or context mid-task,** do steps 3 to 5 first. A clean handoff is more important than one more change.

---

## 12. Picking up the other agent's work

- **Trust the files, verify the code.** Start from the "Next step" in the role's handoff file. Before building on a commit you didn't make, read its diff and run its tests.
- **Don't redo or restyle** another agent's finished work unless it's wrong. If it is wrong, report it with evidence (a failing test or a counterexample) and fix it only if the fix is inside your claimed task.
- **Keep the same structure,** naming, file layout, and test style as the existing code, whichever agent wrote it.
- **If HANDOFF and the repo disagree,** for example HANDOFF says pushed but it isn't, trust the repo, note the mismatch in your start note, and ask Dami if it matters.

---

## 13. Relief agent and takeovers

A Cursor agent may take over a named role (`lead`, `cert`, `metrics`, `xcheck`, or any role on the BOARD) when Claude Code credits run out.

1. **Only after the session is stopped.** Cursor takes over a role only after Dami has stopped that role's Claude Code session. It works in that role's folder: the main checkout for `lead`, the role's worktree (for example `../lmc-cert`) for a worker.
2. **Read first.** This protocol, `CLAUDE.md`, `CLAUDE_PART_B.md`, the role brief `docs/agents/<role>.md`, and `docs/agents/handoff/<role>.md`. Then run section 2.
3. **Uncommitted changes left behind.** Run the role's tests and the Part A regression test. If they pass, commit the changes as `WIP from claude-code:<role>, picked up by cursor`, with the trailer `Agent: cursor:<role>`. If they fail, commit nothing: report the failing tests to Dami and wait.
4. **Claim the role.** Switch the role's BOARD row to `cursor:<role>`. Cursor inherits exactly that role's file ownership, permissions, and STOP points, and nothing more. A relief worker never merges; a relief lead merges only as section 4 allows.
5. **Handback.** Run section 11, overwrite `docs/agents/handoff/<role>.md`, set the BOARD row back to `claude-code:<role>`, and leave nothing uncommitted.
6. **Returning Claude Code session.** It starts with section 2 and continues from `docs/agents/handoff/<role>.md`.

---

## 14. Model and effort policy

Use the cheapest model that can do the task. Protected files always get the top tier.

### 14.1 Protected files
Any change to one of these is tier 3 (Opus) and is reviewed by the `physics-reviewer` agent before it is committed or merged, however small the change:

- `src/gaingen/plant.py`, `src/gaingen/sim.py`, `src/gaingen/controller.py`, `src/gaingen/metrics.py`, `src/gaingen/rewards.py`, `src/gaingen/stability.py`
- `src/gaingen/adaptive/certificate.py`, `src/gaingen/adaptive/projection.py` (once it exists), `src/gaingen/adaptive/interfaces.py`
- every file in `src/gaingen/adaptive/` that computes motion, controller output, disturbances, randomization, feedforward, metrics, pass/fail, or rewards. Today that is `sim.py` (the Part B simulator), `schedule.py` (the switching rule and the feedforward PID step), `rollout.py` (closed-loop rollouts), `law.py` (the pilot's gain law), `rate_bound.py` (the pilot's projection), `disturbances.py`, `randomization.py`, `feedforward.py`, `metrics.py` (Part B metrics and the pass rule), and `criteria.py` (the pass rule wrapper). A new module of that kind, such as a Part B reward, joins the list when it is created.
- everything under `configs/`
- the splits: `src/gaingen/splits.py` and `experiments/splits/`
- the briefs: `CLAUDE.md`, `CLAUDE_PART_B.md`, and the role briefs `docs/agents/<role>.md`
- this protocol, `docs/agents/PROTOCOL.md`

Section 6 still applies. Being tier 3 does not replace Dami's approval for the changes listed there.

### 14.2 Tiers
| Tier | Model | Use for |
|---|---|---|
| 1 | Haiku 5.5 | searches, lookups, reading files, running tests, formatting |
| 2 | Sonnet 5.5 | normal implementation, tests, analysis, review |
| 3 | Opus 5.5 | architecture, hard debugging, math and derivations, any change to a protected file |

- Escalate one tier after two failed attempts at the same problem, and note the escalation in your handoff file.
- Repo subagents in `.claude/agents/`: `repo-search` (Haiku), `test-runner` (Haiku), `diff-reviewer` (Sonnet), `physics-reviewer` (Opus). A diff that touches a protected file goes to `physics-reviewer`; any other diff goes to `diff-reviewer`.

### 14.3 cmux role models
| Role | Model |
|---|---|
| lead | Opus |
| cert | Opus |
| xcheck | Sonnet |
| metrics | Sonnet |

When you create or restart a worker workspace, launch it on its role's model, for example `claude --model sonnet` for metrics. Never switch a running session's model mid-task. A role that needs a different model waits for its next restart.

### 14.4 Cursor
Cursor follows the same tiers and protected-file list, and picks the model with its own model picker.
