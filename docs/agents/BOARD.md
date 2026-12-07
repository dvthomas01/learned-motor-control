# Part B worker board

The lead keeps this file up to date on `part-b`. One line per worker.

| Worker | Branch | Scope | Status | Last commit | Tests |
|---|---|---|---|---|---|
| metrics | `pb-metrics` | 5.4 cost metrics, B1/B2 audit | ready for merge (reported done); found 2 B1 bugs, held as strict xfails | `9df0d5a` | 545 pass, 5 xfail (reported) |
| xcheck | `pb-xcheck` | independent cross-check (B10 item) | ready for merge (reported done); 499/500 agree, case 339 disagrees; certificate comparison skipped | `e6b34e3` | 15 xcheck tests pass (reported) |
| cert | `pb-cert` | B3 stages 1 and 2 | reported done, held: nonlinear energy check fails; stage 2 additions not yet delivered | `07ae82a` | 520 pass (reported) |
| deck | `deck` | slide deck for the Dec 10 meeting (separate from Part B; model Opus; folder `../lmc-deck`; writes only inside `slides/`; worker never merges or pushes; branch stays separate until Dami reviews the deck) | starting | branch point: the commit that adds docs/agents/deck.md | n/a |

Merge order: metrics, then xcheck, then cert. If xcheck finds disagreements, nothing from cert merges until they are resolved.

## Ownership decisions

- 2026-12-07: the deck worker owns only `slides/` on branch `deck` (brief docs/agents/deck.md, written by Dami and saved verbatim). It cannot edit `docs/`, so the lead keeps its BOARD row and handoff. It never merges or pushes.
- 2026-11-29: cert may commit results under `experiments/results/part_b/b3/` only from counted runs of its own `b3_*.py` scripts, commit hash inside each file.
- 2026-11-29: long-run command reports the exit code on success and failure (notify, plus agent messages to the worker and the lead).
- 2026-11-29: cert stage 2 additions declared before any run: dwell-time certificate as a fourth candidate, model-mismatch checks with a declared `c_margin` grid, intervention diagnostic, old-trace rejection.
- 2026-11-29: each role owns `docs/agents/handoff/<role>.md` and updates it at every commit; workers commit at least every 30 minutes of work.
- 2026-11-29: `configs/part_b/adaptive.yaml` stays with the lead. Workers request changes with the exact lines.
- 2026-11-29: cert writes its stage 2 scripts as new `scripts/part_b/b3_*.py` files. `scripts/part_b/counterexample.py` and `src/gaingen/adaptive/rate_bound.py` stay untouched as the 2026-11-06 pilot record.
- 2026-11-29: `src/gaingen/adaptive/metrics.py` belongs to metrics for additions only. The existing B2 functions don't change.
- 2026-11-29: `src/gaingen/adaptive/interfaces.py` and `tests/part_b/test_interfaces.py` stay with the lead. The lead switches each stub to a re-export when its implementation merges.
