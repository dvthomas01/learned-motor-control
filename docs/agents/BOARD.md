# Part B worker board

The lead keeps this file up to date on `part-b`. One line per worker.

| Worker | Branch | Scope | Status | Last commit | Tests |
|---|---|---|---|---|---|
| metrics | `pb-metrics` | 5.4 cost metrics, B1/B2 audit | starting | (base) | — |
| xcheck | `pb-xcheck` | independent cross-check (B10 item) | starting | (base) | — |
| cert | `pb-cert` | B3 stages 1 and 2 | starting | (base) | — |

Merge order: metrics, then xcheck, then cert. If xcheck finds disagreements, nothing from cert merges until they are resolved.

## Ownership decisions

- 2026-11-29: `configs/part_b/adaptive.yaml` stays with the lead. Workers request changes with the exact lines.
- 2026-11-29: cert writes its stage 2 scripts as new `scripts/part_b/b3_*.py` files. `scripts/part_b/counterexample.py` and `src/gaingen/adaptive/rate_bound.py` stay untouched as the 2026-11-06 pilot record.
- 2026-11-29: `src/gaingen/adaptive/metrics.py` belongs to metrics for additions only. The existing B2 functions don't change.
- 2026-11-29: `src/gaingen/adaptive/interfaces.py` and `tests/part_b/test_interfaces.py` stay with the lead. The lead switches each stub to a re-export when its implementation merges.
