# T19 — experiments: an infra-failed fallback is never retried and the day keeps 1 failed

## Keywords

Keywords: src/msft/experiments.py, sync, fallback, _pairs, _signal, _classify_pull, tick, _finish, STATUSES, tests/test_experiments.py, docs/experiments-queue.md

## Goal

`sync` dedupes on `(origin, recipe)` against **every** row in `jobs`, including terminal
ones. Today's `fallback:<day>` row failed on the box pull (`_signal` returned a classified
pull error, not `unreachable`), so `tick` marked it `failed` with `rc=None`. The pull is
now green, but a re-run of `msft experiments sync` counts the fallback as a duplicate and
queues nothing — the day keeps exactly 1 `failed` and the fallback is never retried. Two
things must change: (1) an infra-classified signal failure must put the row back to
`queued` (bounded) instead of `failed`, like the `unreachable` path already does; (2)
`sync`'s dedupe must ignore terminal rows so a genuinely failed fallback can be re-queued
the same day.

## Time

<!-- Planned: the planning agent's commitment (>= 2m per step). Estimated: written by `at kanban estimate` — do not edit. -->
Planned: 1h30m
Estimated: 25m35s

## Steps

- [ ] In `src/msft/experiments.py` `_classify_pull` (~697-735): confirm it already returns a structured verdict that distinguishes a pull failure (infra) from other signal errors, and that `_signal` surfaces it. If the classification is only used for the error string, promote it to a field on the `_signal` result, e.g. `retriable=True`, alongside the existing `unreachable` flag. Check: a unit-level call of the classifier on a pull-conflict/pull-error fixture returns the infra verdict.
- [ ] In `tick` (~1001-1021): when `signal` fails and `signal.get("unreachable")` is false but the error is infra-classified (`retriable`), do **not** `_finish(..., "failed", ...)`. Instead put the row back to `queued` exactly like the unreachable branch (~1006-1010), log `tick: <id> (<recipe>) infra failure, back to queue: <error>`, and count it in a new payload key `retried` (not `failed`, not `started`). Keep the `box_unreachable` early-`break` behaviour exclusive to `unreachable`. Check: `grep -n 'retried' src/msft/experiments.py` shows the payload init, the increment, and the log line.
- [ ] Bound the retry: add an `attempts INTEGER NOT NULL DEFAULT 0` column to the `jobs` table (schema at ~75-91, guarded by the existing `CREATE TABLE IF NOT EXISTS` — add a `PRAGMA user_version` / `ALTER TABLE` migration next to it following the pattern already in the module, or a cheap alternative: count same-day `retried` transitions in the payload and stop after 3, leaving the row `failed` with error `infra retry budget exhausted`). Pick one mechanism, state it in the commit body. Check: after 3 infra failures the row is terminal `failed` with that error, not stuck in `queued`.
- [ ] In `_pairs` (~436-443): change the query to `SELECT origin, recipe FROM jobs WHERE status IN ('queued', 'running')` and update the docstring ("what `sync` dedupes against — active rows only; a terminal row never blocks a retry"). Check: `grep -n 'WHERE status' src/msft/experiments.py` shows the new filter in `_pairs`.
- [ ] Sync path (~544-553): with the `_pairs` change, a failed `fallback:<day>` is no longer a duplicate, so the re-queue branch inserts a fresh row (new id via `_next_id`). Make sure `_insert` is reused as-is and the counters report it as `queued`, not `duplicate`. Check by reading the branch; no code change expected beyond step 4.
- [ ] Update `format_sync`'s duplicate hint if it mentions terminal rows (~1125-1132 and the empty-queue hint ~1147); dedupe now means "already active". Check: help text no longer implies a `failed` row dedupes.
- [ ] Tests in `tests/test_experiments.py`: (a) a fallback row failed with an infra-classified signal error goes back to `queued` on tick and is picked up again, with the `retried` counter; (b) after the retry budget it is terminal `failed`; (c) `sync` re-queues a `fallback:<day>` whose only row is `failed` (assert a second row is inserted with a different id, and `counters["queued"] == 1`, `duplicates == 0`); (d) `sync` still dedupes against a `queued`/`running` row with the same origin. Check: the four tests pass and existing sync/tick tests stay green.
- [ ] Update `docs/experiments-queue.md`: one troubleshooting row — "`failed` with `rc=None` and a pull/signal error = infra failure; tick re-queues it automatically up to the retry budget, and `sync` no longer treats a terminal row as a duplicate". Do not invent numbers; record only what the test run actually showed. Check: the doc line names the mechanism, not a guess.
- [ ] Run `bash scripts/guard.sh`. Check: it prints `GUARD OK`.

## Done when

- `pytest -q tests/test_experiments.py` passes.
- `bash scripts/guard.sh` prints `GUARD OK`.
- `python -c` against a scratch db (or a new test) shows: after a row `fallback:2026-11-29` is terminal `failed`, `sync` inserts a second row and reports `{"duplicates": 0, "queued": 1}`; with the row `queued`, the same sync reports `{"duplicates": 1, "queued": 0}`.

## Notes for the implementer

- **Why two fixes.** Either alone leaves a hole: dedupe-only means a green-retry day still
  shows 1 `failed` in the report forever; tick-only means a fallback that fails for a
  non-retriable reason (or exhausts the budget) can never be re-queued same-day.
- **`_signal`/`_classify_pull`** live at ~644-760. Read them first; the plan assumes the
  classifier's verdict is recoverable without re-parsing the error string. If it is not,
  add the field there — do not string-match error text in `tick`.
- **`report`'s per-day failed count** (~1051-1093) will still count the transient `failed`
  rows from before this fix; that is historical data, leave the counting logic alone.
- **Watch for:** lines over 100 columns; `_pairs_readonly` (~557-565) must keep working
  for `--dry-run` (it wraps `_pairs`, so it inherits the filter); `at kanban lint` wants a
  bare `Planned:` duration in `## Time`.
- **Out of scope:** the `skipped`/`refused` paths, the arena judge, git mutations (the
  operator commits).

## Dispatch

- 2026-12-07 12:23 — implementation dispatched to ds-code (`teal-gentle-sombrero-z8m4f`), scope
  `src/msft/experiments.py`, `tests/test_experiments.py`, `docs/experiments-queue.md`; verified by
  `.venv/bin/python -m pytest -q tests/test_experiments.py` and `bash scripts/guard.sh --allow-dirty`.
  The loop grades and commits; the agent does not commit.

## Result

- 2026-12-07 12:55 — accepted. `_signal` returns `retriable` beside `unreachable`; `tick`
  re-queues a retriable row and counts it in `retried`; an `attempts` column bounds the loop at
  `INFRA_ATTEMPT_LIMIT = 3`, then the row is terminal `failed` with `infra retry budget
  exhausted`. `_pairs` filters `status IN ('queued','running')`, so a terminal `failed` fallback
  is queued again and an active row still dedupes. Verified by the controller, not the child:
  `.venv/bin/python -m pytest -q tests/test_experiments.py` -> 44 passed;
  `.venv/bin/ruff check src/msft/experiments.py tests/test_experiments.py` -> All checks passed;
  `bash scripts/heavy-run.sh bash scripts/guard.sh --allow-dirty` -> `GUARD OK` (rc=0).
  Commit `4611012`, pushed `26f3bdc..4611012 main -> main`. One pre-existing test was renamed
  because it encoded the old terminal-`failed` outcome that this task reverses.

<!-- provenance: row=d0e7ff2a3f7d -->
