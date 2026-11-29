# T41 — experiments: retire sync's note-driven queue rows — the board is the record

## Keywords
Keywords: src/msft/experiments.py, sync, format_sync, notes_ignored, unknown_recipe, _prose_hypotheses, _hypothesis, fallback, src/msft/material.py, parse_experiment_job, experiment_job, tests/test_experiments.py, docs/experiments-queue.md, docs/material-loop.md, src/msft/cli.py, _cmd_experiments_sync

## Goal
`msft experiments sync` stops turning note frontmatter into queue rows. A research proposal is a board row with a plan file, and the queue only executes it. Sync now counts each note that still carries `experiment_job:` as `notes_ignored`. For each one it logs a line with the slug and the recipe, pointing at `at kanban add --plan docs/plans/<T>-<slug>.md`. The per-day fallback row stays as the only thing sync can insert. The distiller prompt stops asking for `experiment_job:`, and the docs and tests stop describing a note-driven path.

## Time
Planned: 45m
Estimated: 45m

## Steps
- [ ] In `src/msft/experiments.py` `sync()` (loop at ~513-536): replace the validate-and-append branch with a count and a log. `scanned` stays. When `material.parse_experiment_job(front)` returns a block, increment `counters["notes_ignored"]` and `_log(...)` one line. Nothing is appended to `pending` from a note. Check: `grep -n 'origin": f"note:' src/msft/experiments.py` returns nothing.
- [ ] In the same function, change the counters dict (~499-506): remove `"unknown_recipe": 0` and add `"notes_ignored": 0`. Check: `msft experiments sync --dry-run --json` prints `notes_ignored` and no `unknown_recipe`.
- [ ] Keep the fallback block (~538-558) as is, but fix its wording. The `_log` at ~558 and the hypothesis string should no longer say "no note proposed a runnable recipe". Suggested text: `sync: notes queue nothing; falling back to <recipe>` and "the cheapest known-good run; no board row asked for it". Keep `origin=f"fallback:{day}"`, `counters["fallback"]=1`, and the dry-run and dedupe tail (~560-581) unchanged.
- [ ] Delete `_prose_hypotheses` (~458-476), `_hypothesis` (~478-486) and `_SECTION_RE` (line 90) once `grep -n '_SECTION_RE\|_prose_hypotheses\|_hypothesis' src tests` shows no other user. Remove the `experiments.md` read from `sync`. The prose file is read by the loop, not by code. If something else uses them, keep them and say why in the commit body.
- [ ] Update `format_sync` (~1125-1132) to print `notes_ignored`: `{scanned} notes → {queued} queued, {duplicates} duplicates, {notes_ignored} ignored (proposals live on the board){suffix}`. Rewrite the empty-queue hint at ~1147 so it no longer says sync "queues today's notes".
- [ ] Rewrite the module docstring (experiments.py:1-22), the `sync` docstring (~490-496), `_cmd_experiments_sync`'s docstring (cli.py:937) and the `sync` help (cli.py:1873). New help: "report ignored note proposals; queue the day's fallback". Check: `msft experiments sync --help` has no "queue today's note proposals".
- [ ] In `src/msft/material.py`, remove the `experiment_job:` block and its explanation paragraph from the note schema prompt (~3013-3023). Keep the `experiment:` line and add one sentence: "a proposal reaches the queue only as a board row, never from a note". Update the `parse_experiment_job` docstring (~3266) to say it is kept only so `sync` can count legacy notes. Its behaviour is unchanged.
- [ ] Update tests in `tests/test_experiments.py` (see Notes) and add one test to `tests/test_material.py` asserting the distill prompt no longer contains `experiment_job:`.
- [ ] Run `bash scripts/guard.sh`. Docs are the controller's: do not edit `docs/**` — the Notes' doc
      list is for the record, not for you.

## Done when
- `scripts/guard.sh` prints `GUARD OK`.
- `pytest -q tests/test_experiments.py tests/test_material.py` passes.
- `grep -rn 'unknown_recipe\|note:' src/msft/experiments.py docs/experiments-queue.md` returns no live reference (a history sentence naming the removed counter is the only exception).
- `msft experiments sync --dry-run --date <a day whose note has experiment_job>` exits 0, stderr has one `ignored` line per such note, stdout shows `N ignored`, and no `experiments.db` is created.

## Notes for the implementer
- **Counter and wording.** The key is `notes_ignored`. The stderr line should read: `sync: <slug>: experiment_job recipe '<recipe>' ignored — notes no longer queue rows; file a board row: at kanban add --title "<T>: …" --plan docs/plans/<T>-<slug>.md`.
  - A malformed block (`experiment_job: 7`) comes back from `parse_experiment_job` with `recipe == ""`. Print `'(none)'` and still count it.
  - `_log` writes to stderr through `redact` (experiments.py:135-137). Do not use `print`, because stdout must stay one object or one line.
  - A note with no block is not counted. It stays a plain scan, as at experiments.py:517-518.
  - `unknown_recipe` is removed because it is meaningless once the catalog no longer gates notes. Recipe validation still happens in `add_job`, which raises `CatalogError` (test at tests/test_experiments.py:247-253).
- **Fallback behaviour change to flag.** `pending` is now empty on every run, so the fallback condition (`not pending and cfg.fallback`, ~538) is always true. A catalog that sets `fallback:` queues its cheapest recipe every day.
  - `tick` takes the cheapest row first, so on a day with a board row the fallback row may run before the board recipe, unless the board recipe is cheaper.
  - The design is already decided, so keep it. Mention it in the commit body and in docs/experiments-queue.md so the operator sees it.
  - Exit codes are unchanged. `sync` always returns EXIT_OK (cli.py:946-947), and `scripts/experiments-daily.sh:119` only reacts to a non-zero code.
- **Existing tests (tests/test_experiments.py).**
  - `test_sync_queues_once_then_dedupes` (257-282): the fixture `CATALOG` has no `fallback` (line 359-365 confirms), so the expected dict becomes `{"date": DAY, "scanned": 4, "queued": 0, "duplicates": 0, "notes_ignored": 3, "dry_run": False}`. Assert `list_jobs(cfg=cfg) == []`. Use `capsys` to assert 3 stderr lines naming `alpha`, `beta` and `delta`. A second sync gives the same counters and still no rows.
  - `test_sync_takes_the_cost_from_the_catalog` (285-295): the note-row premise is gone. Rewrite it to use a catalog with `fallback = "cheap"`, so the fallback row's `est_minutes`, `kind`, `config` and `args` come from the catalog (the same asserts).
  - `test_sync_uses_the_prose_section_as_a_fallback_hypothesis` (298-304): delete it if `_prose_hypotheses` is removed.
  - `test_sync_counts_a_malformed_block_instead_of_raising` (307-318): expect `scanned == 2`, `queued == 0`, `notes_ignored == 2` and no raise. Drop the `unknown_recipe` assert.
  - `test_sync_dry_run_writes_nothing` (321-327): expect `queued == 0` and `notes_ignored == 1`. Keep the asserts that `cfg.db_path` does not exist and `list_jobs == []`.
  - `test_sync_falls_back_to_the_cheapest_recipe_once_per_day` (336-356) and `test_a_catalog_without_a_fallback_queues_nothing` (359-365) stay green unchanged.
  - New test `test_a_note_with_a_recipe_never_creates_a_note_row`: a fallback catalog plus `write_note(..., recipe="mid")`. Assert every row's origin starts with `fallback:`, none starts with `note:`, and `notes_ignored == 1`.
  - The `write_note` helper (67-93) is unchanged. `test_report_counts_the_backlog_and_todays_verdicts` (608-622) uses `queue()`, not sync, so it is unaffected.
  - `tests/test_material.py` has no `experiment_job` or `parse_experiment_job` reference today (grep). The new prompt test needs the prompt constant or builder near material.py:2990-3030, which I did not trace. Find it first, and do not assert on the `docs/material/pack/*.md` copies, which are generated artefacts.
- **Docs to update.**
  - docs/experiments-queue.md:3-9 intro; the flow diagram at 11-20 (replace the `note frontmatter → sync` arrow with `board row + plan → window → msft experiments add → jobs row`, plus `sync → fallback:<day>` only); lines 36-52, the "note may also carry a structured block" section, to say notes are prose only and `sync` just counts leftovers; line 68, the allow-list bullet, since `unknown_recipe` is gone and `add_job` is the gate; the "Who files a row" paragraph at 256-267, to drop "legacy / T41 retires it" and say the path is closed; and the troubleshooting rows at 276-277 (`notes_ignored` > 0 means a note still has `experiment_job:`, so file a board row or ignore it).
  - There is no standalone counters or exit-code table. The only counter references are the troubleshooting rows above, so say that in the commit body instead of inventing one.
  - docs/material-loop.md:302 (the "legacy path (T41)" sentence) and the row at 347 ("a note proposes an unknown recipe").
  - docs/material-pipeline.md: lines 253-259 are already correct. Add nothing, but check the line 92 diagram still matches.
  - Every doc number must come from a real run. Record the guard output or the `sync --dry-run` output you actually saw, not an estimate.
- **Things that turn the gate red.**
  - Lines over 100 columns.
  - An unused import (`material` is still used for `_parse_note` and `parse_experiment_job`).
  - A test still asserting `unknown_recipe` or `note:` origins.
  - `docs/kanban.md` and the plan file failing `at kanban lint`: this plan keeps `## Time` with a bare `Planned:` duration.
  - Hostnames or IPs in docs.
- **Out of scope, don't touch.**
  - The existing notes under `docs/material/notes/`.
  - The generated `docs/material/pack/*.md`.
  - The `docs/kanban.md.bak` file.
  - Git mutations: the operator commits.
<!-- provenance: row=d7a309e90239 -->
