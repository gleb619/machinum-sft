# T625 — the probe dropped `expect_terms` and stamped a block prompt as a source

## Keywords

Keywords: probe, evaluate, block_id_coverage, terms_block, second_line_content, expect_terms,
CARRIED_FIELDS, source_passage

## Time

Planned: 20m

## Goal

A probe run over the block ruler must grade the block gates and nothing the block render never asks
for.

## State before

- `src/msft/probe.py` `CARRIED_FIELDS` carried `expected_lines`, `body_words`, `task`,
  `expected_ids` and `mode`, but not `expect_terms`. `_check_terms_applicable` reads
  `record.get("expect_terms")` and demands a `<terms>` block when it is absent, so a real probe
  over `docs/eval/block-50.jsonl` failed all 50 correct block replies on `terms_block`
  (`schema_validity 0.0`).
- `source_passage` returned the user turn for every translate case. For a block case the user turn
  is an `<origin>` block, so `second_line_content` compared reply line 2 against XML: 8/50 false
  failures on the recorded block replies.
- Both were measured by the read-only lever audit; HEAD had neither fix.

## Change

- `CARRIED_FIELDS` gains `expect_terms`.
- `source_passage` returns `None` for a case that carries `expected_ids` (its gate is
  `block_id_coverage`).

## Done when

- `tests/test_probe.py` has a block case that keeps `expect_terms: false`, reads `terms_block`
  not applicable, and passes `block_id_coverage`; and `source_passage` returns `None` for a case
  with `expected_ids`.
- `pytest tests/test_probe.py tests/test_evaluate.py` green, `ruff` clean.

## Steps

1. Add `expect_terms` to `CARRIED_FIELDS`.
2. Return `None` from `source_passage` when the case carries `expected_ids`.
3. Add the two probe tests and run the probe and evaluate suites.
