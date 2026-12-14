# T624 — the probe drops `source`, so the second-line content gate graded nothing

## Keywords

Keywords: probe, predictions, source, second_line_content, gate, evaluate, probe.py, ruler

## Time

Planned: 20m

## Goal

Make `msft probe` stamp the passage a reply must translate into every translate row, so
`second_line_content` grades a probe run instead of reporting "not applicable in any case".

## State at 2026-12-14 16:40 (measured, not assumed)

T619 landed `second_line_content`, which reads `record["source"]` and returns `None` without it.
`probe.py` carried `("expected_lines", "body_words", "task")` and dropped `source`, and the ruler's
own case files (`heldout-50.jsonl`) carry no `source` key at all. Measured on the recorded w10 arm
through `msft eval`, 50 cases:

| rows | rows with `source` | `second_line_content` | `schema_validity` |
| --- | --- | --- | --- |
| stored w10 predictions | 0/50 | not applicable in any case | 44/50 |
| same replies through `msft probe` after this change | 50/50 | 43/50 (7 fail) | 43/50 |

So the gate was alive in `evaluate.py` and dead on the only path that produces the loop's numbers.
The seven failures are the six merged cases (1 line for a 2-paragraph source) plus `book2-c7-1`,
whose second line is not Russian.

## Steps

1. Add `source_passage(record, prompt)`: the case's own `source`, else the user turn of a translate
   case, else `None`. A non-translate case never gets a passage invented for it.
2. Stamp it into the predictions row when it is not `None`.
3. Tests: a duplicate second line fails the gate through a full probe run; an explicit `source`
   outranks the prompt; a summarize row carries no `source`; the fallback applies to translate only.
4. Prove it end to end offline: replay the recorded w10 replies through a local stub server on
   `/api/chat` and run `msft probe` on the real 50-case ruler.

## Done when

- `msft probe` on a translate ruler writes `source` on every row and the gate grades them.
- A duplicate second line fails through the probe path, not only through `msft eval`.
- A summarize row still carries no `source`, so no gate is invented for it.
- `PARITY` is unchanged by the change: 44/50 on the replayed w10 arm, as before.

## Stopping number

Accepted when the replayed w10 arm reads 44/50 `line_parity` and a graded, not skipped,
`second_line_content` (43/50), and the four new tests pass. Refuted if any non-translate row gains
a `source`, or if the gate's verdict changes on a row that already carried one.

## Rules

No GPU, no requests to the box, no training. The experiment run does not commit; the loop gates
and commits.
