# T618 — repair a merged paragraph deterministically, where the model drops the break

## Keywords

Keywords: line-parity, translation, post-process, split, heldout-50, src/msft/repair.py,
`split_merged_paragraphs`, scripts/prove-repair.py

## Time

Planned: 45m

## Goal

Make `line_parity` green on the six cases that every arm so far fails, by splitting a reply that
carries every source sentence but one line break — a deterministic repair in front of the model,
not another training run.

## State at 2026-12-14 11:20 (measured, not assumed)

T615 (`docs/run-2026-12-14.md` §3) left six failing cases, identical in both arms:
`book2-c1-2, c8-2, c9-1, c12-1, c12-2, c18-1`. Each is a 2-line passage answered with 1 line.
T65, firing in the day's 13:00 window, asks whether a GBNF can force the second line on
`llama-server`.

This row starts from the other side of the same evidence: the merged line already holds the
content. Measured offline on the recorded rows
(`.venv/bin/python -I out/ruler/t65-split-feasibility.py`, rc 0, 50 cases per arm):

| arm | parity misses | reply/source chars | sentence ends in the body | distance from the source break to the nearest sentence end |
| --- | --- | --- | --- | --- |
| w10-heldout50 | 6 | 0.917–1.007 | 5–14 | 4–58 chars (median 16.5) |
| w11-heldout50 | 6 | 0.912–0.977 | 5–14 | 3–23 chars (median 12.5) |

Every failing reply has a sentence boundary close to the source's own paragraph break, so one
inserted newline at that boundary restores the expected line count without touching a character.
The failing set is format, not content — consistent with §1's length ratios (0.91–1.00 against a
0.98 median on passing cases).

## Steps

1. Write the repair as a pure function with its own tests: given a reply, the expected line count
   and the source passage, when the emitted non-empty line count is below the expected count and
   the body is at least 0.85 of the source length, split the longest line at the sentence end
   nearest the source's proportional break position. Never split a line that has no sentence end.
   Never touch a reply whose count already matches.
2. Prove it on the recorded rows first, no GPU and no requests: `line_parity` must go 44/50 to
   50/50 on both arms, with body characters unchanged (only newlines added) and no already-passing
   case altered.
3. Wire it into the product path (machinum-pipeline translation stage) behind the same condition,
   with `fallbackLines` unchanged, and prove it on the chapters behind the failing cases
   (`MT_ONLY_CHAPTERS=1,8,9,12,18`) plus the assembled book.
4. Journal the per-case before/after line counts and the `weak_cyr_lines` check.

## Done when

- A unit-tested splitter exists; a property test shows it never lowers a line count that is
  already correct and never invents a line without a sentence end.
- Reported: parity per arm before and after, character delta (must be exactly one newline per
  repaired case), and the split position per case.
- The product run on the five chapters reports green parity and the same `fallbackLines` count.

## Stopping number

Accepted when both recorded arms reach `line_parity 50/50` with `terms_block 50/50`, every insert
lands at a sentence end within one sentence of the source break, and character change equals the
number of inserted newlines. Refuted if any failing reply has no sentence end, or if a repaired
case needs more than one insert.

## Rules

No GPU, no requests to the box, no training. The experiment run does not commit; the loop gates
and commits.

## Graded 2026-12-14 15:55 — steps 1 and 2 done, step 3 remains

`src/msft/repair.py` (`split_merged_paragraphs`), `tests/test_repair.py` (41 tests, four property
tests) and `scripts/prove-repair.py` landed. Measured on the recorded rows, main tree, offline:

| arm | line_parity | terms_block | second_line_content | schema_validity |
| --- | --- | --- | --- | --- |
| w10-heldout50 | 0.88 -> **1.00** | 1.00 -> 1.00 | 0.86 -> 0.98 | 0.86 -> 0.98 |
| w11-heldout50 | 0.88 -> **1.00** | 1.00 -> 1.00 | 0.88 -> 1.00 | 0.88 -> 1.00 |

6 of 50 rows change per arm, one newline each, 44 byte-identical, and every insert sits on a
sentence end whose position is within 0.107 of the source's own break fraction.

The surviving w10 content failure is `book2-c7-1`, answered entirely in English — a
non-translation, not a merge (T621).

## Step 3 closed, 2026-12-14 18:00 — no product route exists

The plan's step 3 assumed the product sends a two-paragraph plain request and can accept a one-line
reply. It does not: plain mode is one paragraph per request (`llm.format.plain.md:3`,
`chapter.ts:49-66`), and block mode refuses a fused entry into `fallbackLines`
(`lines.ts:192-196`, `430-432`). A merged paragraph therefore never reaches `chapters/ru/`; it costs
a request. Evidence in `docs/run-2026-12-14.md` §17. `split_merged_paragraphs` stays landed and
tested; its remaining route is to split a fused block entry so it delivers the ids it swallowed,
and T7 step 5 prices that.

Row closed `Done`: the repair exists, its parity proof is on the record, and the step that would
have wired it into the product is refuted rather than pending.
