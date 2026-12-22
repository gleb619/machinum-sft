# T7 — grade translate parity in the product's own request shape

## Keywords

Keywords: translate, eval, ruler, line-parity, block-mode, docs/eval/block-50.jsonl,
src/msft/evaluate.py (block_id_coverage), src/msft/probe.py (per-case system/mode),
packages/tools/src/normalization/translation-stage/lines.ts

## Time

Planned: 60m

## Goal

Replace the translate promotion axis that grades paragraph-break preservation on a prompt the
product never sends with a gate that measures the defect the product actually pays for: an id block
whose entries fuse.

## State at 2026-12-14 18:00 (measured, no GPU)

- `docs/eval/heldout-50.jsonl` is **50 cases, 49 with two paragraphs, 1 with three, 0
  single-paragraph**; `out/eval/heldout-50/build_cases.py` builds each window as two consecutive
  paragraphs joined with `\n`.
- The product's plain mode is one paragraph per request: `llm.format.plain.md:3` says "The text is
  provided as a single unit (one line or paragraph)", and `translateTaggedChapter` makes every
  non-empty source line one job (`chapter.ts:49-66`).
- Block mode groups consecutive lines into one xml request with `<id>`s (`chapter.ts:93`), and a
  fused entry is refused: `candidateLine` returns `undefined` for a value containing `\n`
  (`lines.ts:192-196`), and the line is charged to `fallbackLines` (`lines.ts:430-432`).
- So a merged paragraph cannot reach `chapters/ru/`; it costs one extra request. Measured on a real
  arm, ch13 of `t577a1`: `retry=skip:block-id-set`, `calls=8 fallbackLines=4`
  (`docs/run-2026-12-07.md:155`).
- Consequence: the six heldout-50 parity failures are an off-protocol probe result, not a product
  text defect. T618 step 3 has no product route as written, and T585/T615/T65 were spent on this
  axis (`docs/run-2026-12-14.md` §17).

## Steps

1. Builder `scripts/build-block-cases.py`, offline: windows of 3 consecutive paragraphs from the
   21 book2 chapters, user turn rendered exactly as the product's xml mode (one
   `<result><id>N</id><origin>…</origin></result>` per line), system = the xml render of
   `out/eval/product-translate-system.txt`, one case per window with `expected_ids: [1,2,3]`.
   Deterministic and pinned: two runs must print the same sha256. Output `docs/eval/block-50.jsonl`
   (tracked).
2. Probe: carry `system` and `mode` per case; a case carrying them overrides the run-level
   `--system`, so one probe run grades block cases beside plain ones.
3. Gate `block_id_coverage` in `GATES` and in `TASK_GATES["translate"]`: a reply must carry exactly
   the ids the case asked for, each `<translated>` value on a single line. A missing, duplicate,
   renumbered or multi-line entry fails and names the id. The gate reports `None` when the case has
   no `expected_ids`, so stored plain predictions keep their numbers.
4. Offline proof, no GPU and no requests: `msft eval` on the stored w10 and w11 predictions reports
   `block_id_coverage` not applicable on all 50 and leaves the numbers unchanged (44/50 parity,
   50/50 terms, 44/50 schema); a stub reply with one fused entry fails, one with three entries
   passes, a renumbered id fails.
5. Grade `machinum:4b-w10-counts` on block-50 in a GPU window and quote the coverage with the
   per-case failures.

## Done when

- The gate sits in both tuples and step 4 holds on the stored arms.
- Two builder runs produce the same sha256.
- One real arm's coverage is quoted with its command and its failing cases.

## Stopping number

- Coverage **>= 47/50** on the promoted tag says fusion is not a product cost on this book.
- Below that the cost is real: T618's splitter gets its route inside block reply handling, graded
  as `fallbackLines` per chapter.
- Refuted if the block-shaped prompt moves nothing: identical coverage to the plain arm would say
  the shape is irrelevant, and the row closes with that number.

## Rules

No GPU and no requests in steps 1-4; no training. The agent does not commit; the loop gates and
commits.

## State at 2026-12-14 18:45 (dispatched)

- `docs/eval/block-system.xml.txt` (tracked, 2501 B, sha256 `987b3995…`) is the product's real
  xml-mode system render from
  `machinum-pipeline/samples/sample2-practical/.mt-translate-chapters-EPT6WI/.mt-translate-prompts.jsonl`
  (3194 B, `0231d08a…`), with the chapter-summary slot and the glossary-terms slot removed and the
  per-request id count replaced by `{{N}}`.
- Steps 1-4 went to `at -a ds-code` in worktree `machinum-sft-T7-block50`, run
  `black-sharp-ton618-7ax44`, scope the builder, `evaluate.py`, `protocols.py`, `probe.py` and the
  tests; no commit from the agent.
- Block cases carry `expected_ids` and no `expected_lines`/`source`, so `line_parity` and
  `second_line_content` stay not-applicable on them and the new gate is the only line check.

## State at 2026-12-14 19:10 (steps 1-4 graded and landed)

- Worktree `machinum-sft-T7-block50` run `black-sharp-ton618-7ax44` exited 0 after 8 min. Graded
  by the loop, not by the child's summary: `PYTHONPATH=src .venv/bin/pytest` → 1016 passed, 4
  skipped; `ruff check .` clean; two builder runs → `sha256 58a9008c…` both times; `system` on all
  50 cases is `docs/eval/block-system.xml.txt` with `{{N}}` → 3 (byte-equal, checked per case).
- The child's two rulings survived verification and were real: `xml_shape` had no `translated` in
  `_XML_TERMS` (the product's own xml contract asks for it, and `_check_block_id_coverage` already
  required it), and `terms_block` demanded a report the block render never requests. On the
  correct synthetic arm the child's tree scored `xml_shape 0/50`, `terms_block 0/50`,
  `schema_validity 0/50` — an instrument that reports red on correct output.
- Fixed in the loop: `_XML_TERMS` now accepts `translated`; a case may declare
  `expect_terms: false`, and `terms_block` reports not applicable then (stored arms carry no flag,
  so their 50/50 stands). Builder emits the flag, and the book path honours `MSFT_BOOK2`.
- After the fix, the same arm: `block_id_coverage 50/50`, `xml_shape 50/50`, `terms_block` n/a,
  `line_parity` n/a, `schema_validity 1.0`. Defective twin (one dropped id, one fused entry):
  coverage 8/50, `schema_validity 8/50`, failures named per case.
- Stored arms re-graded on the fixed code: w10 and w11 both `line_parity 0.88`, `terms_block 1.0`,
  `block_id_coverage` null, `schema_validity 0.88` — the numbers that must not move did not.
- Step 5 remains: a real arm on block-50 needs a GPU window (weekday 13:00-14:00 or the weekend).

## State at 2026-12-22 08:45 (step 5 graded; the stopping number is met, row closes)

One GPU window (`out/ruler/t7-block-round.py`, log `out/ruler/t7-block-20261222T080434.log`,
raw rows under `out/ruler/20261222T080434-t7-block/`), ollama `/api/chat`, temperature 0,
`think: false`, lane stopped for the window and restored `running/healthy` with a real completion:

| arm | `block_id_coverage` | failures |
| --- | --- | --- |
| `machinum:4b-w10-counts` (served) | **50/50** | none — every gate green |
| `machinum:4b-w8-misc` | 50/50 | none |
| `machinum:4b-w11-linevol` | 47/50 | `book2-c8-2`, `c15-1`, `c20-3` |
| `machinum:4b-w8w10-soup` | 48/50 | `book2-c8-2`, `c15-1` |

Step 5 asked for one real arm's coverage with its failing cases: the incumbent is 50/50, above the
47/50 bar, so **fusion is not a product cost on this book** and the row closes on that number.
T618's splitter keeps its unit tests and no product route.

The failure that does recur is a closing-tag slip: every failing case reads
`id 1 has no <translated>` because the reply closes the first entry `</translated>` and then
writes `</translation>`. The three cases that trip it are the straight-quote dialogue paragraphs,
and they trip on three different arms. Carried by T632, with the product's own block size
(`blockLines: 6`, `docs/eval/block6-50.jsonl`, sha256 `26d6fa2b`) graded in the same session.
