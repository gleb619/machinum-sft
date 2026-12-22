# T628 — the block ruler is 3 ids while the product asks 6, and the failure class is a tag slip

## Keywords

Keywords: translate, block_id_coverage, block6-50, xml_shape, translated, fallbackLines,
probe, ollama

## Time

Planned: 60m

## Goal

Measure the block reply at the size the product sends (`translate.body.blockLines: 6`) and name
the one defect class the 3-id ruler already shows.

## State at 2026-12-22 08:40

- `docs/eval/block-50.jsonl` grades three-paragraph blocks. The product's sample sets
  `"translate.body.blockLines": 6` (`samples/sample2-practical/mt.json`), and the stage default
  is 6 (`packages/tools/src/normalization/translation-stage/config.ts:30-37`).
- `scripts/build-block-cases.py` gained `--window/--cases/--out`; the default run still writes
  `sha256 58a9008c`, and `--window 6 --out docs/eval/block6-50.jsonl` writes
  `sha256 26d6fa2b` (50 cases, ids 1..6).
- Graded 2026-12-22, ollama `/api/chat`, temperature 0, `think: false`, one window
  (`out/ruler/20261222T080434-t7-block/`):

  | arm | block_id_coverage (3 ids) |
  | --- | --- |
  | `machinum:4b-w10-counts` (served) | **50/50** |
  | `machinum:4b-w8-misc` | 50/50 |
  | `machinum:4b-w11-linevol` | 47/50 |
  | `machinum:4b-w8w10-soup` | 48/50 |

- Every one of the eight failing cases is `id 1 has no <translated>`: the reply closes the first
  entry `</translated> ... </translation>`. The three cases that trip it (`book2-c8-2`,
  `book2-c15-1`, `book2-c20-3`) are the dialogue paragraphs written with straight quotes.
- So fusion is not a product cost at 3 ids; the open questions are the tag slip and whether 6 ids
  holds.

## Steps

1. Grade the block6-50 round (w10-counts, base `machinum:4b`, w8-misc) and record the coverage and
   the failure classes per case.
2. If the tag slip recurs at 6 ids, decide the lever: a decode grammar on the closing tag, a
   block-shaped training slice (`scripts/build-block-slice.py`, 41 sliding 3-line windows in
   `data/slices/w10/book1-parallel-v3.jsonl`), or a product-side retry on the closing tag.
3. Keep the per-case failure list with the reply text, so the class is named and not just counted.

## Done when

- `docs/eval/block6-50.jsonl` is tracked and both rounds are quoted with their command.
- The tag-slip class is either fixed or carried by a named row with its evidence.

## Closed 2026-12-22 10:05 — the tag slip is a gate artifact, not a model loss

The product's `blockReplyEntries` ends the `<translated>` value at any closing tag; run on the
three w11 replies it returns 3 entries each with clean values, no `</translation>` in the text.
`_check_block_id_coverage` required a literal `</translated>`, so it failed replies the product
parses. `_TRANSLATED_RE` now mirrors the product (test
`test_block_id_coverage_accepts_a_mistyped_closing_tag`). Re-graded stored predictions:
w11-linevol 47/50 -> 50/50, w8w10-soup 48/50 -> 50/50; w10, w8 and the three block6 arms stay
50/50. All four arms cover every id at 3 and 6 ids; the "translate weight costs the block
format" bullet in `docs/run-2026-12-22.md` §1 is withdrawn. T632 Done.
