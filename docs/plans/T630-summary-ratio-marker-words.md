# T626 — `summary_ratio` counted list markers and JSON syntax as words

## Keywords

Keywords: evaluate, summary_ratio, R6, writeSummaries, bullet markers, json notes

## Time

Planned: 20m

## Goal

Grade R6 with the same word count the product uses, so a reply the pipeline accepts is not failed.

## State before

- `_check_summary_ratio` divided `len(_clean_reply(reply).split())` by `body_words`.
- The product strips the leading `- ` before counting (`writeSummaries`,
  `summary-bullets.ts:9,47`).
- Measured on the stored arms: `sum-hold-ch21-c` read 0.257 (fail) raw against 0.246 (pass)
  stripped; w10 R6 was 21/24, w11 20/24.
- A `{"notes": [...]}` reply was counted on its JSON syntax.

## Change

- `_summary_words(reply)` counts note strings for a json-notes reply and strips the list marker
  per line for a bullet reply; `_check_summary_ratio` uses it.

## Done when

- A 2-bullet 6-word reply on a 24-word body reads 0.250 and passes; a json reply is counted on its
  note strings only (12 words body -> 0.250 pass, 11 -> 0.273 fail).
- Re-graded stored arms: w10 `summary_ratio` **22/24**, `item_count` 24/24; w11 21/24 with its
  count miss; `ruff` clean.

## Steps

1. Add `_summary_words(reply)` and use it in `_check_summary_ratio`.
2. Update the json-notes test and add the bullet-marker test.
3. Re-grade the two stored summarize rulers and quote the new cells.
