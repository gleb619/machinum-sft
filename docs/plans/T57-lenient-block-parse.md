# T57 — block replies lose `</result>`; the prompt fix is refuted, the parser is the lever

Keywords: translate, block-mode, xml, result-close, grammar, fallback, llama.cpp

## Goal

Recover the lines gemma already translated in its collapsed block reply, so the chapters stage stops
paying 5 per-line calls for every rejected block, without changing the model.

## Time

Planned: 3h

## Evidence (measured 2026-12-04 15:15, gemma-4-12B-it on llama.cpp `-np 5`, temp 0)

Replayed the 9 unique block prompts the pipeline actually failed on (dumps in
`/tmp/mt-translate-debug/`), 5 concurrent, `reasoning_effort: none`, `max_tokens 1600`:

| arm | fully parsed | lines covered |
| --- | --- | --- |
| base prompt | 7/9 replies | 37/47 |
| rule + worked two-element example | 7/9 replies | 37/47 |

The addendum changes nothing on the failing prompts. Deterministic at temp 0, at concurrency 1
and 5: `1/005` returns 6 `<result>` openers and 1 closer; `3/002` returns 6 openers and 4 closers.

Shape: gemma writes one `<result><id>N</id><translated>…` per line and closes only the last
element, so `blockCandidates` sees a nested soup and the id set check rejects. Every id is present
in the text; only the redundant closer is missing.

## Steps

- [x] Make `blockCandidates` (`packages/tools/src/normalization/translation-stage/lines.ts`) split
      on `<result>` openers and accept one entry per line when `<id>` and `<translated>` parse,
      closer or not. Reject when the extracted id set differs from the expected set.
- [x] Regression tests: 6 openers / 1 closer, 6 / 4, and a merged entry (two ids in one `<result>`)
      that must still be rejected.
- [x] A/B on chapters 1-3 at `-np 5`: gate on `fallbackLines` against today's 52 % and line parity
      against 33/31/33.
- [ ] If the lenient parse recovers fewer than 4 of the 6 lines, try a llama-server GBNF grammar
      forcing closed elements and measure its tok/s cost. — not needed, the parse recovered all.

## Result (measured 2026-12-04 16:02, gemma-4-12B-it on llama.cpp `-np 5`, :5021)

The fix lives in `blockReplyEntries` (`packages/tools/src/normalization/translation-reply.ts`):
each entry is delimited by the next `<result>` opener, and its value may end at `</translated>`,
`</result>` or the segment end. `blockCandidates` and `assertCompleteBlockIdSet` both read it, so
the id-set check still rejects a merged entry.

Chapters 1-3, block 6, concurrency 3, cache off, temp 0:

| arm | chapters stage | per chapter | calls/chapter | fallbackLines | parity |
| --- | --- | --- | --- | --- | --- |
| before (per-line fallbacks) | 155.4 s | 51.8 s | 17-21 | 12-15 of 16 | 33/31/33 |
| **lenient parse** | **58.7 s** | **19.6 s** | **3** | **0** | 33/31/33 |

Cyrillic 0.92 / 0.98 / 0.99, 0 parity errors, 0 metadata leaks, 0 foreign-script characters. Two
of the nine block replies in that window carried the defect (6 openers / 1 closer; 6 openers /
4 closers with 2 values unclosed) and both parsed.

Trap found on the way: the sample's tracked `mt.json` sets `llm.cache: true`, and settings outrank
`MT_LLM_CACHE=0`, so a rerun replays replies and finishes in 3 s with plausible `calls` numbers.
Disable it in `mt.json` for a timed arm, then restore the file.

## Done when

Chapters 1-3 report `fallbackLines` below 10 % with parity 33/31/33, the coder lane is restarted and
answers a real completion with 13.7 GB/card, and the numbers are in `docs/serving-decision.md`.
