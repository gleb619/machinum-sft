# T583 — the v7 balance down-sampled typofix out of its own protocol

## Keywords

machinum-4b-w7-misc, typofix, supervised weight, scripts/build_corpus_w7.py, w4-typofix-val-1, T581

## Goal

The v7 corpus cut typofix from 134 records to an even stride of 46 to bring it down from 72.8 % of
the supervised tokens to ~24 %. That brought the `<terms>` protocol back (translate terms_block
43 -> 48 of 50 on unseen book2 windows against w6 under the same prompt), but typofix lost a case
on the misc ruler: `w4-typofix-val-1` expects 10 lines and v7 wrote 7, while `machinum:4b-w6-misc`
— trained on all 134 — passes 6/6. v7 also over-ran a count instruction (12 notes for "exactly 10").

So the balance has a floor: at ~24 % weight the protocol stops holding its own line count. The
question is where between 46 and 134 that floor sits, measured on a ruler that is not memorised.

## Time

Planned: 1h30m
Estimated: -

## Steps

- [ ] Land T582 first (ruler exclusion list + per-protocol val); without it no v8 number is honest.
- [ ] Build three corpus arms from the same builder with typofix kept at 46, 92 and 134, each with
      `dedupe: false` and the exclusion list; record the resulting supervised shares.
- [ ] Train one arm per GPU window (weekday budget), grade on heldout-50 plus the 10 misc cases
      that are excluded from training, and report paired per-case deltas, not just gate counts.
- [ ] Keep the arm that holds typofix line_parity 6/6 while keeping terms >= 46/50.

## Done when

One arm shows typofix line_parity back to 6/6 on the excluded cases and translate terms_block at
least 46/50 on heldout-50, with the supervised share table beside both numbers. If no arm does,
report the trade-off as a measured frontier and close the row with it.

## Result

CPU half graded 2026-12-08 12:52 (`3696f41`), reproduced by the loop, not taken from the agent's
report:

- Three arms on disk, record counts from `wc -l` over the five JSONL: `v7-tf46` 433, `v7-tf92` 479,
  `v7-tf134` 521 — matches `out/weekend/T583/SHARES.md` (176,067 / 210,517 / 242,587 supervised
  tokens, typofix share 20.5 / 33.5 / 42.3 %).
- Default byte-identity reproduced: `.venv/bin/python scripts/build_corpus_w7.py --out /tmp/tfdef`
  then `sha256sum` over both dirs — 5/5 digests equal the committed `data/slices/w7/v7`.
- `pytest tests/test_build_corpus_w7.py -q` 1 passed; `ruff check` clean; `GUARD OK` twice (dirty and
  clean `3696f41`).
- Three configs plan with rc 0 and `class "fits"` (6.4 GB estimate, `base_dir: ".."`).

GPU half graded 2026-12-08 15:12 by the loop, not taken from the agent's report. Artifact
`machinum:4b-w9-tf92` (tag id `956588817317`, 2 635 700 992 B, 4.8535 BPW), probed with
`bash out/w7/probe_only.sh machinum:4b-w9-tf92 w9-tf92` against the HEAD product prompt, 74
responses, all `100% GPU`:

| ruler | w9-tf92 | v8 | v7 | w6 |
| --- | --- | --- | --- | --- |
| typofix `line_parity` (excluded cases) | **6/6** | 6/6 | 5/6 | 6/6 |
| heldout-50 `terms_block` | **50/50** | 49/50 | 48/50 | 43/50 |
| heldout-50 `line_parity` | 45/50 | 44/50 | 48/50 | 45/50 |
| heldout-50 `schema_validity` | 45/50 | 43/50 | 46/50 | 39/50 |
| heldout-50 `no_chatter` | 50/50 | 50/50 | 50/50 | 50/50 |
| misc ruler (24 excluded cases) | 22/24 | 24/24 | 22/24 | 23/24 |

Supervised typofix share at this arm: **33.5 %** (479 records, 210,517 supervised tokens).

Both lines of the stopping number are met, so the typofix floor sits at **92 of 134**, not 46. The
cost is `summarize item_count` 4/6: `w4-summarize-val-1` wrote 12 notes for "exactly 10" and
`w4-summarize-val-4` 14 — the over-run v7 showed is back at tf92 and it drops the misc ruler from
v8's 24/24. The 5 heldout-50 failures are the same book2 dialogue-merge ids v8 fails
(`c1-2`, `c8-2`, `c12-1`, `c12-2`, `c18-1`), so no new defect class.

<!-- provenance: manual campaign 2026-12-08 -->
