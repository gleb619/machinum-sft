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
<!-- provenance: manual campaign 2026-12-08 -->
