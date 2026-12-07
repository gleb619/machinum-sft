# T64 — material: an empty chat answer is stored as a fetched item and reaches the pack

## Keywords

Keywords: material, ask, empty, extract-error, pack


## Time

Planned: 30m

## Goal

Make `msft material run` reject an empty chat (`ask`) answer as a retryable item error, so a
3-byte `""` body never reaches the pack.

## Steps

1. Add a unit test: an `ask` payload with `text: '""'` produces `status='error'`, not `fetched`.
2. Apply the extract path's empty-body rule to the ask path.
3. Re-run the test file and `bash scripts/guard.sh`.

## Symptom

`msft material run` on 2026-12-07 asked qwen one question. The ask returned
`text: '""'` (a 3-byte body). The item was stored `status='fetched'`, `length(summary)=2`,
score 0.72, then packed and handed to the distill agent.

Evidence:

- `docs/material/raw/2026-12-07/qwen-chat-qwen-ai-d272cfbb.txt` — 3 bytes: `""`
- `SELECT url, site, status, score, length(summary) FROM items WHERE first_seen_at >= '2026-12-07'`
  → `('https://chat.qwen.ai?ask=2b55c1aa091c', 'qwen', 'packed', 0.72, 2)`

## Cause (hypothesis)

`_extract_error` refuses foreign host, `found: false` and empty-or-quoted-empty text for the
`extract` path. The `ask` path builds its item from the answer payload directly and does not run
that check, so a chat answer that came back empty (`""`) is treated as a successful fetch.

## Fix direction

Reject an ask answer whose normalised body is empty or `""` as a retryable item error, with the
same shape the extract path uses. Do not change the candidate status: the question is still worth
asking again.

## Done when

- A unit test feeds an ask payload with `text: '""'` and gets `status='error'` (not `fetched`).
- The 2026-12-07 qwen row is repaired by hand (`msft material retry <url>` and a re-run) or is
  recorded as a measured loss.
- `bash scripts/guard.sh` is green.
