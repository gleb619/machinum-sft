Measured on the product stage over 21 book2 chapters (T609): machinum:4b-w10-counts returned exactly 6 notes per chapter (21/21, zero retries), machinum:4b-w8-misc returned 'expected 10 notes, got 15' and 'got 38' in three attempts. The json route is a tag property. Decide: promote w10-counts to the served incumbent (it also grades 18/18 on the 18-case ruler) or continue T594-style count supervision until w8 obeys minItems/maxItems. Evidence: docs/run-2026-12-13.md section 18.

## Evidence added at T609 close (2026-12-13)

`machinum:4b-w10-counts` met the pre-registered bar once the route carried the constraint:
18/18 on the summarize ruler with the guarded json route (T608), 14/18 free (T594), and 21/21 exact
counts on the product stage over all 21 book2 chapters with zero retries (T609, 66 s). The served
`machinum:4b-w8-misc` fails the same stage twice in three attempts (`got 15`, `got 38`), so it cannot
carry the route. The soup is not an alternative: `machinum:4b-w8w10-soup` graded 10/18.

Promotion is therefore a one-tag swap plus the `MT_SUMMARY_NOTES_COUNT` default, and the reversible
default is to grade w10 as incumbent on `heldout-50` first (it dominates today on N=6/N=10) before
swapping the served tag.
