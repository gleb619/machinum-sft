# T601 — summarize: an exact-count decode constraint for the residual over-production

## Keywords

summarize, item_count, exact count, GBNF, grammar constraint, decode-time, N=15,
docs/eval/summarize-holdout.jsonl, machinum:4b-w10-counts, T594, T65

## Goal

T594 supervised the requested note count and moved the 18-case ruler from 11/18 to 14/18
(N=15 0/6 -> 2/6). The residual is over-production, not a supervision gap: four of six N=15 cases
answered 16, 16, 20, 22 for `exactly 15`, and the two worst chapters are the ones with the most
material. Three chapters that w8 had never held now land exact, so the corpus change worked and the
model is trading the count against coverage.

This row tests the other lever on the same axis: a decode-time exact-count constraint on the
summarize task. Nothing is retrained.

## Time

Planned: 1h

## Result (2026-12-13) — the grammar works, the bar is met, the ruler cannot price it

Steps 1–4 done. Step 4's control: `out/ruler/t601-heldout50.py`, w10 Q4_K_S on `llama-server`,
constraint off, `docs/eval/heldout-50.jsonl` (all 50 booked translate cases), product translate
system prompt, temperature 0, `enable_thinking: false`, mean wall **3.3 s** over 50 requests,
`reasoning_chars 0` on all of them:

| gate | llama-server, constraint off | ollama 06:55 |
| --- | --- | --- |
| `no_chatter` | 50/50 | 50/50 |
| `line_parity` | **43/50** | 44/50 |
| `terms_block` | 50/50 | 50/50 |
| `schema_validity` | **43/50** | 44/50 |

The llama-server arm adds exactly one failure, `book2-c4-1`: it merged the case's two source lines
into one, the same server-sensitivity shape the summarize ruler showed (14/18 ollama, 12/18
llama-server). So a llama-server summarize route costs ~1 translate case on this ruler, not a
protocol change — and the constraint itself is attached per request in the summarize branch only,
so nothing on this path can see a grammar.

**Mechanism.** The product has no decode constraint today (`grep -rn grammar src` → nothing but
material's URL comments) and ollama's `/api/chat` has no GBNF field at all. `llama-server` does:
`POST /v1/chat/completions` accepts `grammar`, and a malformed one is refused rather than ignored —
`docker run … full-cuda /app/llama-server`, a CPU-only container (`-ngl 0`), one bad grammar:

```
HTTP 400 {"error":{"code":400,"message":"Failed to initialize samplers: failed to parse grammar"}}
```

**The grammar** (generated per case from `expected_lines`; N = 15 here, `[^\n]+` forbids an empty
note and `- ` is what `_ITEM_RE` counts):

```
root ::= "- " [^\n]+ "\n" "- " [^\n]+ "\n" … (N notes, N-1 newlines)
```

**The constraint overrides the prompt, so it is real.** CPU arm, prompt says "five notes", grammar
says twelve — the model answered twelve bullets and argued inside one of them ("You asked for five
notes, but I provided six…"). Without a grammar the same prompt answers five. The `N=5` grammar arm
was byte-identical to the free arm (392 chars): a conforming reply is untouched.

**Thinking must be off on this path.** `chat_template_kwargs: {"enable_thinking": false}` is the
llama-server equivalent of ollama's `think: false`. Without it the first arm spent all 400 tokens
inside `reasoning_content` and returned `content: ""`; with it, `reasoning_chars 0` on all 36 GPU
requests.

**The arm** (`out/ruler/t601-round.py --execute`, w10 Q4_K_S, same system prompt and 18 cases as
the 06:55 round, temperature 0, `-np 1`, mean over the 18 requests):

| arm | N=6 | N=10 | N=15 | total | mean wall |
| --- | --- | --- | --- | --- | --- |
| free (no grammar) | 6/6 | 5/6 | 1/6 | 12/18 | 3.6 s |
| constraint (exact-count GBNF) | 6/6 | 6/6 | 6/6 | **18/18** | 3.3 s |

Stopping number was `>= 15/18` with `N=15 >= 4/6`: **met, 18/18 and 6/6**, at no wall-time cost.

**What the constraint actually costs.** In the six over-producing cases the constrained reply is a
strict prefix of the free one — common prefix equals the whole constrained reply, and all 15/15 (or
10/10) constrained items appear verbatim in the free reply. The other 12 replies are byte-identical.
So the grammar truncates the surplus tail and does not damage the notes it keeps: ch04-c 22 -> 15
(2 481 -> 1 810 chars), ch16-c 22 -> 15 (2 030 -> 1 363), ch16-b 14 -> 10 (1 693 -> 1 212).

**Two caveats that keep this from being a shipped win.** First, `item_count` is satisfied by
construction, so the gate cannot price the facts that only the dropped tail carried — the prefix
evidence bounds the loss to the tail, it does not measure it. Second, the product talks to ollama,
which has no GBNF: shipping means a llama-server route for the summarize stage, or a protocol change
to a JSON-schema `format` with `minItems = maxItems = N`. Both are owner decisions, filed as T604.

Server sensitivity is worth keeping in mind for every later arm: the same tag scored 14/18 on ollama
at 06:55 and 12/18 free on llama-server at 07:26. The constrained arm does not depend on the server's
sampler, which is the one property the unconstrained arm lacks.

## Steps

- [x] 1. Read how the product constrains decoding today (`grep -rn "grammar\|grammarGbnf\|GBNF"
  src packages 2>/dev/null` and the ollama client call), and whether T65's exact-count grammar can
  be reused verbatim.
- [x] 2. Write the grammar for a summarize reply of exactly N bullet lines, generated per case from
  `expected_lines`, and prove it rejects a 16-item reply while accepting a 15-item one: a local
  check, no GPU (a grammar that accepts everything is the failure mode to kill first).
- [x] 3. One GPU window: probe `machinum:4b-w10-counts` on `docs/eval/summarize-holdout.jsonl`
  with the constraint, same system prompt and flags as the 2026-12-13 round, and grade with
  `msft.evaluate._evaluate_case` (`item_count`). Record the wall time beside the unconstrained arm
  from the same day.
- [x] 4. Grade the same arm on `docs/eval/heldout-50.jsonl` with the constraint off, so a constraint
  that leaks into the other protocols is visible. Done: `out/ruler/t601-heldout50.py`, 43/50 parity,
  50/50 terms, 50/50 no_chatter, one merged line more than the ollama arm (`book2-c4-1`).

## Stopping number

`item_count >= 15/18` with `N=15 >= 4/6` on the 18-case ruler, against the unconstrained w10 arm's
14/18 and 2/6 (2026-12-13), with `heldout-50` gates unchanged at 44/50 line parity, 50/50 terms and
44/50 schema. Below that, the row is closed with the number and the constraint is not shipped.

## Done when

The measured table exists for constrained vs unconstrained on the same case set and flags, the
`heldout-50` gates are quoted for both, and the grammar's own rejecting case is recorded. Restore
the coder lane before the report.

## Rules

One GPU job at a time; the lane may be stopped for the window and must be restored with a real
completion plus per-card RSS. No corpus rebuild and no retrain. No commit from the experiment run;
the loop reviews and commits.
