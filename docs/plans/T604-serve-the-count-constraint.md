# T604 — how the exact-count constraint reaches the product

## Keywords

summarize, item_count, GBNF, grammar, llama-server, ollama, JSON schema, protocol, serving, T601

## Goal

T601 measured an exact-count GBNF on the summarize stage: 18/18 `item_count` (N=15 6/6) against
12/18 for the same arm unconstrained on the same server, at no wall-time cost, and the six
over-productions truncated to the tail (constrained reply is a strict prefix, all kept notes
verbatim). The measurement is not a shipped behaviour, because the product talks to ollama and
`/api/chat` has no GBNF field.

This row is the decision, not the measurement. Two routes, both costed by the same 18-case ruler:

1. **A llama-server route for the summarize stage** — reuse T601's container shape
   (`llama.cpp:full-cuda`, `-ngl 99`, `-np 1`, `--jinja`, `chat_template_kwargs.enable_thinking
   false`, `grammar` per request). Serve the same GGUF blob the tag holds, so no requant.
2. **A protocol change on the ollama path** — ask for JSON under a schema with
   `minItems = maxItems = N`, render bullets from it. No new server, but every consumer of the
   summarize reply changes shape and the gate set changes with it.

The owner decides; the loop's job is to hand them the cost of each route.

## Time

Planned: 1h

Steps 1-3 spent 32 min (2026-12-13 10:13-10:45); step 4 waits on the owner.

## Steps

- [x] 1. Cost route 1: what the pipeline must change to point one stage at llama-server (config keys,
      endpoint, health check, the `think: false` equivalent), and whether a second server can hold
      VRAM beside `vllm-coder` (a 4B Q4_K_S is 2.6 GB; count it, do not assume).
      **3 files** (`llm-client.ts`, `llm-sdk-transports.ts`, the summary tool); no new provider code.
      Co-residency **fails**: with the lane at 14 326 / 14 294 MiB the server dies in 2 s on
      `cudaMalloc failed` for a 112 MiB compute buffer (`out/weekend/T604/co-residency.py`).
- [x] 2. Cost route 2: list every consumer of the summarize reply (`grep -rn` the protocol name,
      the tools' parsers, the prompts) and the gates that would need rewriting. Quote the number of
      files, not a qualitative "bigger".
      **3 files**, no server change, no downtime — provided the parser renders the `- ` bullets back
      from the JSON, which leaves `book-outputs.ts`, the prompt slot and the gates untouched.
- [x] 3. Price the unmeasured axis before either route ships: a coverage check that maps each note
      to the source sentences it summarises, run on the T601 free and constrained replies. If the
      dropped tail carried facts the kept 15 do not, the constraint is a trade and the owner needs
      the number.
      **6 of 18 cases over-produced; 22 notes dropped; 22/22 carry content the kept notes lack.**
      In `sum-hold-ch16-c` and `sum-hold-ch04-c` the dropped notes are the chapter's resolution.
      `out/ruler/t604-coverage.py`.
- [ ] 4. Record the decision with its numbers in `docs/serving-decision.md` (that file already owns
      "which server for which role"), and close the row.

## Stopping number

A route is chosen with (a) the pipeline diff size in files, (b) the VRAM each route adds, and (c) the
coverage delta between the free and constrained replies. No route is adopted on `item_count` alone:
T601 showed the gate is satisfiable by construction.

## Done when

`docs/serving-decision.md` names the route, the measurement from step 3 exists, and the row is
closed with the owner's answer or an explicit "not now" with the reason.

## Rules

No GPU work in this row until step 3; steps 1-2 are reading and grepping. Lane restored after any
window. No commit from a delegated run; the loop reviews and commits.
