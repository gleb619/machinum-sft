# T52 — give the pi-coder eval a base baseline before trusting its 5/18

Keywords: eval, baseline, arena, corpus, promotion

## Time

Planned: 2h

## Goal

Turn "the tuned model scored 5/18" into a delta against the base model, measured the same way, so
a promotion or rejection is a number and not an impression.

## Why this is needed

An 18-task run through `at corpus eval run --execute` scored 5/18 pass, 9/18 solve, 255.6 s. Two
things make that unusable as evidence today:

1. **No baseline.** `eval score --baseline` has nothing to compare against, so 5/18 says nothing
   about whether tuning helped or hurt.
2. **The lane was being swapped while it ran.** The tuned container and the base container both
   answered `:5013` within that window, so which weights produced the 18 traces is not proven.

Four of the failures (binary-search, lru, run-length, roman) produce correct code and fail only on
`trace:no_tool_error` — 2-3 erroring tool calls each. That is an edit-argument precision problem,
not a knowledge problem, and it is the cheapest thing to fix.

## Steps

- [ ] Serve the base model on `:5013` and confirm which file is loaded (`docker inspect` the
      container's `-m` argument, or `/v1/models` root path) rather than assuming.
- [ ] Run the same 18 tasks with the same harness and store the run id; record the model identity
      next to it.
- [ ] Repeat for the tuned GGUF, one engine at a time, so each run has exactly one server behind
      the port.
- [ ] Compare per task, not just totals, and split the failures into "wrong code" and "right code,
      bad tool call".
- [ ] Write the delta into this plan and decide: promote the tuned artefact, retire it, or fix the
      tool-call surface first.

## Done when

Two runs of the same 18 tasks exist with their model identities recorded, a per-task delta table is
in this file, and the next action follows from the split between code errors and tool-call errors.
