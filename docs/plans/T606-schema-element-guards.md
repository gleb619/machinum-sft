# T606 — the schema route cannot buy its count by fusing notes

## Keywords

summarize, json schema, minItems, fused element, notes tool, llm-client, guards

T604 measured `ollama /v1` honouring a strict `json_schema` with `minItems = maxItems = N`
(15/15, 10/10, 6/6): the count is enforced by construction. The same window showed the price.
`sum-hold-ch16-c` packs 14 facts behind a `.,` separator inside one 965-character element, so
`item_count` reads 15/15 while the product holds four notes and a paragraph. At N=10 on
`sum-hold-ch16-b` the arm also dropped the free reply's closing beat. The decision
(`docs/serving-decision.md`) is route 2 **with element guards**; this row is those guards, in
`machinum-pipeline`.

## Goal

The notes tool can ask for a strict `notes` array of exactly `count` elements, and a reply that
fuses several notes into one element is refused instead of rendered as one note.

## Time

Planned: 45m

## Question

Can the notes tool ask for `{"notes": string[]}` with `minItems = maxItems = count` and refuse a
reply whose elements fuse several notes, while the default bullet path renders byte-identically?

## Steps

- [ ] 1. `packages/tools/src/core/llm-client.ts` and `core/llm-sdk-transports.ts`: accept
  `jsonSchema?: { name: string; schema: Record<string, unknown> }` and send
  `response_format: { type: 'json_schema', json_schema: { name, strict: true, schema } }`. A test
  asserts the request body and that it wins over `responseFormat: 'json'`.
- [ ] 2. Thread the schema from the notes tool to the request as `responseSchema` on the shared LLM
  option surface, so no other tool's body changes.
- [ ] 3. `notesFormat?: 'bullets' | 'json'` on `createNotesSummaryTool`, default `'bullets'`. In json
  mode build, at invoke time,
  `{type:'object', properties:{notes:{type:'array', items:{type:'string'}, minItems: n, maxItems: n}},
  required:['notes'], additionalProperties: false}`.
- [ ] 4. Json-mode validator: parse `content`, require an array of exactly `count` non-empty strings,
  and reject with a named reason any element matching `/\.\s*,/` or longer than a named constant
  (`NOTES_ELEMENT_MAX_CHARS = 320`). A rejection goes to the existing retry loop and then the
  heuristic fallback; a fused element is never rendered as one note.
- [ ] 5. Tests: request body for both transports; validator cases below; and the default bullets
  prompt render byte-identical (length + sha256).

The validator fixtures are the real strings from
`machinum-sft out/ruler/20261213T054954Z-t604-schema/report.json` (case `sum-hold-ch16-c`, arm
`schema`, last element, 965 characters, 14 facts joined by `.,`). Inline them; the mt repo cannot
read that file.

## Stopping number

The stored T604 fused element is rejected by name in a test, a clean 15-element reply passes, a
`count - 1` reply is rejected, and the default bullets prompt render hashes equal before and after.
Below that the row stays open.

## Done when

`pnpm --filter @mt/tools build`, `pnpm --filter @mt/tools exec vitest run` on the touched test
files, `pnpm typecheck` and `pnpm lint` are green in the worktree, and the diff stays inside
`packages/tools/src/core/{llm-client,llm-sdk-transports}.ts`,
`packages/tools/src/normalization/schema/{summary,llm}.ts` and `packages/tools/tests/`.

## Rules

No GPU: this is a CPU change and the resident coder lane is not touched. Work happens in a
worktree on a branch. The agent does not commit; the loop re-runs the gate on the tree it leaves,
then commits and merges `--ff-only`.