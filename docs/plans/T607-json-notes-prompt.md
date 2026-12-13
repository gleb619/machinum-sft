# T607 — json notes mode must ask for the JSON object it validates

## Keywords

summarize, notes tool, json mode, system prompt, prompt block, render pin

T606 landed `notesFormat: 'json'` (strict `notes` array of exactly `count` elements, element
guards) but `createNotesSpec` still renders `defaultSummarySystemPrompt('summary.output.bullets')`
for both formats, so a json-mode request carries a prompt that asks for `- ` bullet lines and a
`json_schema` that forbids them. A model that obeys the prompt fails `validateNotesJson` on all
three retries and the tool silently answers with `heuristicNotes`, so the route's score would be
the heuristic's score. Measured today: the guarded arm has no number yet because of this.

## Goal

In json mode the system prompt asks for the JSON object the validator accepts, and the default
bullets prompt renders byte-identically to today.

## Time

Planned: 20m

## Steps

- [ ] 1. Add the bundled block `packages/tools/prompts/summary.output.json.md`. It must (a) open
  with `## Output contract (JSON notes mode)`, (b) state that the bullet-list formatting described
  earlier in the prompt does not apply in this mode, (c) give the shape
  `{"notes": ["<note 1>", "<note 2>", ...]}`, (d) require exactly the requested number of elements,
  one self-contained fact per element, no element joining facts with `.,` or semicolons, no element
  over 300 characters, and nothing outside the JSON object.
- [ ] 2. `packages/tools/src/normalization/schema/summary.ts`: add
  `export const SUMMARY_OUTPUT_JSON_BLOCK = 'summary.output.json'` beside the existing block
  constant, and make `createNotesSpec` pass `json ? SUMMARY_OUTPUT_JSON_BLOCK :
  'summary.output.bullets'` to `defaultSummarySystemPrompt`. Nothing else in the spec changes.
- [ ] 3. Regenerate `src/generated/prompts.ts` with `pnpm --filter=@mt/tools gen:prompts`; the
  bundled-prompts sync test must pass on the regenerated file.
- [ ] 4. Tests in `packages/tools/tests/`:
  - json mode's composed system prompt contains `## Output contract (JSON notes mode)` and
    `{"notes"`, and does **not** contain `## Output contract (bullet-list mode)`;
  - the JSON block renders after the `summary.system` bullet example (the override sentence must
    be the last formatting instruction the model reads);
  - the default `createNotesSummaryTool()` prompt render is unchanged: 4934 chars, sha256 prefix
    `4b152757` for the system prompt and 993 chars, `8a2493d2` for the user prompt (the pins T606
    left);
  - a reply that is a JSON object of exactly `count` clean elements is accepted in json mode;
  - a bullet-line reply is rejected with a named reason in json mode (not silently accepted).

## Stopping number

Both render pins hold (4934 chars / `4b152757`, 993 chars / `8a2493d2`), the json-mode prompt
carries the json contract and not the bullets one, the two validator cases pass, and the touched
test files plus `pnpm typecheck` and `pnpm lint` are green.

## Done when

`pnpm --filter @mt/tools build` rc 0, the touched test files green with their counts, `pnpm typecheck`
and `pnpm lint` green in the worktree, and the diff stays inside
`packages/tools/prompts/summary.output.json.md`, `packages/tools/src/generated/prompts.ts`,
`packages/tools/src/normalization/schema/summary.ts` and `packages/tools/tests/`.

## Rules

No GPU, no request to any served model: this is a prompt-render change and its proof is the pins
plus the validator cases. Work in the repo tree on the current branch state; do not commit, do not
push, do not run `git stash`/`reset`/`rebase`. The loop re-runs the gate on the tree you leave.
The next tick measures the guarded route on the 6 summarize holdout cases in a lane window.
