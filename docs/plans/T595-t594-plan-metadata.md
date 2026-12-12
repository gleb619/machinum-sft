# T595 — T594's plan carries another row's ID and numbered Steps

## Keywords

docs/plans/T594-variable-n-summarize-supervision.md, at kanban lint, checkbox, provenance, T594

## Goal

`at kanban lint` (rules 2026-12-08.1) is red on the T594 plan file. Measured 2026-12-12 14:55:

```
.at kanban lint  ->  rc=1, "5 violation(s) found"
  - line 82: T594 plan Steps item '1. Pick the teacher and prove its own count adherence first: …'
    is not a checkbox ('- [ ] ...')   (same for items 2-5)
```

Two authoring defects in `docs/plans/T594-variable-n-summarize-supervision.md`:

1. The Steps section is a numbered list (`1.` … `5.`), so lint rejects all five items.
2. The H1 reads `# T593 — …` while the board row is T594; nothing lints an H1, so the mismatch
   survives silently.

Nothing is blocked today: T594 is already `In Progress`, so a red lint does not stop its work — it
stops the *kanban loop* from picking up new work. The T594 owner fixes both lines, because the plan
is that row's record; this row exists so the defect is not lost.

## Time

Planned: 10m
Estimated: -

## Steps

- [ ] Rename the plan's H1 to T594.
- [ ] Convert the five Steps items to `- [ ]` checkboxes, text unchanged.
- [ ] `at kanban lint` prints 0 violations (rc=0).

## Done when

`at kanban lint` exits 0 with no violations and the T594 plan's H1 carries T594.
