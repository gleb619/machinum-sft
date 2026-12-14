# T619 — eval: a line-count gate passes on junk; grade the second line's content

## Goal

A translate score must fail when the second paragraph's translation is a duplicate of the
first line or a sentence about the translation, not prose. `msft eval` today scores
`line_parity` on how many non-empty lines the reply has.

## Measured evidence (2026-12-14, w10-counts GGUF on :5017, the six failing heldout-50 cases)

| arm | line_parity (count) | weak-cyr lines | content pass |
| --- | --- | --- | --- |
| free | 0/6 | 0 | 0/6 |
| grammar (2 lines, `<` excluded) | 5/6 | 5 | 0/6 |
| grammar_cyr (each line starts with a Cyrillic letter) | 6/6 | 0 | 1/6 |

`grammar_cyr` reached 6/6 because the model filled the forced second slot with a duplicate of
the first line (`book2-c1-2`, similarity 0.98), a meta-commentary (`Вот список терминов …`), or
38-60 chars of non-translation (`Всё, что было в оригинале, было переведено на русский язык.`).
Only `book2-c9-1` held (second line 0.97 of the source length, real prose).
Scorer and report: `out/ruler/t65-content-check.py`, `out/ruler/t65-content-report.json`.

## Steps

1. Add `second_line_content` to the translate ruler in `src/msft/evaluate.py`, reading the
   source's second paragraph from the case record and the reply's second line.
2. Fail when similarity to line 1 is >= 0.9, the length ratio to the source paragraph is outside
   0.5-1.8, Cyrillic share < 0.5, or the line carries a translation meta phrase.
3. Add a property test: a duplicated line fails, a real second paragraph passes, a meta line fails.
4. Re-grade both stored prediction sets and confirm content 1/6 (grammar_cyr) and 0/6 otherwise.

## Time

Planned: 1h

## Done when

- `pytest -q` green and `ruff check .` clean.
- `msft eval` on `out/ruler/20261214T132951-t65` reports content 1/6 for `grammar_cyr` and 0/6
  for `free`; the six cases fire the gate.
- `bash scripts/guard.sh` prints `GUARD OK`.

## Keywords

eval, ruler, line_parity, translate, gate
