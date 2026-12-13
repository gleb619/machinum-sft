# T608 — the guarded json route grades 18/18 on the summarize ruler

## Keywords

summarize, item_count, json schema, ruler, T601, T604, T606, T607

## Result (2026-12-13)

`out/ruler/t608-guarded-round.py` (machinum-sft), one lane window on the box's ollama,
`machinum:4b-w10-counts`, temperature 0, `reasoning_effort: none`, 18 cases from
`docs/eval/summarize-holdout.jsonl`, report at
`out/ruler/20261213T092128Z-t608-guarded/report.json`.

| arm | N=6 | N=10 | N=15 | total | mean wall |
| --- | --- | --- | --- | --- | --- |
| bullets control, no constraint | 6/6 | 6/6 | 0/6 | 12/18 | 3.38 s |
| guarded json + schema (T606 guards, T607 block) | 6/6 | 6/6 | 6/6 | **18/18** | 3.41 s |

Guarded arm: every reply passed on the first attempt (zero retries, zero guard rejections); the
longest element was 161 chars against the 320 cap, so no count was bought by fusing notes. The
control's six N=15 failures over-produced (16, 16, 16, 19, 16, 16).

Stopping number `>= 15/18` with `N=15 >= 4/6`: met, 18/18 and 6/6.

Caveats: the control arm measured 14/18 at 07:50 on the same tag and 12/18 here — the ruler moves
with the server session, so the guarded arm's value is its construction (count enforced, guards
clean), not the six-case delta. `item_count` still cannot price the facts a shorter reply omits;
T601's prefix evidence bounds that loss.

Lane restored before the report: `running/healthy`, 13 772 / 13 740 MiB, `ollama ps` empty,
completion `finish_reason: stop`.
