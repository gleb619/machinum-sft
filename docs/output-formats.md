# Output formats: what the models actually follow (2026-12-04)

Two jobs, five formats, measured on `machinum:4b` (Q4_K_S) and `gemma-4-12B-it-heretic` (Q4_K_M),
ollama `/api/chat`, temp 0, `think: false`, six cases per format. Parsers are strict and mirror the
product's own: properties `^(\d+)\s*=(.*)$`, a closed `<terms>`/`<result>` block, one JSON object per
line, exact three-column TSV.

## Terms extraction (multi-field records, `en`/`ru`/`type`) — 4B

| format | parsed | terms | avg tokens |
| --- | --- | --- | --- |
| XML `<terms><term .../></terms>` | **6/6** | 20 | 74.7 |
| JSON object `{"terms":[...]}` | **6/6** | 20 | 70.3 |
| JSONL, one object per line | **6/6** | 22 | 78.3 |
| properties (`1.en=`, `1.ru=`, `1.type=`) | 3/6 | 11 | 83.5 |
| TSV | 4/6 | 16 | 53.8 |

The properties failures are not sloppiness: the model emits `1.en=…, 1.ru=…, 1.type=…` on **one**
comma-separated line, because "one key=value per line" is a rule about lines, not about records. TSV
fails because the model writes the literal string `<TAB>` instead of a tab character.

## Line-keyed translation (structure must survive)

| format | 4B | gemma-12B | avg tokens (gemma) |
| --- | --- | --- | --- |
| plain text, one line per line | 2/3 | 1/3 | 45.0 |
| properties (`N=translation`) | **0/3** | **3/3** | 50.7 |
| XML (`<line id="N">`) | **3/3** | **3/3** | 71.0 |
| JSONL (`{"n":N,"ru":"…"}`) | 0/3 | 1/3 | 74.7 |

The 4B collapses all `N=` pairs onto a single line; gemma does not. JSONL fails on both because the
whole passage gets packed into one object with `\n` inside the value.

## Conclusions

1. **XML is not too hard for these models — it is the only format that scored 100 % in both jobs on
   both models.** The premise behind replacing it is not supported by the measurement.
2. **Properties is good exactly where the product already uses it**: one independent text unit per key
   (translation, proofread). On gemma it matches XML's structure at ~30 % fewer tokens.
3. **Properties must not replace the terms block.** It fails on multi-field records (3/6) because the
   per-entity three-line shape collapses.
4. **JSON wins for records on the 4B** (6/6, fewest tokens), and loses badly for line structure.
5. TSV and plain text are not viable for either job.

Recommendation: terms/NER stay XML (JSON is an acceptable alternative on the 4B); translation and
proofread use the properties format on gemma; keep XML as the 4B's fallback.

Caveat: six cases per format. The w4 24-case set would firm these numbers before a prompt change ships.

## Why this matters for the block reply (loop finding, same day)

The three-chapter pipeline window found the real failure: in block mode gemma closes `<translated>` but
drops `</result>` on every entry but the last, so the block parser sees 1 of 6 lines and 12-15 of 16
lines per chapter fall back to individual requests (17-21 calls instead of 3). That is the cost of a
**nested** XML block with a trailing closer: one missing tag silently degrades the whole batch.

Properties cannot fail that way. `N=translation` has no opening or closing tag, every line stands alone,
and gemma scored 3/3 on it with ~30 % fewer tokens than XML. So for the translator the argument for
properties is not "XML is too hard" — it is "properties has no closer to drop". The known remedy for the
XML block is a worked example in the prompt (measured twice: a bare rule restatement regresses, an
example fixes it), which is worth doing for the 4B's terms block but is the wrong fight for the
translator.

Practical split: **terms/NER stay XML** (6/6, and it needs the record structure); **translation and
proofread use properties** (no closer, cheapest, 100 % structure on gemma).

## Operational note

Loading these models leaves them resident in ollama (30-minute keep-alive). The vLLM coder lane needs
~14.1 GB free per card, so `docker exec ollama ollama ps` must be empty before `docker start vllm-coder`
— otherwise the lane exits 1 with a KV-shortfall error that reads like a config problem.
