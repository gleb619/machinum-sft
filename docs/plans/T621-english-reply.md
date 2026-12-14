# T621 — one held-out reply came back in English, and no gate is green on why

## Keywords

Keywords: translate, non-translation, source-language reply, book2-c7-1, cyrillic-share,
second_line_content, heldout-50, arm comparison

## Time

Planned: 1h

## Goal

Explain the single `heldout-50` case whose reply is the source language rather than a
translation, and decide whether it is a decoding artifact to retry, a prompt-side defect, or an
arm property. Fix the class, not the case.

## Evidence (measured 2026-12-14 15:55, offline)

The T618 prover left exactly one content failure in the w10 arm after every merge was repaired:

```
book2-c7-1  lines 2  cyrillic share 0.03 / 0.00  -> the whole reply is English
w11-heldout50, same case, same prompt:  0.97 / 0.99  -> translated
```

One case of fifty in one arm; zero in the other; both arms were asked the same prompt at
temperature 0 with `think: false`. The record carries `expected_lines 2` and a 680-character
two-paragraph English source, so the shape is an ordinary translate case, not an outlier length.

## Hypotheses, in test order

1. **Sampling noise on a MoE at temperature 0.** Replay the one case 10 times per arm on the same
   engine; a language failure that appears in some draws and not others is decoding variance and
   the product answer is a retry on a detected non-target-script reply.
2. **Prompt-side: the source is long enough that the model treats it as a passage to quote.** Compare
   the case's prompt length and paragraph count against the corpus distribution; if it sits in the
   top decile, a length-triggered quote is plausible and the lever is the prompt, not the weights.
3. **Arm property: the added translate weight prevents it.** If 10 of 10 replays are English on w10
   and 10 of 10 Russian on w11, the failure belongs to the arm and the corpus, and T615's
   "translate weight is not the lever" holds for parity only — language would be a second axis.

## Steps

1. Offline, no GPU: histogram the 50 prompts by character length and paragraph count, and the reply
   Cyrillic share per case, for both arms. Confirm one low-share case and where its prompt sits.
2. One GPU window: 10 replays of `book2-c7-1` per arm through ollama, temperature 0, `think: false`,
   the same product render (`out/agent-reports/C-prompt/current-render.txt`). Record each reply's
   Cyrillic share and whether the source language appears at all.
3. Only if the reply is stable per arm: file the arm difference in `docs/model-tags.md` and add the
   retry trigger (`second_line_content` already fails on Cyrillic share < 0.5, so the product rule is
   a one-shot re-ask, which the pipeline's retry path already has) as a row for the pipeline repo.

## Done when

- Reported: the low-share histogram over both arms, the replay table (arm x 10 draws, Cyrillic share
  each), and the prompt-length position of the one case.
- A named decision: retry-on-detection, prompt change, or arm property — with the number behind it.

## Stopping number

Refuted as "decoding noise" if 10 of 10 replays return the source language on an arm; refuted as an
"arm property" if both arms produce at least one foreign-language draw in 10.

## Rules

No training. One GPU window at most; the coder lane is stopped and restored with a real completion
plus per-card RSS. Every request `think: false`. The experiment run does not commit; the loop gates
and commits.
