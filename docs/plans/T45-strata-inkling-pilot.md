# T45 — inkling: pilot Strata (SQ-15 + DFlash2) against the 57 tok/s EXL3 lane

## Keywords

Keywords: docs/model-roles.md, strata, inkling-2-mini, speculative-decoding, tok-s, pi-agent

## Goal

The operator forwarded `incoai/Inkling-2-Mini-DFlash2` (2026-11-30, materials page
`loop/2026-11-30-inkling-dflash2-draft.md`) and asked whether it can speed pi up. It cannot be
attached to the served EXL3 lane, but the same drafter ships for the **Strata** engine, whose quant
card measures on an RTX 5060 Ti 16 GB, 1 user: **prose 82.9 / 83.8, json 159.3 / 83.8,
code 241.5 / 83.9 tok/s** with / without the drafter — i.e. Strata's no-draft baseline is already
above our 57 tok/s EXL3 lane. This task measures Strata on *our* box and returns a go/no-go on
replacing (or adding) it as the inkling lane.

Not started on 2026-11-30 because the box was busy: the `qwen-coder` lane holds both 4060 Ti cards
(12.4 + 12.9 GB RSS, llama-server) and it is pi's current default provider.

## Time

Planned: 3h
Estimated: -

## Steps

- [x] Window check, then free the cards: `docker stop qwen-coder`; `nvidia-smi` shows both cards
      under ~300 MiB; `df -h /home` shows >= 20 GB free (14.35 GB pack + installer). Record the
      coder lane's container id and its `docker inspect` command line so it can be restored verbatim.
- [x] Install Strata pinned: `curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh | sh`
      and `strata --version` — expect app 0.2.23 / strata-inkling 0.1.71 (2026-11-28). If the
      installer refuses sm_89 or needs a CUDA toolkit the box lacks, stop here and record the exact
      error: that is a no-go, not a workaround target.
- [x] Fetch the pack `strata-engine/Inkling-2-Mini-Strata` → `Inkling-2-Mini-SQ-15.strata`
      (14.35 GB, 16 GiB-card pack: 96.68 % same-next-word, WikiText-2 6.177). SQ-20 (19.35 GB) is
      the second arm only if SQ-15 fits a single card and the disk still has room — it needs 24 GiB
      and would have to split across both cards.
- [x] Serve it on `127.0.0.1:5014` (never on 5012/5013) with `temperature 1.0`, a fixed
      `max_tokens`, reasoning at its default, and Strata's own log/timings endpoint recorded.
- [x] Baseline arm (no DFlash2): pi's three-task suite — bug fix, write a unittest file, rename
      across three files — plus one 200-token codegen prompt and one prose prompt, 3 reps each,
      warm. Record decode tok/s (server timings, not wall clock), p50 and worst, and the three
      task artifacts. Reference row to beat: **57 tok/s** (TabbyAPI/exl3 3.10 bpw, GPU0).
- [x] Drafter arm: drop `dflash2.safetensors` (551 600 700 B, SHA-256
      `cf7dbb08560dfd99544af0cdbab2915406fc571f516b19aff0fe113b9458d387`) into the pack's folder,
      restart, and re-run the same prompts. Record acceptance (`draft_n` / accepted, mean accepted
      length) — an arm under ~60 % acceptance cannot pay for the verify pass.
- [x] **Flag arm A — stock Strata env flags** (source: `loop/2026-12-09-habr-strata-seppia-speed.md`,
      Habr 1117050). Each flag is its own arm on the same prompts, 3 reps warm, one flag at a time,
      then the surviving stack re-measured: `STRATA_FUSE_CONVAB=1` (+4.4 % upstream), 
      `STRATA_ROUTE_TAIL_SKIP=5` (+5.1 %), `STRATA_GDN_TC_ANY_SMS=1` (+2.8 % prefill),
      `STRATA_POOL_SPIN_US=200` (CPU per token, not tok/s), and the no-RoPE-table build option
      only if the install exposes it. Record decode p50/worst **and** prefill p50 per arm.
      Adoption rule: a flag needs >= 5 % decode on two independent 3-rep rounds, or >= 10 %
      prefill with no decode regression; anything under 2 % twice is noise and is dropped.
- [x] **Flag arm B — `dzubakin/strata-scoria` fork, only if arm A shows headroom.** Build from
      source at the pinned commit, run with **no** fork flags first and require parity with stock
      (the fork claims upstream behaviour with flags off). Then `--float-extras` is *out of scope*:
      it exists to keep a pack that does not fit VRAM/RAM, and SQ-15 fits one card — the author's
      own numbers show ~1.0x when the pack fits. If the fork does not list Inkling-2-Mini support,
      record "unsupported" and stop; do not port kernels.
- [x] Tool-calling probe through the OpenAI surface: one request that must return
      `finish_reason=tool_calls` with the expected function name; no pass, no adoption.
- [x] Restore the box: `docker start qwen-coder`, then prove :5013 answers a real completion and
      `nvidia-smi` shows both cards back at ~12.4 / 12.9 GB. A dead coder lane is a failed task,
      whatever the Strata numbers.

## Done when

- A table in `docs/model-roles.md` + an episodic ai-memory page with, per arm: pack, ctx,
  decode tok/s p50/worst, acceptance, and the three task artifact checks — and one explicit
  verdict line. The flag arm's rows carry the flag name and its delta, not just a stack total.
- Adoption gate, all three: **>= 71 tok/s** on pi's suite (25 % over the 57 tok/s EXL3 lane),
  tool calls intact, and the three artifacts verified by hand on both lanes.
- If the gate fails or the installer will not run on sm_89: the page says so with the measured
  numbers and the exact blocker, the coder lane is running again, and this row closes as `Done`
  (a measured no-go is a result, not a blocker).

## Notes

- Both lanes cannot coexist: 18.5 GB coder target + KV across two 16 GB cards leaves no room for a
  14.35 GB pack. This is a maintenance-window task, not something to run beside pi.
- Strata is MIT; the pack is Apache-2.0 weights repacked. The DFlash2 mix is a modified copy of
  Inco AI / z-lab weights (Apache-2.0, NOTICE) — record it as third-party in `docs/model-roles.md`
  beside the coder lane's drafter.
- The 2026-11-30 journal page already carries the vendor numbers and the reason this is not a
  TabbyAPI drop-in; do not re-derive them, link to it.
- The flag list and its per-flag deltas are from Habr 1117050 (fork `dzubakin/strata-scoria`),
  read and corrected in `loop/2026-12-09-habr-strata-seppia-speed.md`. Those deltas were measured
  on an RX 7800 XT and an RTX 5060 — same silicon class, not our card; treat them as hypotheses,
  never as expected values. `--float-extras` is a memory-saving feature for packs that do not fit,
  not a speed flag; SQ-15 fits, so it stays out of this pilot.

## Result (2026-12-09) — measured, not adopted

Ran in the 08:46-10:00 window (local): vLLM coder lane stopped, both cards at 34 / 2 MiB, restored
afterwards (`:5013` answers a real completion, cards back at 13.7 GB each). Strata **0.2.29**
(terminal 0.1.78), pack `Inkling-2-Mini-SQ-15.strata` 14.35 GB, DFlash2 forced with `--draft on`.

| arm | bugfix | unittest | rename | codegen | prose |
| --- | --- | --- | --- | --- | --- |
| split 2 cards, no draft | 177 | 90 | 123 | 82 | 54 |
| one card, no draft | 188 | 94 | 129 | 87 | 57 |
| one card + DFlash2, 3 reps | 606 | 283 | 443 | 265 | 76 |
| four `STRATA_*` flags | all within 0.3 % of the split no-draft row | | | | |

- **Gate:** the suite median is 283 tok/s and prose 76, so the >= 71 tok/s row passes against the
  57 tok/s EXL3 reference — but that reference lane was replaced by vLLM (421 / 351 / 92,
  `docs/lane.md`), and Strata is slower than vLLM on code and prose. **No adoption.**
- **Drafter:** DFlash2 does not run on a CUDA layer split; forcing it on one card is where the 3-4x
  on code comes from. The auto-tuner called it 1.01x and disabled it — a false negative on this
  card (forced-on measured 606 tok/s on bugfix).
- **Flag arm B** was not built: arm A (four upstream flags) moved nothing on Inkling, which is the
  plan's own gate for spending a build.
- Tool call passed; bugfix and rename artifacts verified by hand; fresh uncached prose ran 55.9
  tok/s end-to-end.
- Numbers and the three findings are in `docs/model-roles.md` ("Measured: the Strata / Inkling
  pilot"); the journal page is `loop/2026-12-09-strata-inkling-pilot-run.md`.
