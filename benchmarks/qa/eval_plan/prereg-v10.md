# Preregistration v10: Nemotron 3.5 Super as observer, then LoCoMo's held-out run

**Status:** frozen 2026-12-27 00:48 IST, at the pilot's start (draft commit afbcb98). Any change to bars, arms, decoys, stop rules, prompt, observer, judges or the extraction rule from here is prereg v10.1. P★ = **P1s**, v9's B27 choice (`results-v9.md`, commit 1d254c0).

**Why.** Every dev number since v6 uses observation logs that Nemotron 3 Ultra built. NIM no longer serves Ultra (HTTP 404 since 2026-12-24), so no held-out run can use v6's setup: the logs for held-out conversations have to come from another observer. Nemotron 3.5 Super is the strongest model NIM still answers with on this key (v8.1), and v9 picked the prompt it answers with. v10 measures what a Super-built log costs on LoCoMo-dev, and, if the cost is small, runs LoCoMo's held-out conversations once with the frozen setup.

LoCoMo goes first because it is cheap and within reach:
- Observing LoCoMo is small: v6's observer made 46 and 48 calls for the two dev conversations (9 and 14 min). The 8 held-out conversations need about 400 calls.
- With Super reading Ultra's logs, LoCoMo-dev scores 95.4 J-lenient with P1 (v8.1), against the 93.6 Agent Zero Memory reports (self-reported, other answer model).
- LongMemEval is not in v10. Its held-out run needs the observer over 350 haystacks (about 88 h awake at v6's rate), and Super·P1s scores 91.3 on LME-dev (v9) against the published 95.6. That is a separate decision.

## Final-answer judging (new in v10)

P1s reasons step by step before answering: v9's LoCoMo-dev responses have a median of 562 characters against P1's 58. Mem0's lenient judge (the one published LoCoMo numbers use) credits a response that "touches on" the gold answer, so reasoning that mentions the gold answer on the way to a different conclusion is credited. v9 showed the inflation: Super·P1s on A7 scored 99.4 J-lenient but 88.5 J-strict, and 38 of 347 responses were lenient-yes, strict-no. Published LoCoMo systems answer in a short phrase, which is what Mem0's judge was written for.

So every J-lenient number in a bar is judged on the **final answer** alone:
- **Rule** (`v10_build.final_answer`): the text after the last line-initial "Answer:" marker (also "Final answer:", any bold or heading marks around it), else the last paragraph; bold and italic marks stripped. Fixed before any v10 answer exists.
- **Audit (dev, v9's P1s answers):** 40 of 40 sampled extractions hold the response's conclusion. 249 of 347 LoCoMo responses (72%) carry a marker; the rest end with the answer as their last paragraph. Extracted answers have a median of 86 characters.
- **How:** after an arm's answers are in, `v10_build finals` adds a replay row `<arm>f` per answered question whose response is the extracted final answer. The harness judges it with Mem0's lenient judge only (`e2e_qa.LENIENT_ONLY_ARMS`): no reader call, the same judge, prompt and model as every other J-lenient number.
- Whole-response J-lenient stays in the report beside it, no bar.

## Bars

**lesson:** We learn whether memory logs built by Nemotron 3.5 Super keep LoCoMo-dev at the level Ultra's logs reached, and then what the frozen setup scores on all of LoCoMo. You should use Super as observer for every later run if B28–B31 pass, and quote the stage 2 number, full set and held-out side by side, as Memorable's LoCoMo result.

The metric and CIs are as in v3–v9: LLM-judge accuracy with a 95% paired bootstrap over questions. Judges and judge prompts are v3's (Lightning): J-lenient is Mem0's judge; J-strict is LongMemEval's template.

**Stage 1 (dev; decides whether stage 2 runs):**

| # | Metric | Pass bar | Direction | A miss means |
|---|---|---|---|---|
| B28 | NS·P1s on A7s (Super's log) − NS·P1s on A7 (Ultra's log), LoCoMo-dev J-strict, paired | no drop > 2.0 pts | higher | Super's logs lose too much. No stage 2; the observer is reopened |
| B29 | NS·P1s on A7s, LoCoMo-dev, final-answer J-lenient | ≥ 95.0 | higher | Too little margin over 93.6 for the held-out run to beat it after dev-tuning optimism. No stage 2 |
| B30 | Observer health over the 2 dev logs | 0 responses with thinking text; ≤ 1% unparseable; no empty log; 0.5–2× Ultra's 94 calls | — | The observer is misconfigured. Fix and rebuild before any answer counts |
| B31 | Decoy: NS·P1s on A7s − on D7s, LoCoMo-dev J-strict, paired | ≥ +5.0 pts with CI > 0 | higher | The log does not carry its own conversation's facts. No stage 2 |

B28 and B31 use J-strict because the whole-response lenient score is near its ceiling with P1s (99.4 in v9) and would hide a loss.

**Stage 2 (held-out; runs once, after B28–B31 pass and the owner approves):**

| # | Metric | Pass bar | Direction | A miss means |
|---|---|---|---|---|
| B32 | NS·P1s on A7s, all 10 conversations (1,540 questions), final-answer J-lenient | > 93.6 | higher | Memorable does not beat the published LoCoMo best with this setup |

B32's result is quoted with its CI and the 8-conversation held-out score (1,193 questions) beside it, as v5 fixed. It is a **pass** if the CI's lower bound is above 93.6, **on par** if only the point estimate is, and a **miss** otherwise.

**Reported, no bar:** per category for every arm; J-strict and whole-response J-lenient beside final-answer J-lenient; observer calls, tokens and wall time per conversation; median and p95 answer time and response length; refusals (`v7_report.refuses`).

## Arms

Reader for every arm: Nemotron 3.5 Super, as in v8.1 and v9 (`effort="low"`, thinking on, 8,192 output tokens, one retry without thinking on an empty reply, 600 s HTTP timeout). Prompt for every arm: **P1s**, LongMemEval's step-by-step reader prompt as run in v9.

| Arm | Contexts | Questions | Stage |
|---|---|---|---|
| NS·P1s on A7 (baseline) | v6's A7: A3g excerpts + Ultra's log | v9's answers (`runs/v9ans`, A7p1s@super), reused | 1 |
| NS·P1s on A7s | A3g excerpts, byte for byte as v6's, + Super's log of the same conversation (30k tokens, as A7) | LoCoMo-dev 347 | 1 |
| NS·P1s on D7s (decoy) | A3g excerpts + Super's log of the *other* dev conversation | LoCoMo-dev 347 | 1 |
| NS·P1s r (drift) | v6's A7 | 40 LoCoMo-dev, answered again | 1 |
| Finals of A7 and A7s | the two arms' extracted final answers | 347 each, lenient judge only | 1 |
| NS·P1s on A7s, held-out | A3g excerpts (built with v6's code and settings) + Super's log | 8 held-out conversations, 1,193, plus their finals | 2 |

Stage 2's full-set score uses stage 1's 347 dev answers and the 1,193 held-out answers: the same frozen setup throughout.

**Observer:** `E2E_QA_OBSERVE_MODEL=nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b`, everything else as v6's observer (one call per closed episode, observations only, extractive episode and session summaries, speaker A named as the user). Thinking off, as Ultra's memory jobs ran: **library change**, Super joins `THINKING_BY_DEFAULT` in `memorable_ai/integrations/nvidia_nim.py`, so memory jobs send `enable_thinking=false`. The readers call NIM directly with thinking on, as since v5, and are not affected.

**Not rerun:** the full-context arm A0. v5 measured it at 98.3 J-lenient on LoCoMo-dev with Ultra: LoCoMo's conversations fit in a reader's context, so full context stays stronger there. Results say so beside B32.

## Baseline arm

NS·P1s on A7: the same reader and prompt on Ultra's logs, from v9 (2026-12-27). It is the only arm that isolates the observer.

**Drift check:** 40 LoCoMo-dev A7 questions (stratified by category, seed 20261227) are answered again by Super with P1s. If fewer than 90% of J-strict verdicts agree with the reused answers, the baseline is answered again in full before B28 is scored.

## Decoys

- **D7s** (B31): each LoCoMo-dev question with the other dev conversation's Super log beside its own A3g excerpts, as v6's D7. In v6, A7 − D7 was +11.5 J-strict: the log's facts, not its length or style, carried the gain.
- The judges are v3's, already checked against empty and foreign memory (D5, D6).
- **What the decoys cannot catch:** an observer that writes plausible but wrong observations still gives a gain where those observations happen to match the gold answers. B28 against Ultra's logs on the same questions bounds this.

## Stop rules

- **Probe (before the dry run): done 2026-12-27, pass.** Super as observer through the library on 3 sessions of conv-48 (18, 32 and 15 turns): every reply parsed as JSON (13, 15 and 10 observations), none carried thinking text or reasoning content, `enable_thinking=false` was sent, 7.4–13.1 s per call.
- **Dry run (zero cost): done 2026-12-27, pass** (`dry-run-v10.json`). Today's code rebuilds v6's A3g excerpts byte for byte for 347 of 347 dev questions; the queue built from v6's A7/D7 rows (stand-ins for Super's) matches the arm table; stub answers, finals and stub verdicts fill every cell; `v10_report` scores B28–B31 and the drift check and gates stage 2.
- **Pilot:** the observer builds both dev logs (about 94 calls, about 25 min; calls, tokens, parse rate and time recorded; the full run reuses them, and D7s needs both), then 3 answers per cell (A7s, D7s, drift: 9 answers), then the finals of the 3 A7s answers and the baseline's 3 (6 lenient-only verdicts). Stop if any observation is unparseable or carries thinking text, any answer is empty after its retry, or any verdict is unparsed.
- **Full run, both stages:** the first error that is not a 429, a timeout (including a 504) or a dropped connection stops it and is reported. More than 2% unparsed judge verdicts in a cell stops it.
- **Stage gate:** stage 2 starts only after stage 1's bars are scored, written up, and the owner approves the held-out run.
- **Cap:** 1 day of compute per stage. $0 (NIM free tier).
- No prompt, observer, context, model, judge or extraction-rule change after the pilot starts (otherwise: prereg v10.1).

## Held-out exposure

- **Stage 1:** dev rows only, LoCoMo conv-48/49, used since v5. The 8 held-out conversations are not read.
- **Stage 2 is the held-out run.** The 8 conversations (1,193 questions) are held out from answer-level choices since v5. Disclosed as in v5: retrieval settings were tuned on all 10 conversations in v3, and v3's interim aggregates over all 10 were seen. No choice since v5 (reader, context, observer, prompt, extraction rule) used them. P1s was chosen on dev rows and the extraction rule was audited on dev rows, so stage 1 is optimistic and stage 2 is the honest number.
- LongMemEval's 350 held-out haystacks stay untouched.

## Blinding

As in v3. No prompt or observer instruction carries evaluation words. The judge sees the question, the gold answer and the response (or the extracted final answer), never the arm, prompt, observer or reader names. Queued rows are shuffled across arms.

## Projection (to be confirmed by the pilot)

The pace is set by NIM's limit of about 6 requests a minute per model; the reader (Super) and judge (Lightning) run in parallel, so the judge's call count sets the wall time.

- **Stage 1:** about 94 observer calls (two dev logs, about 25 min). 734 reader calls (347 A7s + 347 D7s + 40 drift). About 1,120 judge calls in the answer pass (A7s and drift strict and lenient, D7s strict), about 3.1 h, then 694 lenient-only calls for the finals (A7s and baseline), about 1.9 h. About 5.5 h in all.
- **Stage 2:** A3g contexts for the 8 held-out conversations (local, no LLM). About 400 observer calls (about 1.5–2 h). 1,193 reader calls and about 2,390 judge calls (about 6.6 h), then 1,193 finals (about 3.3 h). About 12 h in all.
