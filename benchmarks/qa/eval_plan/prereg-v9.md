# Preregistration v9: a prompt for the reader NIM still serves

**Status:** frozen 2026-12-26 11:12 IST, when the pilot started (commit 25b6f9c); dry run passed ([dry-run-v9.json](dry-run-v9.json)). Any change from here is prereg v9.1.

**Why.** v8.1 ([results-v8.1.md](results-v8.1.md)) found Nemotron 3.5 Super, the strongest reader NIM still answers with on this key, 3.5 points below Ultra on LoCoMo-dev J-strict and 4.0 below on LME-dev J, with v7's prompt P1 (chosen with Ultra). After v8.1 was final, Super's dev misses were read beside Ultra's answers to the same questions:

- **LME preference (Super 13 of 25, Ultra 20 of 25).** Of Super's 12 misses, 5 say "I don't know" or give generic tips although the memories hold related details (a planned dresser and a mid-century style for a bedroom question; a power bank for a battery question). P1 tells the reader to say "I don't know" for facts, and Super applies it to advice requests whose answer is only indirectly in memory. 3 more name the right memory in one short sentence without building on it, and the judge says no. Ultra's answers to the same questions are 4 to 10 times longer.
- **LoCoMo multi-hop (Super 40 of 58, Ultra 49 of 58).** Super loses 11 and wins 2. 10 of the 11 are list questions ("What hobbies does Evan pursue?") that the lenient judge accepts and the strict one rejects: Super's short lists miss items or evidence that Ultra's longer, structured answers carry. LongMemEval's template, used as J-strict, says yes when a response "contains all the intermediate steps" and no when it holds "only a subset of the information required".

v9 tests two prompts on Super:
- **P1s**, LongMemEval's own step-by-step reader instruction (`run_generation.py`, CoT option), added to P1's two rules. It was preregistered in v8 and never run. It was written before these misses were read.
- **P3**, a revision of P1 written from these misses: lists name every item the memories support, and advice never says "I don't know".

Contexts, reader and judges stay as in v8.1. Only the prompt changes.

## Bars

**lesson:** We learn whether a prompt fitted to Nemotron 3.5 Super, or LongMemEval's own step-by-step reader instruction, wins back the points Super loses on advice and list questions without inventing answers when memory has none. You should answer every later run, the held-out runs included, with the prompt B27 picks.

The metric and CIs are as in v3–v8.1: LLM-judge accuracy, with a 95% paired bootstrap over questions. Judges and judge prompts are v3's (Lightning). Super answers with thinking on (`enable_thinking=true`).

| # | Metric | Pass bar | Direction | A miss means |
|---|---|---|---|---|
| B25 | NS·P − NS·P1 on A7's contexts, LoCoMo-dev J-strict and LME-dev J, paired, for P in {P1s, P3} | ≥ +2.0 pts with CI > 0 on one; no drop > 1.0 on the other | higher | This prompt does not pay off on Super. Keep P1 |
| B26 | Guard: the share of D8 questions NS·P correctly declines, minus NS·P1's, paired | no drop > 5.0 pts | higher | This prompt makes Super answer from memories that are not about the question. Do not adopt it |
| B27 | Choice | Among prompts passing B25 and B26, the higher LME-dev J. If the CI of their paired LME difference includes 0, P1s (it was not written from these dev rows). If none pass, P1 | — | — |

**Reported, no bar:**
- Per category for each prompt (LME preference and LoCoMo multi-hop above all).
- J-lenient on LoCoMo (the number beside published scores).
- Median and p95 answer time, and median response length: step-by-step answers are longer and slower, and speed counts toward the choice made after this prereg.
- Refusals (`v7_report.REFUSAL`).

## Arms

All arms answer v6's A7 contexts byte for byte (as queued by v7, and answered in v8.1), with v8.1's settings: Nemotron 3.5 Super (`nvidia/nemotron-3.5-super-vl-120b-a12b`), `effort="low"` with thinking on, 8,192 output tokens, one retry without thinking on an empty reply, a 600 s HTTP timeout. All are judged by v3's judges.

| Arm | Prompt | Contexts | Questions |
|---|---|---|---|
| NS·P1 (baseline) | P1 | A7 | v8.1's answers and verdicts, reused (drift check below) |
| NS·P1s | P1s, step by step | A7 | LoCoMo-dev 347, LME-dev 150 |
| NS·P3 | P3, fitted to Super | A7 | LoCoMo-dev 347, LME-dev 150 |
| D8·P1s, D8·P3 | each prompt | D8 (guard) | LME-dev 125 (preference excluded) |
| NS·P1r (drift) | P1 | A7 | 40 LoCoMo-dev, 20 LME-dev, answered again |

**P1s instruction** (unchanged from v8): "Answer the question using these memories. Work out relative dates ("yesterday", "last week") from the date of the memory they appear in. Answer step by step: first extract all the relevant information from the memories, and then reason over it to get the answer. End with your answer: if the question asks about facts or events, a short phrase or sentence, or that you don't know if the memories do not contain it; if it asks for advice, suggestions or an opinion, a helpful answer that draws on what the memories say about the user: their preferences, past experiences, plans and circumstances."

**P3 instruction:** "Answer the question using these memories. Work out relative dates ("yesterday", "last week") from the date of the memory they appear in. If the question asks about facts or events, answer in a sentence or two; when several memories bear on it, such as a question about someone's hobbies, places or experiences, name every item they support. If the memories do not contain the answer, say that you don't know. If it asks for advice, suggestions or an opinion, do not say that you don't know: give a helpful answer built on what the memories say about the user (their preferences, past experiences, purchases, plans and circumstances), and say how each suggestion connects to those details."

Both carry no evaluation words. **Harness change:** `A7p3` joins `LENIENT_ARMS`, so LoCoMo's P3 rows get the lenient judge like every other A7 arm. Nothing else changes.

## Baseline arm

NS·P1 (Super, P1) is the baseline: v8.1's answers, from 2026-12-25, on the same contexts with the same reader and judges. Its D8·P1 answers are the baseline for B26.

**Drift check:** 40 LoCoMo-dev and 20 LME-dev A7·P1 questions (stratified by category, seed 20261226) are answered again by Super with P1. If fewer than 90% of verdicts agree with v8.1's on either benchmark, NS·P1 is answered again in full before any bar is scored, and the bars use the new answers. v8.1's judge check (60 of 60) already showed the judge stable since v7. This check measures Super's own run-to-run variation.

## Decoys

- **D8** (B26), exactly as in v7–v8.1: each non-preference LME-dev question with the next haystack's whole A7 context, judged with LongMemEval's abstention template. P3 drops "I don't know" only for advice requests, and D8 has no preference questions, so D8 tests the part of P3 that keeps it.
- The judges are v3's, already checked against empty and foreign memory (D5, D6).
- **What D8 cannot catch:** an advice answer built on invented details. The rubric-based preference judge rewards answers that use the user's real details, and the per-category table shows any change in preference refusals. A gain on preference with no gain elsewhere is reported as such.

## Stop rules

- **Dry run (zero cost, stub reader and judge):**
  - Every queued row's context, question, date line, answer and abstention flag equal v7's A7·P1 (or D8·P1) row, byte for byte (`v8_build.checks`).
  - Every row's prompt is in the harness's prompt table, and no row carries a replay.
  - The queue counts match the table above.
  - The stub pipeline answers every row and `v9_report` scores B25, B26, B27 and the drift check.
- **Pilot:** 3 answers per cell (A7·P1s and A7·P3 on both benchmarks, D8·P1s, D8·P3, and the drift check on both: 24 answers). Stop if any answer is empty after its retry, any response carries thinking text, or any verdict is unparsed.
- **Full run:** the first error that is not a 429, a timeout (including a 504) or a dropped connection stops it and is reported. More than 2% unparsed judge verdicts in a cell stops it.
- **Cap:** 1 day of answering. $0 (NIM free tier).
- No prompt, context, model or judge change after the pilot starts (otherwise: prereg v9.1).

## Held-out exposure

Dev rows only: LoCoMo conv-48/49 and LME-dev 150, the same rows tuned on since v5. P3 is written from these dev rows, so its dev gain is optimistic. That is why P1s wins ties, and why the held-out runs, not this one, measure the chosen prompt. Held-out LoCoMo conversations and the LME 350 are untouched. The held-out runs also need an observer: v6's observation logs were built with Ultra, which NIM no longer serves, so the observer is a separate decision, made before any held-out run.

## Blinding

As in v3. Neither prompt carries evaluation words. The judge sees the question, the gold answer or rubric, and the response, never the arm, prompt or reader names. Queued rows are shuffled across arms.

## Projection (to be confirmed by the pilot)

- **Answers:** 2 × 622 (497 A7 + 125 D8) + 60 drift = 1,304 reader calls on Super, about 3.6 h at about 6 per minute.
- **Judge calls:** about 2,040 on Lightning (LoCoMo rows are judged strict and lenient), about 5.4 h at about 6.3 per minute. Reader and judge have separate per-model limits, so the run takes about 5.5 h.
