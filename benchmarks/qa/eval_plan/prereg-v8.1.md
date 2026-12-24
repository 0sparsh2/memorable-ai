# Preregistration v8.1: the answer model, on the readers NIM still serves

**Status:** draft, 2026-12-24; dry run passed ([dry-run-v8.1.json](dry-run-v8.1.json)). **Probe, first attempt ([probe-v8.1.json](probe-v8.1.json)):** all four readers timed out at 600 s and Ultra returned 404. A check with a 3-word prompt then found every third-party model on NIM hanging (MiniMax, GLM, Kimi, Step, and Qwen 4, which has no arm), while NVIDIA's own Lightning and Nemotron 3.5 Super answered in under a second. v8's Kaggle session was still running then, holding up to 16 requests to Kimi and Step open on the same key. The probe's one retry waits until that session has ended. It replaces v8, which cannot run as frozen ([pilot-notes-v8.md](pilot-notes-v8.md), "The models, 2026-12-24"). A month after v8's freeze, NIM returns HTTP 404 for Ultra and HTTP 410 Gone for Mistral Large 4. No v8 answer was judged or read, so nothing seen informs this draft. The owner chose this design on 2026-12-24: the readers that answer today, Kimi K3.1 Pro, Step 5, MiniMax M3.1 Flash and GLM 5.3 Flash, compared with v7's Ultra answers. There is no step-by-step Ultra arm and no Ultra drift check. v3–v8's arms and answers are untouched.

**Why.** As in v8: with v7's prompt (P1), A7 scores 88.7 on LME-dev against the published 95.6, and most of its 17 misses need date arithmetic, counting or the latest value ([results-v7.md](results-v7.md)). Published results with an observation log like A7's point at the reader: Mastra reports 84.23% with GPT-4o answering and 94.87% with gpt-5-mini ([docs/observation_memory.md](../../../docs/observation_memory.md)). v8.1 keeps A7's contexts and P1, and changes only the answer model.

## Bars

**lesson:** We learn whether a free answer model that NIM still serves turns more of the same memory into correct answers than Ultra did, especially on LME, and at what speed. You should answer every later run, including the final held-out runs, with the reader B24 picks. If none passes, Ultra with P1 stays the reader, which needs Ultra back on NIM or a new prereg.

The metric and CIs are as in v3–v8: LLM-judge accuracy, with a 95% paired bootstrap over questions. Judges and judge prompts are v3's (Lightning). Every reader answers with thinking on (`enable_thinking=true`), as every reader has since v1.1.

The bars are v8's, over v8.1's arms:

| # | Metric | Pass bar | Direction | A miss means |
|---|---|---|---|---|
| B22 | X − U·P1 on A7's contexts, LoCoMo-dev J-strict and LME-dev J, paired, for each arm X | ≥ +2.0 pts with CI > 0 on one; no drop > 1.0 on the other | higher | X does not beat Ultra's answers. Do not adopt it |
| B23 | Guard: the share of D8 questions X correctly declines, minus U·P1's, paired | no drop > 5.0 pts | higher | X answers from memories that are not about the question. Do not adopt it |
| B24 | Choice | Among arms passing B22 and B23, the highest LME-dev J. If the CI of its paired LME difference with the runner-up includes 0, the one with the lower median answer time; a model marked "preview" (Step 5) loses ties. If none pass, U·P1 | — | — |

**Reported, no bar:**
- Per category, for each arm (temporal-reasoning, multi-session and knowledge-update above all).
- Median and p95 answer time, output tokens, and answers per minute per arm.
- J-lenient on LoCoMo for each arm (the number beside published scores).
- Refusals (`v7_report.REFUSAL`) and median response length per arm.

## Arms

All arms answer v6's A7 contexts byte for byte (as queued by v7), with v7's settings (`effort="low"` with thinking on, 8,192 output tokens, one retry without thinking on an empty reply) and a 600 s HTTP timeout, as in v8. All are judged by v3's judges.

| Arm | Reader (NIM id) | Prompt | Questions |
|---|---|---|---|
| U·P1 (baseline) | Ultra, `nvidia/nemotron-3-ultra-550b-a55b` | P1 | v7's A7·P1 and D8·P1 answers and verdicts, reused (judge check below) |
| K·P1 | Kimi K3.1 Pro, `moonshotai/kimi-k3.1-pro` | P1 | A7 347 + 150, D8 125 |
| S·P1 | Step 5, `stepfun-ai/step-5-preview` (a preview) | P1 | A7 347 + 150, D8 125 |
| MM·P1 | MiniMax M3.1 Flash, `minimaxai/minimax-m3.1-flash` | P1 | A7 347 + 150, D8 125 |
| G·P1 | GLM 5.3 Flash, `z-ai/glm-5.3-flash` | P1 | A7 347 + 150, D8 125 |
| U·P1j (judge check) | none: v7's Ultra responses, judged again | — | 40 LoCoMo-dev, 20 LME-dev |

GLM 5.3 Flash is new to the harness (`READERS["glm"]`). Kimi, Step 5 and MiniMax were v8's candidates.

**The probe (before the pilot, availability and latency only).** Each reader receives v8's probe prompt: the A7·P1 prompt for the first LME-dev question in sorted qid order, with a 600 s timeout. A reader that does not answer is probed once more. If it fails again, its arm is dropped and reported. Ultra is probed as well, to record its state; it has no arm. Probe responses are not judged, printed or read for content.

**Harness changes (in place before the pilot; none changes how an answer is produced or judged):**
- A 504 is retried like the other timeouts. In v8's run on Kaggle, a 504 ended the first chunk.
- `answer-loop` ends on a stop that another chunk cannot fix: the budget cap, or an HTTP 4xx other than 429 (a removed model returns 404 or 410). Before, it probed and started a new chunk, which would repeat the same error for the whole session.
- A queued row may carry `replay_response`. The harness then judges that response and calls no reader (the judge check).

## Baseline arm

U·P1 (Ultra, P1) is the baseline for every arm: v7's answers on the same contexts with the same prompt and judges. Its D8·P1 answers are the baseline for B23. Ultra cannot answer again (NIM returns 404), so the baseline's answers are fixed. Only its verdicts could drift, if NIM changed Lightning behind the same id.

**Judge check:** v7's Ultra responses to 40 LoCoMo-dev and 20 LME-dev A7·P1 questions (stratified by category, seed 20261224) are judged again by Lightning. If fewer than 90% of verdicts agree with v7's, all of U·P1's answers are judged again before any bar is scored, and the bars use the new verdicts.

## Decoys

- **D8** (B23), exactly as in v7 and v8: each non-preference LME-dev question with the next haystack's whole A7 context, judged with LongMemEval's abstention template.
- The judges are v3's, already checked against empty and foreign memory (D5, D6). The judge check covers drift since v7.

## Stop rules

- **Dry run (zero cost, stub reader and judge):**
  - Every queued row's context, question, date line, answer and abstention flag equal v7's A7·P1 (or D8·P1) row, byte for byte.
  - Every judge-check row carries v7's own Ultra response, and no reader row carries a replay.
  - Every reader id is in the harness's reader table and in NIM's model listing.
  - The queue counts match the table above.
- **Probe:** as above, before the pilot.
- **Pilot:** 3 answers per cell (each arm on LoCoMo, LME and D8, plus the judge check on each benchmark). Stop if any answer is empty after its retry, any response carries thinking text, or any verdict is unparsed. A reader whose pilot answers all time out is dropped and reported.
- **Full run:** the first error that is not a 429, a timeout (including a 504) or a dropped connection stops it and is reported. More than 2% unparsed judge verdicts in a cell stops it.
- **Cap:** 3 days of answering. $0 (NIM free tier).
- No prompt, context, model or judge change after the pilot starts (otherwise: prereg v8.2).

## Held-out exposure

Dev rows only: LoCoMo conv-48/49 and LME-dev 150. The reader B24 picks is fixed before any held-out run. Held-out LoCoMo conversations and the LME 350 are untouched. The held-out runs also need an observer: v6's observation logs were built with Ultra, so if Ultra stays unavailable, the observer is a separate decision, made before any held-out run.

## Blinding

As in v3. P1 carries no evaluation words. The judge sees the question, the gold answer or explanation, and the response, never the arm, prompt or reader names. Queued rows are shuffled across arms.

## Projection (to be confirmed by the pilot)

- **Answers:** 4 arms × 622 (497 A7 + 125 D8) = 2,488 reader calls, spread over four reader models with separate per-model limits, plus 60 replays with no reader call.
- **Judge calls:** about 3,950 on Lightning, which sets the pace: about 11 h at about 6 per minute, as in v8.
