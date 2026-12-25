# Preregistration v8.1: the answer model, on the readers NIM still serves

**Status:** frozen 2026-12-25 16:27 IST, when the pilot started (commit ae1a943). Any change from here is prereg v8.2. It replaces v8, which cannot run as frozen ([pilot-notes-v8.md](pilot-notes-v8.md), "The models, 2026-12-24"): a month after v8's freeze, NIM returns HTTP 404 for Ultra and HTTP 410 Gone for Mistral Large 4. No v8 answer was judged or read, so nothing seen informs this draft. v3–v8's arms and answers are untouched.

**History of the draft (all before any freeze or pilot):**
- **2026-12-24, first draft.** The owner chose the readers NIM then listed: Kimi K3.1 Pro, Step 5, MiniMax M3.1 Flash and GLM 5.3 Flash, compared with v7's Ultra answers. The dry run passed. The probe's first attempt ([probe-v8.1.json](probe-v8.1.json)) timed out at 600 s for all four, and Ultra returned 404.
- **2026-12-25, the four readers never answered.** A 3-word request ("Say OK.") still hung for each of them after v8's Kaggle session had ended: at 04:16 (the Mac asleep, so not conclusive) and at 13:07 with the Mac awake, when no response headers arrived within 150 s. Qwen 4, which has no arm, hung too, while NVIDIA's own models answered in under a second. NVIDIA's developer forum holds many reports of the same pattern since October (the model listing answers, chat completions return nothing), several from 2026-12-19 to 12-23, with no reply from NVIDIA and no confirmed fix.
- **2026-12-25, amendment.** The owner chose NVIDIA-hosted Nemotron 3.5 Super as the only reader arm. The probe ([probe-v8.1.json](probe-v8.1.json), second attempt) found Super answering in 3.7 s on the 25,152-token probe prompt; Ultra still returns 404. A structural check that read no response confirmed Super's thinking switch works: with `enable_thinking=true` its reasoning arrives in a separate field (`reasoning_content`, 205 reasoning tokens on the probe prompt) and the answer text carries no thinking tags; with it off, there are no reasoning tokens. The dry run was run again after the amendment ([dry-run-v8.1.json](dry-run-v8.1.json)).

**Why.** As in v8: with v7's prompt (P1), A7 scores 88.7 on LME-dev against the published 95.6, and most of its 17 misses need date arithmetic, counting or the latest value ([results-v7.md](results-v7.md)). Published results with an observation log like A7's point at the reader: Mastra reports 84.23% with GPT-4o answering and 94.87% with gpt-5-mini ([docs/observation_memory.md](../../../docs/observation_memory.md)). v8.1 keeps A7's contexts and P1, and changes only the answer model. With Ultra gone, it also measures what moving to the reader NIM still serves costs: every later run, the held-out runs included, needs a reader that answers.

## Bars

**lesson:** We learn whether Nemotron 3.5 Super, the strongest reader NIM still answers with on this key, turns A7's memory into correct answers as well as Ultra did, and at what speed. If it passes B22 and B23, you should answer every later run with it, the held-out runs included. If it does not, Ultra with P1 stays the best reader measured but cannot run, so the held-out reader becomes a separate decision (a new prereg), informed by the gap measured here.

The metric and CIs are as in v3–v8: LLM-judge accuracy, with a 95% paired bootstrap over questions. Judges and judge prompts are v3's (Lightning). The reader answers with thinking on (`enable_thinking=true`), as every reader has since v1.1.

The bars are v8's, over v8.1's arm:

| # | Metric | Pass bar | Direction | A miss means |
|---|---|---|---|---|
| B22 | NS·P1 − U·P1 on A7's contexts, LoCoMo-dev J-strict and LME-dev J, paired | ≥ +2.0 pts with CI > 0 on one; no drop > 1.0 on the other | higher | Super does not beat Ultra's answers. Do not adopt it as an improvement |
| B23 | Guard: the share of D8 questions NS·P1 correctly declines, minus U·P1's, paired | no drop > 5.0 pts | higher | Super answers from memories that are not about the question. Do not adopt it |
| B24 | Choice | NS·P1 if it passes B22 and B23; otherwise U·P1 (which cannot run; see the lesson) | — | — |

**Reported, no bar:**
- NS·P1 − U·P1 on each benchmark with its CI, whatever B22 says: the cost, or gain, of the reader NIM still serves.
- Per category (temporal-reasoning, multi-session and knowledge-update above all).
- Median and p95 answer time, output and reasoning tokens, and answers per minute.
- J-lenient on LoCoMo (the number beside published scores).
- Refusals (`v7_report.REFUSAL`) and median response length.

## Arms

The reader arm answers v6's A7 contexts byte for byte (as queued by v7), with v7's settings (`effort="low"` with thinking on, 8,192 output tokens, one retry without thinking on an empty reply) and a 600 s HTTP timeout, as in v8. All arms are judged by v3's judges.

| Arm | Reader (NIM id) | Prompt | Questions |
|---|---|---|---|
| U·P1 (baseline) | Ultra, `nvidia/nemotron-3-ultra-550b-a55b` | P1 | v7's A7·P1 and D8·P1 answers and verdicts, reused (judge check below) |
| NS·P1 | Nemotron 3.5 Super, `nvidia/nemotron-3.5-super-vl-120b-a12b` (served as `nemotron-3.5-super-120b-a12b`) | P1 | A7 347 + 150, D8 125 |
| U·P1j (judge check) | none: v7's Ultra responses, judged again | — | 40 LoCoMo-dev, 20 LME-dev |

Dropped before the pilot (owner, 2026-12-25), because they never answered: Kimi K3.1 Pro, Step 5, MiniMax M3.1 Flash and GLM 5.3 Flash. Their entries stay in the harness's reader table.

**The probe** (availability and latency only, done; see the history above): v8's probe prompt, the A7·P1 prompt for the first LME-dev question in sorted qid order, with a 600 s timeout. Probe responses are not judged, printed or read for content.

**Harness changes (in place before the pilot; none changes how an answer is produced or judged):**
- `READERS["super"]` and `READERS["glm"]` are new.
- A 504 is retried like the other timeouts. In v8's run on Kaggle, a 504 ended the first chunk.
- `answer-loop` ends on a stop that another chunk cannot fix: the budget cap, or an HTTP 4xx other than 429 (a removed model returns 404 or 410). Before, it probed and started a new chunk, which would repeat the same error for the whole session.
- A queued row may carry `replay_response`. The harness then judges that response and calls no reader (the judge check).

## Baseline arm

U·P1 (Ultra, P1) is the baseline: v7's answers on the same contexts with the same prompt and judges. Its D8·P1 answers are the baseline for B23. Ultra cannot answer again (NIM returns 404), so the baseline's answers are fixed. Only its verdicts could drift, if NIM changed Lightning behind the same id.

**Judge check:** v7's Ultra responses to 40 LoCoMo-dev and 20 LME-dev A7·P1 questions (stratified by category, seed 20261224) are judged again by Lightning. If fewer than 90% of verdicts agree with v7's, all of U·P1's answers are judged again before any bar is scored, and the bars use the new verdicts.

## Decoys

- **D8** (B23), exactly as in v7 and v8: each non-preference LME-dev question with the next haystack's whole A7 context, judged with LongMemEval's abstention template.
- The judges are v3's, already checked against empty and foreign memory (D5, D6). The judge check covers drift since v7.

## Stop rules

- **Dry run (zero cost, stub reader and judge):**
  - Every queued row's context, question, date line, answer and abstention flag equal v7's A7·P1 (or D8·P1) row, byte for byte.
  - Every judge-check row carries v7's own Ultra response, and no reader row carries a replay.
  - The reader id is in the harness's reader table and in NIM's model listing.
  - The queue counts match the table above.
- **Pilot:** 3 answers per cell (NS·P1 on LoCoMo, LME and D8, plus the judge check on each benchmark: 15 rows). Stop if any answer is empty after its retry, any response carries thinking text, or any verdict is unparsed. If all of Super's pilot answers time out, v8.1 stops and is reported.
- **Full run:** the first error that is not a 429, a timeout (including a 504) or a dropped connection stops it and is reported. More than 2% unparsed judge verdicts in a cell stops it.
- **Cap:** 1 day of answering. $0 (NIM free tier).
- No prompt, context, model or judge change after the pilot starts (otherwise: prereg v8.2).

## Held-out exposure

Dev rows only: LoCoMo conv-48/49 and LME-dev 150. The reader B24 picks is fixed before any held-out run. Held-out LoCoMo conversations and the LME 350 are untouched. The held-out runs also need an observer: v6's observation logs were built with Ultra, so with Ultra unavailable, the observer is a separate decision, made before any held-out run.

## Blinding

As in v3. P1 carries no evaluation words. The judge sees the question, the gold answer or explanation, and the response, never the arm, prompt or reader names. Queued rows are shuffled across arms.

## Projection (to be confirmed by the pilot)

- **Answers:** 622 reader calls (497 A7 + 125 D8) on Super, plus 60 replays with no reader call. About 1.7 h at about 6 per minute.
- **Judge calls:** about 1,070 on Lightning (LoCoMo rows are judged strict and lenient), about 3 h at about 6 per minute. Reader and judge have separate per-model limits, so the run takes about 3 h.
