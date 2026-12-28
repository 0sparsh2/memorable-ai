# Results, prereg v10 (Nemotron 3.5 Super as observer; LoCoMo held-out run)

**Status:** stage 1 final, 2026-12-28. B28 missed, so under the preregistration stage 2 (the held-out run) does not run.

**Takeaways**

1. **Super's logs carry their own conversation's facts, and on the published metric they lose nothing.** B31 passes: the log of the same conversation beats the other conversation's log by +10.7 J-strict (CI +6.0…+15.0), as Ultra's did in v6 (+11.5). On final-answer J-lenient, the metric set beside published LoCoMo scores, Super's logs score 95.4 [93–97] against Ultra's 95.1 [93–97] with the same reader and prompt (B29 passes, bar 95.0). The observer is healthy (B30): 94 calls like Ultra, no thinking text, nothing unparseable, 852 observations against Ultra's 766. You should use Super as Memorable's observer on NIM: Ultra is no longer served, and Super matches it on everything but J-strict.
2. **B28 misses by one question.** J-strict drops 2.0 points rounded (86.5 vs 88.5): 7 net questions of 347, which is 2.02 points against a bar of "no drop over 2.0". The CI (−5.2…+1.1) includes zero, and the drop is within the judge's own churn: the drift check re-answered 40 identical contexts and 8% of verdicts changed. Most of the loss is temporal (92.0 → 84.0, n=75). Of its 7 flipped questions, at least 3 have the same final answer under both logs (conv-49#76 "December 14, 2023"; conv-48#71 "September 1, 2023"; conv-48#45 a refusal in both) and differ only in the strict judge's verdict on the long response. About 3 are real: Super's log lacks Evan's return date (conv-49#30) and counts 4 months where Ultra's log gives 3 (conv-49#39). The preregistered consequence stands: no held-out run under v10. Whether to run it anyway is an owner decision, which would be prereg v10.1 and disclosed as a run after a missed bar.
3. **Final-answer judging works as intended.** Whole-response J-lenient is 99.4–99.7 on both logs, at the ceiling; on the extracted final answer it is 95.1–95.4, close to v8.1's 95.4 with P1's short answers. That makes the lenient number comparable to published systems again.

**Run:** 2026-12-27 23:49 to 2026-12-28 20:41 IST (20.9 h, of which 11.8 h were 23 NIM stalls over 10 minutes that the loop retried through: read timeouts and 429s). That is above the projection's 6–12 h band and inside the 1-day cap. 734 answers, 1,120 judge calls, 694 final-answer verdicts; 0 errors, 0 unparsed verdicts, 0 empty answers, $0. The observer logs are the pilot's (19 min).


Reader and observer: **Nemotron 3.5 Super** (super); prompt P★ = **P1S** (v9's B27). NS·P1S on A7 (Ultra's logs) is v9ans's answers: same reader, prompt, excerpts and judges.

## Cells (LoCoMo-dev)

| Arm | J-strict | J-lenient | refuses | median chars | answer s (p50 / p95) | unparsed |
|---|---|---|---|---|---|---|
| A7 | 88.5 [85–92] (n=347) | 99.4 [99–100] (n=347) | 3 of 347 | 540 | — | 0 |
| A7sp1s | 86.5 [83–90] (n=347) | 99.7 [99–100] (n=347) | 4 of 347 | 450 | 49 / 172 | 0 |
| D7sp1s | 75.8 [71–80] (n=347) | — | 21 of 347 | 451 | 48 / 167 | 0 |
| A7p1sr | 92.5 [82–100] (n=40) | 100.0 [100–100] (n=40) | 1 of 40 | 450 | 52 / 166 | 0 |
| A7p1sf | — | 95.1 [93–97] (n=347) | 6 of 347 | 86 | — | 0 |
| A7sp1sf | — | 95.4 [93–97] (n=347) | 8 of 347 | 75 | — | 0 |

## Bars, stage 1

| Bar | Result | Verdict |
|---|---|---|
| B28 Super's logs − Ultra's logs | LoCoMo-dev J-strict -2.0 pts (CI -5.2…+1.1, n=347) | miss |
| B29 NS·P1S on A7s, final answer | LoCoMo-dev J-lenient 95.4 [93–97] (n=347) (bar ≥ 95.0) | pass |
| B30 observer | 94 calls (Ultra 94); 0 unparseable; 0 with thinking; observations per log conv-48 453, conv-49 399 | pass |
| B31 A7s − D7s (decoy) | LoCoMo-dev J-strict +10.7 pts (CI +6.0…+15.0, n=347) | pass |
| Drift (NS·P1Sr vs v9ans) | 92% of 40 | ok |

**Stage 2:** does not run.

## Reported, no bar (stage 1)

- **Final answer vs whole response, J-lenient:** Ultra's log 95.1 [93–97] (n=347) vs 99.4 [99–100] (n=347); Super's log 95.4 [93–97] (n=347) vs 99.7 [99–100] (n=347).

J-strict per category:

| Category | NS on A7 (Ultra's log) | NS on A7s (Super's log) |
|---|---|---|
| multi-hop | 84.5 [74–93] (n=58) | 81.0 [71–91] (n=58) |
| open-domain | 78.3 [61–96] (n=23) | 82.6 [65–96] (n=23) |
| single-hop | 89.5 [85–94] (n=191) | 89.5 [85–94] (n=191) |
| temporal | 92.0 [85–97] (n=75) | 84.0 [75–92] (n=75) |

Observer cost: 85,795 prompt and 56,088 output tokens, 0 retries, 19 min of ingest.
