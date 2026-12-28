# Pilot notes, prereg v10 (Nemotron 3.5 Super as observer)

Pilot started 2026-12-27 00:48 IST, at the freeze (commit 236ffd1). Mac, CPU, NIM free tier, $0.

## Observer (both dev logs; the full run reuses them)

| Log | Calls | Observations | Empty | Thinking text | Unparseable | Prompt / output tokens | Time |
|---|---|---|---|---|---|---|---|
| conv-48 | 46 (Ultra 46) | 453 (Ultra 393) | 0 | 0 | 0 | 44,495 / 30,637 | 9.4 min |
| conv-49 | 48 (Ultra 48) | 399 (Ultra 373) | 0 | 0 | 0 | 41,300 / 25,451 | 9.6 min |

- B30 can be read now because the logs are final: 94 calls (Ultra 94; the bar is 47–188), 0 with thinking text, 0 unparseable, neither log empty. **Pass.**
- The first `retrieve` run stopped by design after conv-48: conv-48's D7 rows need conv-49's log ("build the arm before its decoy"). It was resumed in v6's order (A3g and A7 for conv-49, then D7 for both); rows already written were skipped, none duplicated. 1,041 context rows (A3g, A7, D7 × 347).
- Super writes "Assistant" for the second speaker in some observations, as Ultra did (v6: 45 of 393 and 80 of 373 observations mention "assistant"). Not changed; reported.
- All 734 stage-1 rows pass `v10_build`'s checks: every A7s and D7s row's excerpts equal v6's A3g byte for byte; question, date line, answer and category equal v7's.

## Answers (3 per cell) and finals

| Cell | n | Empty | J-strict | J-lenient | Final-answer J-lenient | Median chars |
|---|---|---|---|---|---|---|
| A7s·P1s | 3 | 0 | 3/3 | 3/3 | 3/3 | 591 |
| D7s·P1s | 3 | 0 | 3/3 | — | — | 572 |
| A7·P1s r (drift) | 3 | 0 | 2/3 | 3/3 | — | 451 |
| A7·P1s baseline finals | 3 | — | — | — | 3/3 | — |

- **Drift:** 3 of 3 strict and 3 of 3 lenient verdicts equal v9's on the same questions.
- **Decoy:** D7s keeps the question's own A3g excerpts, so 3 of 3 correct is possible at n=3; B31 is decided on 347.
- **Calls:** 9 answers (median 48 s, max 86 s), 21 judge calls (strict median 16 s, lenient 21 s), 6 replays (no call). 0 unparsed verdicts, 0 errors, 0 empty answers.
- **Stop rules:** none fired.

## Projection

PILOT_ARM: A7s·P1s mean_answer_s=~50 n=3 (reader rate is not the limiter)
PILOT_PROJECTION: per_item=judge-rate-bound total_items=734 answers + 1,814 judge calls projected=6–12 h band95=6..13 h cap=1 day verdict=within

- **What sets it:** NIM's per-model limit on the Lightning judge. v9's measured rate, not its projection: 2,051 judge calls in 7.0 h of active time (4.9 a minute), inside 13.1 h of wall time; 14 stalls over 10 minutes (timeouts and connection errors the loop retried) took 6.2 h. v9 had projected 5.7 h.
- **Stage 1:** 1,814 judge calls (1,120 in the answer pass, 694 finals) at 4.9 a minute is 6.2 h of active time; with v9's stalls, about 11.5 h. Observer already done.
