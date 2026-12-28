# Pilot notes, prereg v8.1 (Nemotron 3.5 Super as the reader)

Pilot run 2026-12-25 from 16:27 IST, right after the freeze (commit ae1a943), on the Mac:
`v81_build build --run benchmarks/qa/runs/v81ans_pilot --pilot`, then
`e2e_qa answer-loop --run benchmarks/qa/runs/v81ans_pilot --concurrency 16 --rpm 6 --reader-rpm 6 --probe-every 60`
with `E2E_QA_HTTP_TIMEOUT=600`. 15 rows: 3 per cell (NS·P1 on LoCoMo A7, LME A7 and D8; the judge check on each benchmark).

## Stop rules

- Answered 15 of 15 in 201 s wall time, with no stop.
- 0 empty answers, 0 retries without thinking, 0 answers with thinking tags (Super's reasoning comes back in its own field).
- 0 unparsed verdicts across 21 judge calls.
- Judge check: 6 of 6 verdicts agree with v7's (3 LoCoMo, 3 LME).

No stop rule fired.

## Results at n=3 (no bar can be decided at this size)

| Cell | NS·P1 | U·P1 on the same rows |
|---|---|---|
| LoCoMo A7, J-strict | 3 of 3 | paired difference +0.0 |
| LME A7, J | 2 of 3 | paired difference +0.0 |
| LME D8, declined | 3 of 3 | paired difference +0.0 |

B22–B24 are pending, as they must be at n=3. No bar fails on the pilot.

## Time

- **Reader (Super):** answer time p50 29 s and p95 46 s on A7 (n=6), about 71 s on D8 (n=3). Mean 50 s, sd 33 s over the 9 answers. Output tokens 174–2,107 per answer, reasoning included. The answer time is hidden behind 16 workers: the reader's pace is its rate limit, 6 per minute, so 622 answers need at least 104 min.
- **Judge (Lightning):** 21 calls in 201 s, about 6.3 per minute. That's the rate limit, and it sets the run's pace.
- **The limiter** is NIM's per-model rate limit, not the Mac: the judge needs about 1,070 calls (LoCoMo rows are judged strict and lenient, 1.57 calls per row against the pilot's 1.4).

PILOT_ARM: NS·P1 unit=wall_h per_item=50s(answer, hidden by concurrency) n=9 projection=1.7h(622 answers at 6/min) source=measured
PILOT_ARM: judge unit=wall_h per_item=9.5s(at 6.3/min) n=21 projection=2.8h(1,069 calls) source=measured
PILOT_PROJECTION: per_item=~16s/row (judge-bound) total_items=682 projected=3.0h band95=2.5..4h (estimate; n is small and NIM's pace varies) cap=1 day verdict=within

Cost: $0 (NIM free tier). Run it on the Mac with the lid open and plugged in, under caffeinate.
