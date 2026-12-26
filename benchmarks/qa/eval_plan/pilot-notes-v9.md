# Pilot notes, prereg v9 (a prompt for Nemotron 3.5 Super)

Pilot run 2026-12-26 from 11:12 IST, right after the freeze (commit 25b6f9c), on the Mac:
`v9_build build --run benchmarks/qa/runs/v9ans_pilot --pilot`, then
`e2e_qa answer-loop --run benchmarks/qa/runs/v9ans_pilot --concurrency 16 --rpm 6 --reader-rpm 6 --probe-every 60`
with `E2E_QA_HTTP_TIMEOUT=600`. 24 rows: 3 per cell (A7·P1s and A7·P3 on both benchmarks, D8·P1s, D8·P3, and
the drift check on both).

## Stop rules

- Answered 24 of 24 in 332 s wall time, with no stop.
- 0 empty answers, 0 retries without thinking, 0 answers with thinking tags.
- 0 unparsed verdicts across 33 judge calls.
- Drift check: 6 of 6 verdicts agree with v8.1's (3 LoCoMo, 3 LME).

No stop rule fired. At n=3 every paired difference is +0.0 and every bar is pending, as it must be. No bar fails on the pilot.

## Length and time (n=6 per A7 cell, 3 per D8 cell)

| Cell | Median response chars | Median output tokens, reasoning included | Answer s (median) |
|---|---|---|---|
| A7·P1 (drift rows) | 42 | 665 | 117 |
| A7·P1s | 592 | 487 | 151 |
| A7·P3 | 260 | 639 | 70 |
| D8·P1s | 393 | 1,178 | 101 |
| D8·P3 | 152 | 664 | 126 |

P1s answers are about twice as long as P3's and 14 times as long as P1's. Answer times include NIM's queueing at 16 workers, so they are not latencies of a single call. The run's pace is set by the rate limits, not by answer time.

## Projection

- **Reader:** 1,304 calls at 6 per minute: at least 3.6 h.
- **Judge:** 33 calls in 332 s, 6.0 per minute, the rate limit. The full run needs about 2,040 (1.56 per row against the pilot's 1.38, because LoCoMo rows are judged twice and the pilot is LME-heavy): about 5.7 h.

PILOT_ARM: NS·P1s unit=wall_h per_item=151s(answer, hidden by concurrency) n=9 projection=1.8h(622 answers at 6/min) source=measured
PILOT_ARM: NS·P3 unit=wall_h per_item=70s(answer, hidden by concurrency) n=9 projection=1.8h(622 answers at 6/min) source=measured
PILOT_ARM: judge unit=wall_h per_item=10s(at 6.0/min) n=33 projection=5.7h(2,038 calls) source=measured
PILOT_PROJECTION: per_item=~16s/row (judge-bound) total_items=1304 projected=5.7h band95=5..7h (estimate; n is small and NIM's pace varies) cap=1 day verdict=within

Cost: $0 (NIM free tier). Run it on the Mac with the lid open and plugged in, under caffeinate.
