# Results, prereg v8.1 (the answer model, on the readers NIM still serves)

## Takeaways

1. **Nemotron 3.5 Super answers 3–4 points worse than Ultra did. Don't adopt it as an improvement.** On A7's contexts with P1, Super scores 84.7 LoCoMo-dev J-strict against Ultra's 88.2 (−3.5, CI −6.6…−0.3) and 84.7 LME-dev J against 88.7 (−4.0, CI −10.7…+2.7). B22 misses. It keeps the false-answer guard: it declines 96.0% of D8 questions against 96.8% (−0.8, CI −4.0…+1.6), so B23 passes. B24 picks U·P1, which can no longer run (NIM returns 404 for Ultra). On LoCoMo J-lenient, Super's 95.4 is still above the published best of 93.6, on dev rows with a Lightning judge.
2. **The loss sits in two places: LME preference questions (52 against 80) and LoCoMo multi-hop (69.0 against 84.5).** Elsewhere Super matches Ultra: LME's other five categories average 91.2 against 90.4, and LoCoMo single-hop and temporal are level. Super's answers are about a quarter as long (a median of 58 characters against 250 on LME). Preference questions are the ones P1 answers at length from what memory says about the user, and P1 was chosen with Ultra (v7). Whether a prompt fitted to Super closes the preference gap is untested.
3. **The free NIM route can't break LongMemEval, and the held-out runs need a new reader decision.** Super's LME-dev 84.7 is 10.9 points short of 95.6; Ultra's 88.7 was 6.9 short and is gone. The held-out runs need a reader that answers, and an observer (v6's observation logs were built with Ultra). Both are a new prereg: Super with a prompt fitted to it, or a paid, pinned reader.

Also recorded:
- **Judge check:** 60 of 60 re-judged verdicts agree with v7's (40 LoCoMo, 20 LME). Lightning's verdicts have not drifted since v7, so U·P1's verdicts stand.
- **The run:** 682 rows in 3 h 10 min on the Mac (18:18–21:28 IST, 2026-12-25). One chunk stopped on a read timeout and `answer-loop` started the next, as the stop rules allow. 0 unparsed verdicts, 0 empty answers, 4 empty first replies answered again without thinking, no thinking text in any answer.
- **Speed:** Super's answer time is p50 8 s and p95 114 s; Ultra's in v7 was p50 9.5 s and p95 52.6 s, with the same harness and limits. Median output, reasoning included: 380 tokens against 423.
- **Refusals** (`REFUSAL` pattern): 7 of 150 on LME and 13 of 347 on LoCoMo, against Ultra's 9 and 8.

Baseline U·P1 rows are v7's A7·P1 and D8·P1 answers (Ultra, P1). Every reader answers with thinking on.

## Cells

| Bench | Arm | Reader | J-strict | J-lenient | J (LME) | refuses | median chars | answer s (p50 / p95) | unparsed |
|---|---|---|---|---|---|---|---|---|---|
| lme | A7p1 | super | — | — | 84.7 [79–90] (n=150) | 7 of 150 | 58 | 8 / 114 | 0 |
| lme | A7p1 | ultra | — | — | 88.7 [83–93] (n=150) | 9 of 150 | 250 | — | 0 |
| lme | A7p1j | ultra | — | — | 80.0 [60–95] (n=20) | 0 of 20 | 372 | — | 0 |
| lme | D8p1 | super | — | — | 96.0 [92–99] (n=125) | 120 of 125 | 111 | 11 / 122 | 0 |
| lme | D8p1 | ultra | — | — | 96.8 [94–99] (n=125) | 113 of 125 | 318 | — | 0 |
| locomo | A7p1 | super | 84.7 [81–88] (n=347) | 95.4 [93–97] (n=347) | — | 13 of 347 | 69 | 8 / 114 | 0 |
| locomo | A7p1 | ultra | 88.2 [85–91] (n=347) | 97.7 [96–99] (n=347) | — | 8 of 347 | 228 | — | 0 |
| locomo | A7p1j | ultra | 85.0 [75–95] (n=40) | 97.5 [92–100] (n=40) | — | 0 of 40 | 268 | — | 0 |

## Bars

| Bar | Result | Verdict |
|---|---|---|
| B22 super·P1 − U·P1 | LoCoMo-dev J-strict -3.5 pts (CI -6.6…-0.3, n=347); LME-dev J -4.0 pts (CI -10.7…+2.7, n=150) | miss |
| B23 D8 super·P1 − U·P1 (declined) | LME-dev -0.8 pts (CI -4.0…+1.6, n=125) | pass |
| B24 choice | — | reader = U·P1 |
| Judge check (v7's U·P1 responses judged again) | locomo 100% of 40; lme 100% of 20 | ok |

## Reported, no bar

| Bench | Category | U·P1 | super·P1 |
|---|---|---|---|
| locomo | multi-hop | 84.5 [74–93] (n=58) | 69.0 [57–81] (n=58) |
| locomo | open-domain | 78.3 [61–91] (n=23) | 69.6 [48–87] (n=23) |
| locomo | single-hop | 89.5 [85–94] (n=191) | 89.5 [85–94] (n=191) |
| locomo | temporal | 90.7 [84–97] (n=75) | 89.3 [81–96] (n=75) |
| lme | knowledge-update | 88.0 [72–100] (n=25) | 92.0 [80–100] (n=25) |
| lme | multi-session | 88.0 [72–100] (n=25) | 80.0 [64–96] (n=25) |
| lme | single-session-assistant | 92.0 [80–100] (n=25) | 96.0 [88–100] (n=25) |
| lme | single-session-preference | 80.0 [64–92] (n=25) | 52.0 [32–72] (n=25) |
| lme | single-session-user | 100.0 [100–100] (n=25) | 100.0 [100–100] (n=25) |
| lme | temporal-reasoning | 84.0 [68–96] (n=25) | 88.0 [76–100] (n=25) |
