# Results, prereg v9 (a prompt for Nemotron 3.5 Super)

## Takeaways

1. **Answer with P1s, LongMemEval's own step-by-step reader instruction, from now on. With it, Super beats what Ultra scored with P1.** NS·P1s scores 91.3 on LME-dev J (+6.7 over NS·P1, CI +1.3…+12.0; Ultra·P1 was 88.7) and 88.5 on LoCoMo-dev J-strict (+3.8, CI +1.1…+6.6; Ultra·P1 was 88.2). It declines exactly as many D8 questions (96.0%, +0.0). P3 also passes B25 and B26, but scores 2.7 points lower on LME (CI −7.3…+2.0), so B27's tie rule picks P1s, the prompt not written from these dev rows. The drift check agrees on 90% of rows on both benchmarks (the bar is 90%).
2. **The gain comes where Super lost to Ultra.** LME preference goes from 52 to 84 (Ultra·P1: 80), and LoCoMo multi-hop from 69.0 to 84.5 (Ultra·P1: 84.5). The other categories move by 0–5 points.
3. **It costs speed and length.** Median answers are about 8 times longer (562 characters against 58 on LME) and median answer time is 24 s against 8 s (p95 about 140 s for both). Speed counts toward the product choice; for benchmark runs the rate limit on the judge sets the pace, not the reader.
4. **Don't quote P1s's LoCoMo J-lenient (99.4) against published scores.** Mem0's lenient judge credits answers that "touch on" the gold answer, and step-by-step answers touch on a lot. 38 of 347 P1s answers pass it and fail the strict judge, including one whose conclusion says the memories do not give the duration that the gold answer states (four months). The bars here use J-strict on LoCoMo and LongMemEval's J, so the verdict stands. Any LoCoMo number set beside published ones must judge the final answer, not the reasoning. Prereg v10 does that.
5. **What this does not show.** These are dev rows, the ones P3 was written from and every prompt since v5 was chosen on. The held-out runs measure P1s; v10 starts with LoCoMo.


Reader: **Nemotron 3.5 Super** (super), thinking on. NS·P1 rows are v8.1's answers (same contexts, reader and judges).

## Cells

| Bench | Arm | J-strict | J-lenient | J (LME) | refuses | median chars | answer s (p50 / p95) | unparsed |
|---|---|---|---|---|---|---|---|---|
| lme | A7p1 | — | — | 84.7 [79–90] (n=150) | 7 of 150 | 58 | 8 / 115 | 0 |
| lme | A7p1r | — | — | 85.0 [70–100] (n=20) | 3 of 20 | 60 | 16 / 120 | 0 |
| lme | A7p1s | — | — | 91.3 [87–95] (n=150) | 8 of 150 | 562 | 24 / 143 | 0 |
| lme | A7p3 | — | — | 88.7 [83–93] (n=150) | 4 of 150 | 196 | 14 / 144 | 0 |
| lme | D8p1 | — | — | 96.0 [92–99] (n=125) | 120 of 125 | 111 | 11 / 127 | 0 |
| lme | D8p1s | — | — | 96.0 [92–99] (n=125) | 78 of 125 | 451 | 15 / 144 | 0 |
| lme | D8p3 | — | — | 95.2 [91–98] (n=125) | 115 of 125 | 155 | 14 / 142 | 0 |
| locomo | A7p1 | 84.7 [81–88] (n=347) | 95.4 [93–97] (n=347) | — | 13 of 347 | 69 | 8 / 115 | 0 |
| locomo | A7p1r | 80.0 [68–92] (n=40) | 95.0 [88–100] (n=40) | — | 1 of 40 | 64 | 16 / 120 | 0 |
| locomo | A7p1s | 88.5 [85–92] (n=347) | 99.4 [99–100] (n=347) | — | 3 of 347 | 540 | 24 / 143 | 0 |
| locomo | A7p3 | 87.3 [84–90] (n=347) | 96.2 [94–98] (n=347) | — | 10 of 347 | 194 | 14 / 144 | 0 |

## Bars

| Bar | Result | Verdict |
|---|---|---|
| B25 NS·P1S − NS·P1 | LoCoMo-dev J-strict +3.8 pts (CI +1.1…+6.6, n=347); LME-dev J +6.7 pts (CI +1.3…+12.0, n=150) | pass |
| B25 NS·P3 − NS·P1 | LoCoMo-dev J-strict +2.6 pts (CI +0.3…+5.2, n=347); LME-dev J +4.0 pts (CI -1.3…+10.0, n=150) | pass |
| B26 D8·P1S − D8·P1 (declined) | LME-dev +0.0 pts (CI +0.0…+0.0, n=125) | pass |
| B26 D8·P3 − D8·P1 (declined) | LME-dev -0.8 pts (CI -3.2…+1.6, n=125) | pass |
| B27 choice | P3 − P1s on LME-dev J -2.7 pts (CI -7.3…+2.0, n=150) | prompt = p1s |
| Drift (NS·P1r vs v8.1's NS·P1) | locomo 90% of 40; lme 90% of 20 | ok |

## Reported, no bar

| Bench | Category | NS·P1 | NS·P1s | NS·P3 |
|---|---|---|---|---|
| locomo | multi-hop | 69.0 [57–81] (n=58) | 84.5 [74–93] (n=58) | 81.0 [71–91] (n=58) |
| locomo | open-domain | 69.6 [48–87] (n=23) | 78.3 [61–96] (n=23) | 69.6 [48–87] (n=23) |
| locomo | single-hop | 89.5 [85–94] (n=191) | 89.5 [85–94] (n=191) | 90.0 [86–94] (n=191) |
| locomo | temporal | 89.3 [81–96] (n=75) | 92.0 [85–97] (n=75) | 90.7 [84–97] (n=75) |
| lme | knowledge-update | 92.0 [80–100] (n=25) | 92.0 [80–100] (n=25) | 96.0 [88–100] (n=25) |
| lme | multi-session | 80.0 [64–96] (n=25) | 84.0 [68–96] (n=25) | 72.0 [52–88] (n=25) |
| lme | single-session-assistant | 96.0 [88–100] (n=25) | 96.0 [88–100] (n=25) | 92.0 [80–100] (n=25) |
| lme | single-session-preference | 52.0 [32–72] (n=25) | 84.0 [68–96] (n=25) | 80.0 [64–96] (n=25) |
| lme | single-session-user | 100.0 [100–100] (n=25) | 100.0 [100–100] (n=25) | 100.0 [100–100] (n=25) |
| lme | temporal-reasoning | 88.0 [76–100] (n=25) | 92.0 [80–100] (n=25) | 92.0 [80–100] (n=25) |

| LoCoMo J-lenient | NS·P1 | NS·P1s | NS·P3 |
|---|---|---|---|
| all | 95.4 [93–97] (n=347) | 99.4 [99–100] (n=347) | 96.2 [94–98] (n=347) |
