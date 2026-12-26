# Pilot notes, prereg v8 (the answer model)

## Dry run and probe, 2026-11-24

- **Dry run:** `DRY_RUN_RESULT: pass` ([dry-run-v8.json](dry-run-v8.json)). The queue of 2,548 rows equals v7's A7·P1 and D8·P1 rows byte for byte, and stub answers ran through `v8_report`.
- **Probe ([probe-v8.json](probe-v8.json)), availability and latency only, on one 24k-token LME-dev prompt:**
  - MiniMax answered in 71 s and Step 5 in 4.8 s, so X = Step 5.
  - Kimi K3.1 Pro and Mistral Large 4 timed out at 600 s on the first try and answered on the retry, in 52 s and 100 s.
  - The retry rule was added to the draft before the freeze. It cannot favour any arm's accuracy, since no response was judged or read.

## Pilot, 2026-11-24/25

The prereg was frozen at 23:52 EST, when the pilot started (`runs/v8ans_pilot`). It queued 3 rows per cell, 42 in all: four arms on LoCoMo, LME and D8, plus the drift check. `answer-loop` ran with a 600 s HTTP timeout, 6 requests/min per reader and probes every 60 s. The trimmed v3/v4 loop (195 LME rows on Lightning) ran at the same time.
- **Answers:** 41 of 42 by 01:53 EST. None empty, no fallbacks, no thinking text, 0 unparsed verdicts. The last row, Mistral on LoCoMo, had a read timeout and a dropped connection (`RemoteProtocolError`) and is being retried by the loop. Mistral answered its other 8 pilot rows, so it is not dropped.
- **Drift:** U·P1r agrees with v7's A7·P1 verdicts on 3 of 3 LoCoMo and 3 of 3 LME rows.
- **Cells at n=3 (not for decisions):** every arm answered its A7 rows correctly, except one LoCoMo J-strict miss for Ultra with step-by-step. On D8 every arm declined 3 of 3, except Mistral (2 of 3).
- **Answer time, p50 (max):** Ultra P1 27 s (42), Ultra P1s 30 s (48), Step 5 37 s (56), Mistral 55 s (114), Kimi 70 s (144). Median output tokens: Ultra 448, Mistral 497, Step 5 236, Kimi 212. Step-by-step answers are about 3 times as long as P1's (711 against 248 characters on LME).
- **Wall time:** 2.0 h for 41 answers. Most of it went to the stalled Mistral row: each try waits up to 600 s before retrying.

`PILOT_PROJECTION: per_item=1 answer + 1.6 judge calls total_items=2,548 projected=11-20 h band95=9-30 h cap=3 days verdict=within`

The judge sets the pace: about 3,980 Lightning calls at v7's rate of about 6 per minute is about 11 h. The four readers run in parallel under their own per-model limits. The high end allows for stalls like the pilot's: Mistral and Kimi are slower and less reliable on the free tier, and each read-timeout stop costs the requests in flight.

**Pilot complete, 2026-11-25 at 09:14 EST:** the 42nd answer (Mistral, LoCoMo) landed after its retries. The pilot has 42 of 42 answers, none empty, no fallbacks, 0 unparsed verdicts. The trimmed v3/v4 loop also finished its 195 rows, so nothing else is drawing on Lightning.

## Execution on Kaggle (owner, 2026-11-25)

The owner approved the full run and asked for it to run on Kaggle rather than the laptop, which sleeps when its lid closes and was on battery. Nothing in the prereg changes:
- The same harness commit (4383479), queue (`runs/v8ans`, 2,548 rows, uploaded as the private dataset `memorable-v8-queue`), flags (`answer-loop --concurrency 16 --rpm 6 --reader-rpm 6 --probe-every 60`, 600 s timeout) and NIM key apply. NIM's limits are per key, so where the client runs does not change them.
- Job: `training/kaggle/v8_answers/v8_answers.py`, CPU only, which stops itself after 11 h of a 12 h session. Every finished answer is on disk, and a second session resumes from the first's output.
- Afterwards the answers, ledger and errors are copied into `runs/v8ans` and scored there with `v8_report --final`.

- **The key, 2026-11-25 to 2026-12-23:** every run pushed with `kaggle kernels push` loaded the code and the queue, then got HTTP 400 from Kaggle's secrets service for every label (`memorable-v8-answers` versions 1–3, `memorable-v8-run` versions 1–3). The CLI's push request has no field for secrets. (Corrected 2026-12-24: the first run started from the editor said "No user secrets exist for kernel id … and label NVIDIA_API_KEY", so no secret was attached at the time. Whether a pushed run can read an attached secret is untested.) The kernel is now `memorable-v8-run`, and the owner starts each session from its editor (Save Version → Save & Run All). No answer has been requested yet, so the wait changes nothing in the prereg.

## The models, 2026-12-24

The owner attached the secret and started `memorable-v8-run` from the editor at 10:54 UTC. The job read the key (`secret: using label NVIDIA_API_KEY`) and started `answer-loop`. Its first chunk answered nothing in 352 s and stopped on an HTTP 504, and the loop went on probing and starting chunks. A 504 is a gateway timeout, which the prereg's full-run stop rule does not count.

A check from the laptop (one 3-word request per model, thinking off, 120 s timeout) found the frozen arms broken a month after the freeze:

| Model | Role | Result |
|---|---|---|
| Lightning | judge | answered in 0.8 s |
| Ultra (`nvidia/nemotron-3-ultra-550b-a55b`) | U·P1s, drift check | HTTP 404, "Function … Not Found", three times over a minute; still in NIM's model list |
| Mistral Large 4 (`mistralai/mistral-large-4-1t-a52b`) | M·P1 | HTTP 410 Gone; no longer in NIM's model list |
| Kimi K3.1 Pro | K·P1 | read timeout at 120 s |
| Step 5 | X·P1 | read timeout at 120 s |

The harness does not retry a 404 or 410, so every chunk that reaches an Ultra or Mistral row stops, and the run cannot finish as frozen. No v8 answer has been judged or read. M·P1 cannot run at all. Running without it, or with a replacement reader, is a change after the pilot, so it needs prereg v8.1.
