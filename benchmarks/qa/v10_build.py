"""
prereg v10 (observer): Nemotron 3.5 Super's observation logs on LoCoMo, answered by Super with P★.

Stage 1 (dev). Build the contexts with Super as observer, then queue them:
    E2E_QA_OBSERVE_MODEL=nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b MEMORABLE_TORCH_DEVICE=cpu \\
        python -m benchmarks.qa.e2e_qa retrieve --bench locomo --arms A3g,A7,D7 --groups conv-48,conv-49 \\
        --run benchmarks/qa/runs/v10
    python -m benchmarks.qa.v10_build build --run benchmarks/qa/runs/v10ans [--pilot] [--force]

Stage 2 (held-out; only after stage 1's bars pass and the owner approves):
    E2E_QA_OBSERVE_MODEL=... MEMORABLE_TORCH_DEVICE=cpu python -m benchmarks.qa.e2e_qa retrieve --bench locomo \\
        --arms A3g,A7 --groups <the 8 held-out conversations> --run benchmarks/qa/runs/v10h
    python -m benchmarks.qa.v10_build heldout --run benchmarks/qa/runs/v10hans

Stage 1 cells, all read by Super with P★ (v9's B27 choice):
- A7s<P>@super: runs/v10's A7 rows (A3g excerpts + Super's log of the same conversation).
- D7s<P>@super: runs/v10's D7 rows (A3g excerpts + the other dev conversation's Super log), the decoy.
- A7<P>r@super: the drift check, 40 LoCoMo-dev rows of v6's A7 (Ultra's log), stratified by category (seed
  V10_SEED), answered again. The baseline NS·P★ on A7 is v9's (or, for P1, v8.1's) answers; v10_report reads them.
Every A7s and D7s row's excerpts must equal v6's A3g context for the question, byte for byte, and its question,
date line and gold answer must equal v7's row: only the log differs from the baseline.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.e2e_qa import LOCOMO_DEV, READERS  # noqa: E402
from benchmarks.qa.prompts import ANSWER_PROMPTS  # noqa: E402
from benchmarks.qa.v6_build import LOG_SEP, stratified_exact  # noqa: E402
from benchmarks.qa.v8_build import V7ANS, v7_rows  # noqa: E402

RUNS = ROOT / "benchmarks" / "qa" / "runs"
SRC, SRC_H, V6, V9ANS = RUNS / "v10", RUNS / "v10h", RUNS / "v6", RUNS / "v9ans"
V10_SEED = 20261227
READER = "super"
PROMPT = "p1s"  # P★: v9's B27 choice (results-v9.md, 1d254c0)
OBSERVER = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
EXPECTED, DRIFT, EXPECTED_H = 347, 40, 1193
KEYS = ("question", "date_line", "answer", "abstention", "category", "group")
ANSWER_MARK = re.compile(r"(?im)^[^\w\n]*(?:final\s+)?answer[^\w\n]*[:：]")


def final_answer(response: str) -> str:
    """The conclusion of a step-by-step answer: what follows the last "Answer:" line, else the last paragraph.

    P1s ends "End with your answer", but only about 71% of Super's answers mark it (v9). Judging the conclusion
    keeps Mem0's lenient judge from crediting reasoning that merely touches on the gold answer (results-v9.md).
    """
    text = (response or "").strip()
    marks = list(ANSWER_MARK.finditer(text))
    if marks:
        text = text[marks[-1].end():]
    else:
        text = re.split(r"\n\s*\n", text)[-1]
    return re.sub(r"\*\*|__", "", text).strip()


def prompt() -> str:
    if PROMPT not in ANSWER_PROMPTS:
        raise SystemExit(f"v10: PROMPT is {PROMPT!r}; set it to v9's B27 choice before building")
    return PROMPT


def rows(src: Path, arm: str, groups=None) -> list:
    """One run's retrieved rows for an arm, first copy per question."""
    out, seen = [], set()
    path = src / "contexts_locomo.jsonl"
    for r in map(json.loads, open(path)) if path.exists() else ():
        if r["arm"] == arm and r["qid"] not in seen and (groups is None or r.get("group") in groups):
            seen.add(r["qid"])
            out.append(r)
    return out


def excerpt_mismatches(cells: dict, a3g: dict, v7: dict) -> list:
    """A7s/D7s rows that differ from the baseline in anything but the log (prereg v10, dry run)."""
    bad = []
    for arm, rs in cells.items():
        for r in rs:
            head, sep, base = r["context"].rpartition(LOG_SEP)
            if not sep or base != a3g.get(r["qid"]):
                bad.append(f"{arm} {r['group']} {r['qid']}: excerpts differ from v6's A3g")
            b = v7.get(r["qid"])
            if b is not None and any(r.get(k) != b.get(k) for k in KEYS):
                bad.append(f"{arm} {r['group']} {r['qid']}: question fields differ from v7")
    return bad


def build(pilot: bool, src: Path = SRC, v6: Path = V6, v7src: Path = V7ANS) -> dict:
    p = prompt()
    rng = random.Random(V10_SEED)
    a3g = {r["qid"]: r["context"] for r in rows(v6, "A3g", set(LOCOMO_DEV))}
    v7 = {r["qid"]: r for r in v7_rows("locomo", "A7p1", v7src)}
    cells = {"A7s": rows(src, "A7", set(LOCOMO_DEV)), "D7s": rows(src, "D7", set(LOCOMO_DEV))}
    missing = [f"{a}: {len(rs)} of {EXPECTED}" for a, rs in cells.items() if len(rs) != EXPECTED]
    missing += excerpt_mismatches(cells, a3g, v7)
    if len(a3g) != EXPECTED or len(v7) != EXPECTED:
        missing.append(f"baseline rows: v6 A3g {len(a3g)}, v7 A7p1 {len(v7)} (want {EXPECTED})")
    queued = {f"A7s{p}": cells["A7s"], f"D7s{p}": cells["D7s"],
              f"A7{p}r": stratified_exact(list(v7.values()), DRIFT, V10_SEED, key=lambda r: r["category"])}
    out = []
    for arm, rs in sorted(queued.items()):
        if pilot:
            rs = rng.sample(sorted(rs, key=lambda r: r["qid"]), min(3, len(rs)))
        out += [{**r, "arm": f"{arm}@{READER}", "reader": READER, "prompt": p} for r in rs]
    return {"recs": {"locomo": out}, "missing": missing}


def heldout(src: Path = SRC_H) -> dict:
    """Stage 2: A7s on the 8 held-out conversations, with the frozen reader and prompt."""
    p = prompt()
    a7 = [r for r in rows(src, "A7") if r.get("group") not in LOCOMO_DEV]
    a3g = {r["qid"]: r["context"] for r in rows(src, "A3g")}
    missing = [f"held-out A7s: {len(a7)} of {EXPECTED_H}"] if len(a7) != EXPECTED_H else []
    missing += [f"A7s {r['group']} {r['qid']}: no A3g base" for r in a7 if r["context"].rpartition(LOG_SEP)[2]
                != a3g.get(r["qid"])]
    return {"recs": {"locomo": [{**r, "arm": f"A7s{p}@{READER}", "reader": READER, "prompt": p} for r in a7]},
            "missing": missing}


def finals(run: Path, baseline: Path | None = V9ANS) -> list:
    """Replay rows judging the final answer of every answered A7s row (and, in stage 1, of the baseline's A7 rows).

    A row "<arm>f@super" carries replay_response = final_answer(response): the harness judges it with Mem0's lenient
    judge only, no reader call (e2e_qa.LENIENT_ONLY_ARMS).
    """
    p = prompt()
    out = []
    # the baseline's finals cover the run's own A7s questions: all 347 in stage 1, 3 in the pilot
    mine = {r["qid"] for r in map(json.loads, open(run / "contexts_locomo.jsonl")) if r["arm"] == f"A7s{p}@{READER}"}
    for src, arm in ((run, f"A7s{p}"), (baseline, f"A7{p}")):
        if src is None:
            continue
        queued = {r["qid"]: r for r in map(json.loads, open(src / "contexts_locomo.jsonl"))
                  if r["arm"] == f"{arm}@{READER}" and r["qid"] in mine}
        seen = set()
        for a in map(json.loads, open(src / "answers_live.jsonl")):
            if a["arm"] == f"{arm}@{READER}" and a["qid"] in queued and a["qid"] not in seen and a.get("response"):
                seen.add(a["qid"])
                out.append({**queued[a["qid"]], "arm": f"{arm}f@{READER}", "replay_response": final_answer(a["response"])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "heldout", "finals"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--force", action="store_true")
        if name == "build":
            s.add_argument("--pilot", action="store_true", help="3 rows per cell")
            s.add_argument("--src", default="", help="dry run only: A7/D7 rows from another run (e.g. v6's)")
        if name == "finals":
            s.add_argument("--no-baseline", action="store_true", help="stage 2: the run's own A7s rows only")
    args = ap.parse_args()
    if READER not in READERS:
        raise SystemExit(f"reader {READER} not in READERS")
    if args.cmd == "finals":  # appended to the run's queue; the answer loop judges what is not yet answered
        rows_f = finals(Path(args.run), None if args.no_baseline else V9ANS)
        path = Path(args.run) / "contexts_locomo.jsonl"
        have = {(r["arm"], r["qid"]) for r in map(json.loads, open(path))}
        new = [r for r in rows_f if (r["arm"], r["qid"]) not in have]
        with open(path, "a") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
        print(json.dumps({"appended": dict(Counter(r["arm"] for r in new)), "already": len(rows_f) - len(new)}))
        return
    if args.cmd == "build":
        res = build(args.pilot, **({"src": Path(args.src)} if args.src else {}))
    else:
        res = heldout()
    bad = res["missing"] + [f"{r['arm']} {r['qid']}: carries a replay" for r in res["recs"]["locomo"]
                            if "replay_response" in r]
    if bad:
        raise SystemExit("v10 queue refused:\n  " + "\n  ".join(bad[:20]))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    path = run / "contexts_locomo.jsonl"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists; --force to overwrite")
    recs = res["recs"]["locomo"]
    random.Random(V10_SEED).shuffle(recs)  # blinding: arms interleaved in the queue
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    manifest = {"stage": args.cmd, "reader": READER, "prompt": PROMPT, "observer": OBSERVER, "seed": V10_SEED,
                "pilot": getattr(args, "pilot", False), "src": getattr(args, "src", "") or None,
                "cells": dict(Counter(r["arm"] for r in recs))}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
