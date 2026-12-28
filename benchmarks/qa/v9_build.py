"""
prereg v9 (a prompt for the reader NIM still serves): Nemotron 3.5 Super with P1s and P3 on A7's contexts.

    python -m benchmarks.qa.v9_build build --run benchmarks/qa/runs/v9ans [--pilot] [--force]

Source: v7's queued A7·P1 and D8·P1 rows (runs/v7ans/contexts_*.jsonl), byte for byte, as in v8 and v8.1.
Only the prompt changes.
- A7p1s@super, D8p1s@super: LongMemEval's step-by-step reader instruction (prereg v8's P1s, never run).
- A7p3@super, D8p3@super: P3, written from v8.1's dev misses.
- A7p1r@super: the drift check. 40 LoCoMo-dev and 20 LME-dev A7·P1 rows (stratified by category, seed
  V9_SEED), answered again with P1.
The baseline NS·P1 is v8.1's A7p1@super and D8p1@super answers (runs/v81ans); v9_report reads them.
Dev rows only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.v6_build import DRIFT, stratified_exact  # noqa: E402
from benchmarks.qa.v8_build import EXPECTED, EXPECTED_D8, V7ANS, checks, v7_rows  # noqa: E402

V9_SEED = 20261226
READER = "super"
PROMPTS = ("p1s", "p3")


def build(pilot: bool, src: Path = V7ANS) -> dict:
    rng = random.Random(V9_SEED)
    recs, missing = {}, []
    for bench in ("locomo", "lme"):
        a7 = v7_rows(bench, "A7p1", src)
        d8 = v7_rows(bench, "D8p1", src) if bench == "lme" else []
        if len(a7) != EXPECTED[bench]:
            missing.append(f"{bench}/A7p1: {len(a7)} of {EXPECTED[bench]}")
        if bench == "lme" and len(d8) != EXPECTED_D8:
            missing.append(f"lme/D8p1: {len(d8)} of {EXPECTED_D8}")
        cells = {("A7p1r", "p1"): stratified_exact(a7, DRIFT[bench], V9_SEED, key=lambda r: r["category"])}
        for p in PROMPTS:
            cells[(f"A7{p}", p)] = a7
            cells[(f"D8{p}", p)] = d8
        out = []
        for (arm, prompt), rows in sorted(cells.items()):
            if not rows:
                continue
            if pilot:
                rows = rng.sample(sorted(rows, key=lambda r: r["qid"]), min(3, len(rows)))
            out += [{**r, "arm": f"{arm}@{READER}", "reader": READER, "prompt": prompt} for r in rows]
        recs[bench] = out
    return {"recs": recs, "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--run", required=True)
    b.add_argument("--pilot", action="store_true", help="3 rows per cell")
    b.add_argument("--force", action="store_true")
    args = ap.parse_args()
    res = build(args.pilot)
    bad = res["missing"] + checks(res["recs"], [READER])
    bad += [f"{b} {r['arm']} {r['qid']}: carries a replay" for b, rows in res["recs"].items() for r in rows
            if "replay_response" in r]
    if bad:
        raise SystemExit("v9 queue refused:\n  " + "\n  ".join(bad[:20]))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"reader": READER, "prompts": list(PROMPTS), "drift": f"A7p1r@{READER}", "pilot": args.pilot,
                "seed": V9_SEED, "cells": {}}
    for bench, recs in res["recs"].items():
        path = run / f"contexts_{bench}.jsonl"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; pass --force to rebuild it")
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        manifest["cells"][bench] = dict(Counter(r["arm"] for r in recs))
    json.dump(manifest, open(run / "contexts.manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
