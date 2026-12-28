"""
prereg v8.1 (the answer model, on the readers NIM still serves): probe, then queue A7·P1's contexts per reader.

    python -m benchmarks.qa.v81_build probe [--readers ultra,super]   # availability and latency only
    python -m benchmarks.qa.v81_build build --run benchmarks/qa/runs/v81ans [--pilot] [--readers ...]

Source: v7's queued A7·P1 and D8·P1 rows (runs/v7ans/contexts_*.jsonl), byte for byte, as in v8.
- A7p1@<reader>, D8p1@<reader>: each reader with P1.
- A7p1j@ultra: the judge check. 40 LoCoMo-dev and 20 LME-dev of v7's A7·P1 rows (stratified, seed V81_SEED), each
  carrying v7's Ultra response as replay_response: the harness judges it again and calls no reader.
Dev rows only. The probe never prints or judges a response.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.v6_build import DRIFT, stratified_exact  # noqa: E402
from benchmarks.qa.v8_build import BASE, EXPECTED, EXPECTED_D8, V7ANS, checks, probe, v7_rows  # noqa: E402

V81_SEED = 20261224
READERS_V81 = ("super",)  # amended 2026-12-25: Kimi, Step, MiniMax and GLM hang on NIM (prereg-v8.1.md)
PROBE_READERS = ("ultra",) + READERS_V81  # Ultra's state is recorded too; it has no arm
PROBE_LOG = ROOT / "benchmarks" / "qa" / "eval_plan" / "probe-v8.1.json"


def v7_responses(bench: str, src: Path = V7ANS) -> dict:
    """qid -> v7's A7·P1 Ultra response (first answer per question)."""
    out = {}
    path = src / "answers_live.jsonl"
    for r in map(json.loads, open(path)) if path.exists() else ():
        if r["arm"] == f"A7p1@{BASE}" and r["bench"] == bench and r["qid"] not in out:
            out[r["qid"]] = r.get("response")
    return out


def build(readers, pilot: bool, src: Path = V7ANS) -> dict:
    rng = random.Random(V81_SEED)
    recs, missing = {}, []
    for bench in ("locomo", "lme"):
        a7 = v7_rows(bench, "A7p1", src)
        d8 = v7_rows(bench, "D8p1", src) if bench == "lme" else []
        if len(a7) != EXPECTED[bench]:
            missing.append(f"{bench}/A7p1: {len(a7)} of {EXPECTED[bench]}")
        if bench == "lme" and len(d8) != EXPECTED_D8:
            missing.append(f"lme/D8p1: {len(d8)} of {EXPECTED_D8}")
        said = v7_responses(bench, src)
        judged = stratified_exact([r for r in a7 if said.get(r["qid"])], DRIFT[bench], V81_SEED,
                                  key=lambda r: r["category"])
        cells = {("A7p1j", BASE, "p1"): [{**r, "replay_response": said[r["qid"]]} for r in judged]}
        for rd in readers:
            cells[("A7p1", rd, "p1")] = a7
            cells[("D8p1", rd, "p1")] = d8
        out = []
        for (arm, rd, prompt), rows in sorted(cells.items()):
            if not rows:
                continue
            if pilot:
                rows = rng.sample(sorted(rows, key=lambda r: r["qid"]), min(3, len(rows)))
            out += [{**r, "arm": f"{arm}@{rd}", "reader": rd, "prompt": prompt} for r in rows]
        recs[bench] = out
    return {"recs": recs, "missing": missing}


def replay_checks(recs: dict, src: Path = V7ANS) -> list:
    """Every judge-check row replays v7's own response; no reader row carries one."""
    bad = []
    for bench, rows in recs.items():
        said = v7_responses(bench, src)
        for r in rows:
            if r["arm"].startswith("A7p1j@"):
                if not r.get("replay_response") or r["replay_response"] != said.get(r["qid"]):
                    bad.append(f"{bench} {r['arm']} {r['qid']}: replay differs from v7's response")
            elif "replay_response" in r:
                bad.append(f"{bench} {r['arm']} {r['qid']}: reader row carries a replay")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--readers", default=",".join(PROBE_READERS))
    b = sub.add_parser("build")
    b.add_argument("--readers", default=",".join(READERS_V81))
    b.add_argument("--run", required=True)
    b.add_argument("--pilot", action="store_true", help="3 rows per cell")
    b.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "probe":
        import os

        os.environ.setdefault("E2E_QA_HTTP_TIMEOUT", "600")
        res = asyncio.run(probe([r for r in args.readers.split(",") if r]))
        log = json.load(open(PROBE_LOG)) if PROBE_LOG.exists() else {"attempts": []}
        log["attempts"].append({"ts": time.strftime("%Y-%m-%d %H:%M %Z"), "results": res})
        json.dump(log, open(PROBE_LOG, "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    readers = [r for r in args.readers.split(",") if r]
    res = build(readers, args.pilot)
    bad = res["missing"] + checks(res["recs"], readers) + replay_checks(res["recs"])
    if bad:
        raise SystemExit("v8.1 queue refused:\n  " + "\n  ".join(bad[:20]))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"readers": readers, "judge_check": f"A7p1j@{BASE}", "pilot": args.pilot, "seed": V81_SEED, "cells": {}}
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
