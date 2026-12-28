"""
prereg v10 report (Nemotron 3.5 Super as observer, then LoCoMo's held-out run): bars B28-B31, the drift check,
and, once stage 2 has run, B32 with the full-set and held-out scores side by side.

    python -m benchmarks.qa.v10_report --run benchmarks/qa/runs/v10ans [--heldout benchmarks/qa/runs/v10hans] [--final]

The baseline NS·P★ on A7 (Ultra's logs) is v9's A7<P>@super answers, or v8.1's A7p1@super for P1. --final writes
eval_plan/results-v10.md and prints RESULTS: ok when every bar of the stages run has a verdict.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.v5_report import acc, fmt, fmtd, load, paired  # noqa: E402
from benchmarks.qa.v7_report import refuses  # noqa: E402
from benchmarks.qa.v8_report import answer_times  # noqa: E402
from benchmarks.qa import v10_build  # noqa: E402
from benchmarks.qa.v10_build import READER, prompt  # noqa: E402

RUNS = ROOT / "benchmarks" / "qa" / "runs"
PUBLISHED = 93.6  # Agent Zero Memory, LoCoMo J (self-reported, other answer model)
ULTRA_CALLS = 94  # v6's observer on conv-48 and conv-49 (46 + 48)


def base_run(p: str) -> Path:
    return RUNS / ("v81ans" if p == "p1" else "v9ans")


def observer_health(src: Path | None = None) -> dict:
    """B30 from the observer caches of the two dev logs."""
    from benchmarks.qa.e2e_qa import LOCOMO_DEV, _safe

    src = src or v10_build.SRC
    tot, per = defaultdict(float), {}
    for g in LOCOMO_DEV:
        done = src / "ingest_cache" / "locomo" / f"{_safe(g)}.obs.done"
        if not done.exists():
            continue
        d = json.loads(done.read_text())
        llm = d.get("llm", {})
        per[g] = {"calls": llm.get("calls", 0), "observations": d.get("facts"), "ingest_s": d.get("ingest_s")}
        for k in ("calls", "json_failed", "thinking", "empty", "retries", "prompt_tokens", "completion_tokens"):
            tot[k] += int(llm.get(k, 0) or 0)
        tot["ingest_s"] += float(d.get("ingest_s") or 0)
    complete = len(per) == len(LOCOMO_DEV)
    ok = None
    if complete and tot["calls"]:
        ok = (not tot["thinking"] and tot["json_failed"] / tot["calls"] <= 0.01
              and all(v["observations"] for v in per.values())
              and 0.5 * ULTRA_CALLS <= tot["calls"] <= 2 * ULTRA_CALLS)
    return {"total": dict(tot), "per": per, "ok": ok}


def _pct(xs, q):
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def report(run: Path, held: Path | None = None, base: Path | None = None, obs_src: Path | None = None) -> tuple:
    p = prompt()
    base = base or base_run(p)
    EXPECTED, DRIFT, EXPECTED_H = v10_build.EXPECTED, v10_build.DRIFT, v10_build.EXPECTED_H
    cells = {a: rows for (b, a, r), rows in load(run).items() if r == READER and b == "locomo"}
    cells["A7"] = next((rows for (b, a, r), rows in load(base).items() if (b, a, r) == ("locomo", f"A7{p}", READER)), {})
    a7s, d7s, drift_arm = f"A7s{p}", f"D7s{p}", f"A7{p}r"
    a7sf, a7f = f"{a7s}f", f"A7{p}f"  # final answers (v10_build.final_answer), Mem0's lenient judge only
    want = {"A7": EXPECTED, a7s: EXPECTED, d7s: EXPECTED, drift_arm: DRIFT, a7sf: EXPECTED, a7f: EXPECTED}
    complete = all(len(cells.get(a, {})) >= n for a, n in want.items())
    times = {a: v for (a, r), v in answer_times(run).items() if r == READER}

    lines = [f"Reader and observer: **Nemotron 3.5 Super** ({READER}); prompt P★ = **{p.upper()}** (v9's B27). "
             f"NS·{p.upper()} on A7 (Ultra's logs) is {base.name}'s answers: same reader, prompt, excerpts and judges.",
             "", "## Cells (LoCoMo-dev)", "",
             "| Arm | J-strict | J-lenient | refuses | median chars | answer s (p50 / p95) | unparsed |",
             "|---|---|---|---|---|---|---|"]
    stop = []
    for arm in ("A7", a7s, d7s, drift_arm, a7f, a7sf):
        rs = list(cells.get(arm, {}).values())
        cs = {k: acc(rs, k) for k in ("j_strict", "j_lenient")}
        unp = sum(c["unparsed"] for c in cs.values() if c)
        nj = sum(c["n"] for c in cs.values() if c)
        if nj and unp / nj > 0.02 and arm != "A7":
            stop.append(f"locomo/{arm}: {unp}/{nj} unparsed judge verdicts (> 2%)")
        chars = statistics.median(len(r.get("response") or "") for r in rs) if rs else 0  # finals: the extract
        t = times.get(arm) or []
        ts = f"{_pct(t, 0.5):.0f} / {_pct(t, 0.95):.0f}" if t else "—"
        lines.append(f"| {arm} | {fmt(cs['j_strict'])} | {fmt(cs['j_lenient'])} | "
                     f"{sum(refuses(r.get('response')) for r in rs)} of {len(rs)} | {chars:.0f} | {ts} | {unp} |")

    obs = observer_health(obs_src)
    b28 = paired(cells.get("A7", {}), cells.get(a7s, {}), "j_strict")
    s29 = acc(list(cells.get(a7sf, {}).values()), "j_lenient")
    b31 = paired(cells.get(d7s, {}), cells.get(a7s, {}), "j_strict")  # A7s - D7s
    verdict = {}
    if complete:
        verdict["B28"] = "pass" if b28 and b28["diff"] >= -0.02 else "miss"
        verdict["B29"] = "pass" if s29 and 100 * s29["acc"] >= 95.0 else "miss"
        verdict["B31"] = "pass" if b31 and b31["diff"] >= 0.05 and b31["lo"] > 0 else "miss"
    if obs["ok"] is not None:
        verdict["B30"] = "pass" if obs["ok"] else "miss"
    a, r = cells.get("A7", {}), cells.get(drift_arm, {})
    both = [q for q in r if q in a and "j_strict" in r[q] and "j_strict" in a[q]]
    drift = {"agree": sum(bool(r[q]["j_strict"]) == bool(a[q]["j_strict"]) for q in both) / len(both),
             "n": len(both)} if both else None
    drift_ok = drift["agree"] >= 0.9 if drift else None
    stage2 = all(verdict.get(b) == "pass" for b in ("B28", "B29", "B30", "B31")) and bool(drift_ok)

    t = obs["total"]
    lines += ["", "## Bars, stage 1", "", "| Bar | Result | Verdict |", "|---|---|---|",
              f"| B28 Super's logs − Ultra's logs | LoCoMo-dev J-strict {fmtd(b28)} | {verdict.get('B28', 'pending')} |",
              f"| B29 NS·{p.upper()} on A7s, final answer | LoCoMo-dev J-lenient {fmt(s29)} (bar ≥ 95.0) | "
              f"{verdict.get('B29', 'pending')} |",
              f"| B30 observer | {int(t.get('calls', 0))} calls (Ultra {ULTRA_CALLS}); {int(t.get('json_failed', 0))} "
              f"unparseable; {int(t.get('thinking', 0))} with thinking; observations per log "
              + ", ".join(f"{g} {v['observations']}" for g, v in obs["per"].items()) + f" | {verdict.get('B30', 'pending')} |",
              f"| B31 A7s − D7s (decoy) | LoCoMo-dev J-strict {fmtd(b31)} | {verdict.get('B31', 'pending')} |",
              f"| Drift (NS·{p.upper()}r vs {base.name}) | " + (f"{100 * drift['agree']:.0f}% of {drift['n']}" if drift else "—")
              + f" | {'ok' if drift_ok else ('re-answer the baseline' if drift_ok is False else 'pending')} |",
              "", f"**Stage 2:** {'may run once the owner approves' if stage2 else 'does not run' if complete else 'pending'}."]

    lines += ["", "## Reported, no bar (stage 1)", "",
              f"- **Final answer vs whole response, J-lenient:** Ultra's log {fmt(acc(list(cells.get(a7f, {}).values()), 'j_lenient'))}"
              f" vs {fmt(acc(list(cells.get('A7', {}).values()), 'j_lenient'))}; Super's log {fmt(s29)} vs "
              f"{fmt(acc(list(cells.get(a7s, {}).values()), 'j_lenient'))}.",
              "", "J-strict per category:", "", "| Category | NS on A7 (Ultra's log) | NS on A7s (Super's log) |",
              "|---|---|---|"]
    by = defaultdict(lambda: defaultdict(list))
    for arm in ("A7", a7s):
        for row in cells.get(arm, {}).values():
            by[row.get("category")][arm].append(row)
    for c in sorted(by, key=str):
        lines.append(f"| {c} | {fmt(acc(by[c]['A7'], 'j_strict'))} | {fmt(acc(by[c][a7s], 'j_strict'))} |")
    lines += ["", f"Observer cost: {int(t.get('prompt_tokens', 0)):,} prompt and {int(t.get('completion_tokens', 0)):,} "
              f"output tokens, {int(t.get('retries', 0))} retries, {t.get('ingest_s', 0) / 60:.0f} min of ingest."]

    if held is not None:
        hc = load(held)
        h = next((rows for (b, a2, r2), rows in hc.items() if (b, a2, r2) == ("locomo", a7sf, READER)), {})
        hs = next((rows for (b, a2, r2), rows in hc.items() if (b, a2, r2) == ("locomo", a7s, READER)), {})
        full, full_s = {**cells.get(a7sf, {}), **h}, {**cells.get(a7s, {}), **hs}
        sf, sh = acc(list(full.values()), "j_lenient"), acc(list(h.values()), "j_lenient")
        if len(h) >= EXPECTED_H and len(full) >= EXPECTED + EXPECTED_H:
            verdict["B32"] = ("pass" if sf["lo"] * 100 > PUBLISHED else "on par" if sf["acc"] * 100 > PUBLISHED
                              else "miss")
        lines += ["", "## Stage 2: LoCoMo, frozen setup", "",
                  "| Set | J-lenient, final answer | J-strict, whole response |", "|---|---|---|",
                  f"| All 10 conversations | {fmt(sf)} | {fmt(acc(list(full_s.values()), 'j_strict'))} |",
                  f"| 8 held-out conversations | {fmt(sh)} | {fmt(acc(list(hs.values()), 'j_strict'))} |",
                  f"| 2 dev conversations | {fmt(s29)} | {fmt(acc(list(cells.get(a7s, {}).values()), 'j_strict'))} |",
                  "", f"| B32 all 10, final-answer J-lenient vs {PUBLISHED} | {fmt(sf)} | {verdict.get('B32', 'pending')} |"]
    return lines, verdict, complete, stop, drift_ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--heldout", default="")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--obs-src", default="", help="dry run only: observer caches from another run (e.g. v6's)")
    args = ap.parse_args()
    held = Path(args.heldout) if args.heldout else None
    if args.final and args.obs_src:
        raise SystemExit("--obs-src is for the dry run; results read runs/v10's observer caches")
    lines, verdict, complete, stop, drift_ok = report(Path(args.run), held,
                                                      obs_src=Path(args.obs_src) if args.obs_src else None)
    print("\n".join(lines))
    for s in stop:
        print(f"STOP: {s}")
    if args.final:
        need = ("B28", "B29", "B30", "B31") + (("B32",) if held else ())
        if not complete or any(b not in verdict for b in need) or drift_ok is None:
            raise SystemExit("RESULTS: incomplete (cells or bars pending)")
        path = ROOT / "benchmarks" / "qa" / "eval_plan" / "results-v10.md"
        path.write_text("# Results, prereg v10 (Nemotron 3.5 Super as observer; LoCoMo held-out run)\n\n"
                        "<!-- takeaways: written by hand -->\n\n" + "\n".join(lines) + "\n")
        print(f"RESULTS: ok ({', '.join(f'{k} {v}' for k, v in sorted(verdict.items()))}) -> {path}")


if __name__ == "__main__":
    main()
