"""
prereg v9 report (a prompt for Nemotron 3.5 Super): bars B25-B27, the drift check, and what is reported
without a bar.

    python -m benchmarks.qa.v9_report --run benchmarks/qa/runs/v9ans [--final]

NS·P1 (the baseline) is v8.1's A7p1@super and D8p1@super answers. --final writes eval_plan/results-v9.md and
prints RESULTS: ok when every bar has a verdict.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.v5_report import acc, fmt, fmtd, load, paired  # noqa: E402
from benchmarks.qa.v7_report import gain_verdict, refuses  # noqa: E402
from benchmarks.qa.v8_report import answer_times  # noqa: E402

RUNS = ROOT / "benchmarks" / "qa" / "runs"
V81ANS = RUNS / "v81ans"
READER = "super"
METRIC = {"locomo": "j_strict", "lme": "j"}
PROMPTS = ("p1s", "p3")
EXPECTED = {("locomo", "A7p1s"): 347, ("locomo", "A7p3"): 347, ("locomo", "A7p1r"): 40,
            ("lme", "A7p1s"): 150, ("lme", "A7p3"): 150, ("lme", "A7p1r"): 20,
            ("lme", "D8p1s"): 125, ("lme", "D8p3"): 125}
BASE = {("locomo", "A7p1"): 347, ("lme", "A7p1"): 150, ("lme", "D8p1"): 125}


def _pct(xs, q):
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def report(run: Path, base_run: Path = V81ANS) -> tuple:
    cells = {(b, a): rows for (b, a, r), rows in load(run).items() if r == READER}
    for (b, a, r), rows in load(base_run).items():
        if r == READER and (b, a) in BASE:
            cells[(b, a)] = rows
    times = {**{a: v for (a, r), v in answer_times(base_run).items() if r == READER and a in ("A7p1", "D8p1")},
             **{a: v for (a, r), v in answer_times(run).items() if r == READER}}
    complete = all(len(cells.get(k, {})) >= n for k, n in {**EXPECTED, **BASE}.items())

    def cell(b, a):
        return cells.get((b, a), {})

    lines = [f"Reader: **Nemotron 3.5 Super** ({READER}), thinking on. NS·P1 rows are v8.1's answers "
             "(same contexts, reader and judges).", "", "## Cells", "",
             "| Bench | Arm | J-strict | J-lenient | J (LME) | refuses | median chars | answer s (p50 / p95) | unparsed |",
             "|---|---|---|---|---|---|---|---|---|"]
    stop = []
    for (bench, arm), rows in sorted(cells.items()):
        rs = list(rows.values())
        cs = {k: acc(rs, k) for k in ("j_strict", "j_lenient", "j")}
        unp = sum(c["unparsed"] for c in cs.values() if c)
        nj = sum(c["n"] for c in cs.values() if c)
        if nj and unp / nj > 0.02 and (bench, arm) not in BASE:
            stop.append(f"{bench}/{arm}: {unp}/{nj} unparsed judge verdicts (> 2%)")
        ref = sum(refuses(r.get("response")) for r in rs)
        chars = statistics.median(len(r.get("response") or "") for r in rs) if rs else 0
        t = times.get(arm) or []
        ts = f"{_pct(t, 0.5):.0f} / {_pct(t, 0.95):.0f}" if t else "—"
        lines.append(f"| {bench} | {arm} | {fmt(cs['j_strict'])} | {fmt(cs['j_lenient'])} | {fmt(cs['j'])} | "
                     f"{ref} of {len(rs)} | {chars:.0f} | {ts} | {unp} |")

    b25 = {p: {b: paired(cell(b, "A7p1"), cell(b, f"A7{p}"), METRIC[b]) for b in ("locomo", "lme")} for p in PROMPTS}
    b26 = {p: paired(cell("lme", "D8p1"), cell("lme", f"D8{p}"), "j") for p in PROMPTS}
    verdict = {}
    for p in PROMPTS:
        if complete and all(b25[p].values()):
            verdict[f"B25 {p}"] = gain_verdict(b25[p])
        if complete and b26[p]:
            verdict[f"B26 {p}"] = "pass" if b26[p]["diff"] >= -0.05 else "miss"
    choice, d = None, None
    if complete and len(verdict) == 2 * len(PROMPTS):
        ok = [p for p in PROMPTS if verdict[f"B25 {p}"] == "pass" and verdict[f"B26 {p}"] == "pass"]
        if len(ok) == 2:
            d = paired(cell("lme", "A7p1s"), cell("lme", "A7p3"), "j")  # p3 - p1s
            choice = "p1s" if d["lo"] <= 0 <= d["hi"] else ("p3" if d["diff"] > 0 else "p1s")
        else:
            choice = ok[0] if ok else "p1"
        verdict["B27"] = choice
    drift = {}
    for b in ("locomo", "lme"):
        a, r = cell(b, "A7p1"), cell(b, "A7p1r")
        both = [q for q in r if q in a and METRIC[b] in r[q] and METRIC[b] in a[q]]
        if both:
            agree = sum(bool(r[q][METRIC[b]]) == bool(a[q][METRIC[b]]) for q in both)
            drift[b] = {"agree": agree / len(both), "n": len(both)}
    drift_ok = all(v["agree"] >= 0.9 for v in drift.values()) if drift else None

    lines += ["", "## Bars", "", "| Bar | Result | Verdict |", "|---|---|---|"]
    for p in PROMPTS:
        lines.append(f"| B25 NS·{p.upper()} − NS·P1 | LoCoMo-dev J-strict {fmtd(b25[p]['locomo'])}; LME-dev J "
                     f"{fmtd(b25[p]['lme'])} | {verdict.get(f'B25 {p}', 'pending')} |")
    for p in PROMPTS:
        lines.append(f"| B26 D8·{p.upper()} − D8·P1 (declined) | LME-dev {fmtd(b26[p])} | "
                     f"{verdict.get(f'B26 {p}', 'pending')} |")
    lines.append("| B27 choice | " + (f"P3 − P1s on LME-dev J {fmtd(d)}" if d else "—")
                 + f" | {('prompt = ' + choice) if choice else 'pending'} |")
    lines.append("| Drift (NS·P1r vs v8.1's NS·P1) | " + "; ".join(f"{b} {100 * v['agree']:.0f}% of {v['n']}"
                                                               for b, v in drift.items())
                 + f" | {'ok' if drift_ok else ('re-answer NS·P1' if drift_ok is False else 'pending')} |")

    arms = ("A7p1", "A7p1s", "A7p3")
    lines += ["", "## Reported, no bar", "", "| Bench | Category | NS·P1 | NS·P1s | NS·P3 |", "|---|---|---|---|---|"]
    for b in ("locomo", "lme"):
        by = defaultdict(lambda: defaultdict(list))
        for arm in arms:
            for r in cell(b, arm).values():
                by[r.get("category")][arm].append(r)
        for c in sorted(by, key=str):
            lines.append(f"| {b} | {c} | " + " | ".join(fmt(acc(by[c][a], METRIC[b])) for a in arms) + " |")
    lines += ["", "| LoCoMo J-lenient | NS·P1 | NS·P1s | NS·P3 |", "|---|---|---|---|",
              "| all | " + " | ".join(fmt(acc(list(cell("locomo", a).values()), "j_lenient")) for a in arms) + " |"]
    return lines, verdict, complete, stop, drift_ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--base", default=str(V81ANS))
    args = ap.parse_args()
    lines, verdict, complete, stop, drift_ok = report(Path(args.run), Path(args.base))
    print("\n".join(lines))
    for s in stop:
        print(f"STOP: {s}")
    if args.final:
        if not complete or "B27" not in verdict or drift_ok is None:
            raise SystemExit("RESULTS: incomplete (cells or bars pending)")
        path = ROOT / "benchmarks" / "qa" / "eval_plan" / "results-v9.md"
        path.write_text("# Results, prereg v9 (a prompt for Nemotron 3.5 Super)\n\n"
                        "<!-- takeaways: written by hand -->\n\n" + "\n".join(lines) + "\n")
        print(f"RESULTS: ok ({', '.join(f'{k} {v}' for k, v in sorted(verdict.items()))}; drift "
              f"{'ok' if drift_ok else 're-answer NS·P1'}) -> {path}")


if __name__ == "__main__":
    main()
