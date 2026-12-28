"""
prereg v8.1 report: v8's bars B22-B24 on the readers NIM still serves, and the judge check.

    python -m benchmarks.qa.v81_report --run benchmarks/qa/runs/v81ans [--final]

U·P1 (Ultra, P1) is v7's A7·P1 and D8·P1 answers. The judge check (A7p1j) is v7's Ultra responses judged
again: if fewer than 90% of verdicts agree with v7's, U·P1 is judged again in full before any bar is scored.
--final writes eval_plan/results-v8.1.md and prints RESULTS: ok when every bar has a verdict.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.qa.v8_report import V7ANS, report  # noqa: E402

DRIFT_ARM, DRIFT_LABEL = "A7p1j", "Judge check (v7's U·P1 responses judged again)"


def report_v81(run: Path, v7_run: Path = V7ANS) -> tuple:
    lines, verdict, complete, stop, drift_ok = report(run, v7_run, drift_arm=DRIFT_ARM, drift_label=DRIFT_LABEL)
    lines = [ln.replace("re-answer U·P1", "re-judge U·P1") for ln in lines]
    return lines, verdict, complete, stop, drift_ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--v7", default=str(V7ANS))
    args = ap.parse_args()
    lines, verdict, complete, stop, drift_ok = report_v81(Path(args.run), Path(args.v7))
    print("\n".join(lines))
    for s in stop:
        print(f"STOP: {s}")
    if args.final:
        if not complete or "B24" not in verdict or drift_ok is None:
            raise SystemExit("RESULTS: incomplete (cells or bars pending)")
        path = ROOT / "benchmarks" / "qa" / "eval_plan" / "results-v8.1.md"
        path.write_text("# Results, prereg v8.1 (the answer model, on the readers NIM still serves)\n\n"
                        "<!-- takeaways: written by hand -->\n\n" + "\n".join(lines) + "\n")
        print(f"RESULTS: ok ({', '.join(f'{k} {v}' for k, v in sorted(verdict.items()))}; judge check "
              f"{'ok' if drift_ok else 're-judge U·P1'}) -> {path}")


if __name__ == "__main__":
    main()
