"""prereg v9: prompt P3, the queue (Super with P1s and P3, and a P1 drift check), and the report's choice rule."""

import json
import re

from benchmarks.qa import e2e_qa
from benchmarks.qa.prompts import ANSWER_INSTRUCTIONS, ANSWER_PROMPTS
from tests.benchmarks.test_v81 import _v7_dir


def test_p3_keeps_dont_know_for_facts_and_drops_it_for_advice():
    p3 = ANSWER_INSTRUCTIONS["p3"]
    assert "If the memories do not contain the answer, say that you don't know." in p3
    assert "do not say that you don't know" in p3 and "name every item" in p3
    assert not re.search(r"eval|test|judge|benchmark|score|rubric", ANSWER_PROMPTS["p3"], re.I)
    assert ANSWER_PROMPTS["p3"].count("{memories}") == 1 and ANSWER_PROMPTS["p3"].endswith("Answer:")
    assert "A7p3" in e2e_qa.LENIENT_ARMS and {"A7p1s", "A7p1r"} <= e2e_qa.LENIENT_ARMS


def test_v9_queue_is_v7s_rows_with_two_prompts_and_a_drift_check(tmp_path):
    from benchmarks.qa.v8_build import checks
    from benchmarks.qa.v9_build import build

    src = _v7_dir(tmp_path)
    recs = build(pilot=False, src=src)["recs"]
    assert not checks(recs, ["super"], src=src)
    assert {r["arm"] for r in recs["lme"]} == {"A7p1s@super", "D8p1s@super", "A7p3@super", "D8p3@super",
                                                "A7p1r@super"}
    assert {r["arm"] for r in recs["locomo"]} == {"A7p1s@super", "A7p3@super", "A7p1r@super"}
    for bench, n in (("locomo", 40), ("lme", 20)):
        drift = [r for r in recs[bench] if r["arm"] == "A7p1r@super"]
        assert len(drift) == n and {r["prompt"] for r in drift} == {"p1"}
    assert all(r["prompt"] == r["arm"].split("@")[0][2:] for b in recs.values() for r in b
               if not r["arm"].startswith("A7p1r"))
    assert not any("replay_response" in r for b in recs.values() for r in b)
    pilot = build(pilot=True, src=src)["recs"]
    assert len(pilot["locomo"]) == 9 and len(pilot["lme"]) == 15


def _run(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / "answers_live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_v9_report_prefers_p1s_on_a_tie_and_needs_every_cell(tmp_path):
    from benchmarks.qa import v9_report

    def rows(arm, bench, n, ok, key):
        return [{"arm": f"{arm}@super", "bench": bench, "qid": f"{bench}{i}", "category": "c", "response": "r",
                 key: i < ok} for i in range(n)]

    base = _run(tmp_path / "base", rows("A7p1", "locomo", 347, 280, "j_strict") + rows("A7p1", "lme", 150, 120, "j")
                + rows("D8p1", "lme", 125, 120, "j"))
    new = []
    for p in ("p1s", "p3"):  # both gain about +10 on both benchmarks and keep the guard
        new += rows(f"A7{p}", "locomo", 347, 315, "j_strict") + rows(f"A7{p}", "lme", 150, 135, "j")
        new += rows(f"D8{p}", "lme", 125, 120, "j")
    new += rows("A7p1r", "locomo", 40, 40, "j_strict") + rows("A7p1r", "lme", 20, 20, "j")
    lines, verdict, complete, stop, drift_ok = v9_report.report(_run(tmp_path / "v9", new), base)
    assert complete and not stop and drift_ok
    assert verdict["B25 p1s"] == verdict["B25 p3"] == "pass" and verdict["B27"] == "p1s"
    partial = _run(tmp_path / "partial", [r for r in new if not r["arm"].startswith("D8p3")])
    assert "B27" not in v9_report.report(partial, base)[1]
