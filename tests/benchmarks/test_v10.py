"""prereg v10: the observer-swap queue (A7s, D7s, drift), its excerpt-identity checks, and the report's bars."""

import json

import pytest

from benchmarks.qa import e2e_qa, v10_build
from benchmarks.qa.v6_build import LOG_SEP

LOG_HEAD = "Observation log (oldest first):\n"


def _write(path, name, rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(v10_build, "PROMPT", "p3")
    monkeypatch.setattr(v10_build, "EXPECTED", 60)
    monkeypatch.setattr(v10_build, "DRIFT", 10)
    monkeypatch.setattr(v10_build, "EXPECTED_H", 30)


def _dirs(tmp_path, break_one=False):
    """v6's A3g, v7's A7p1@ultra and v10's A7/D7 rows for 60 dev questions (30 per dev conversation)."""
    v6, v7, v10 = [], [], []
    for i in range(60):
        g = ("conv-48", "conv-49")[i % 2]
        q = f"{g}-{i:02d}"
        base = {"qid": q, "bench": "locomo", "group": g, "category": ("single-hop", "temporal")[i % 2],
                "question": f"q {q}?", "date_line": "", "answer": f"gold {q}", "abstention": False}
        v6.append({**base, "arm": "A3g", "context": f"excerpts {q}"})
        v7.append({**base, "arm": "A7p1@ultra", "context": f"{LOG_HEAD}ultra log {g}{LOG_SEP}excerpts {q}"})
        other = "conv-49" if g == "conv-48" else "conv-48"
        tail = "changed" if break_one and i == 0 else f"excerpts {q}"
        v10.append({**base, "arm": "A7", "context": f"{LOG_HEAD}super log {g}{LOG_SEP}{tail}"})
        v10.append({**base, "arm": "D7", "context": f"{LOG_HEAD}super log {other}{LOG_SEP}excerpts {q}"})
    return (_write(tmp_path / "v10", "contexts_locomo.jsonl", v10), _write(tmp_path / "v6", "contexts_locomo.jsonl", v6),
            _write(tmp_path / "v7", "contexts_locomo.jsonl", v7))


def test_v10_queue_reads_super_logs_with_v6_excerpts_and_one_prompt(tmp_path, small):
    src, v6, v7 = _dirs(tmp_path)
    res = v10_build.build(pilot=False, src=src, v6=v6, v7src=v7)
    assert not res["missing"]
    recs = res["recs"]["locomo"]
    assert {r["arm"] for r in recs} == {"A7sp3@super", "D7sp3@super", "A7p3r@super"}
    assert {r["prompt"] for r in recs} == {"p3"} and {r["reader"] for r in recs} == {"super"}
    drift = [r for r in recs if r["arm"] == "A7p3r@super"]
    assert len(drift) == 10 and all("ultra log" in r["context"] for r in drift), "drift re-answers Ultra's log"
    a7s = [r for r in recs if r["arm"] == "A7sp3@super"]
    assert len(a7s) == 60 and all(f"super log {r['group']}" in r["context"] for r in a7s)
    assert all(f"super log {r['group']}" not in r["context"] for r in recs if r["arm"] == "D7sp3@super")
    assert {"A7sp3", "A7p3r"} <= e2e_qa.LENIENT_ARMS and "D7sp3" not in e2e_qa.LENIENT_ARMS
    pilot = v10_build.build(pilot=True, src=src, v6=v6, v7src=v7)["recs"]["locomo"]
    assert len(pilot) == 9


def test_v10_refuses_rows_whose_excerpts_differ_and_needs_the_prompt(tmp_path, small, monkeypatch):
    src, v6, v7 = _dirs(tmp_path, break_one=True)
    missing = v10_build.build(pilot=False, src=src, v6=v6, v7src=v7)["missing"]
    assert any("excerpts differ from v6's A3g" in m for m in missing)
    monkeypatch.setattr(v10_build, "PROMPT", None)
    with pytest.raises(SystemExit, match="v9's B27"):
        v10_build.build(pilot=False, src=src, v6=v6, v7src=v7)


def test_final_answer_takes_the_conclusion_not_the_reasoning():
    from benchmarks.qa.v10_build import final_answer

    marked = "Relevant: she said four months.\nShe got it in May.\n\n**Answer:** Four months."
    assert final_answer(marked) == "Four months."
    two = "Answer: draft\nmore reasoning\nFinal answer: Paris"
    assert final_answer(two) == "Paris", "the last marker wins"
    unmarked = "Step one: the memories say X.\n\nShe adopted Luna from a shelter."
    assert final_answer(unmarked) == "She adopted Luna from a shelter.", "no marker: the last paragraph"
    assert final_answer("France") == "France" and final_answer("") == ""
    listed = "Reasoning.\n\nAnswer:\n1. Zelda\n2. Overcooked 2"
    assert final_answer(listed) == "1. Zelda\n2. Overcooked 2", "a list after the marker stays whole"


def test_v10_finals_replay_the_extracted_answer_judged_lenient_only(tmp_path, small):
    base = {"bench": "locomo", "group": "conv-48", "category": "single-hop", "question": "q?", "date_line": "",
            "answer": "gold", "abstention": False, "context": "ctx", "reader": "super", "prompt": "p3"}
    for name, arm, qids in (("run", "A7sp3", ["q1"]), ("base", "A7p3", ["q1", "q2"])):
        d = tmp_path / name
        _write(d, "contexts_locomo.jsonl", [{**base, "qid": q, "arm": f"{arm}@super"} for q in qids])
        _write(d, "answers_live.jsonl", [{"arm": f"{arm}@super", "bench": "locomo", "qid": q,
                                         "response": "Long reasoning about gold.\n\nAnswer: not gold"} for q in qids])
    out = v10_build.finals(tmp_path / "run", tmp_path / "base")
    assert {r["arm"] for r in out} == {"A7sp3f@super", "A7p3f@super"}
    assert {r["qid"] for r in out} == {"q1"}, "the baseline's finals cover the run's own questions only (pilot: 3)"
    assert all(r["replay_response"] == "not gold" and r["question"] == "q?" for r in out)
    assert {"A7sp3f", "A7p3f"} <= e2e_qa.LENIENT_ONLY_ARMS <= e2e_qa.LENIENT_ARMS
    assert v10_build.finals(tmp_path / "run", None)[0]["arm"] == "A7sp3f@super"


def test_v10_report_gates_stage_two_and_calls_a_ci_overlap_on_par(tmp_path, small):
    from benchmarks.qa import v10_report

    def rows(arm, n, ok_lenient, ok_strict=None, start=0):
        ok_strict = ok_lenient if ok_strict is None else ok_strict
        return [{"arm": f"{arm}@super", "bench": "locomo", "qid": f"q{start + i}", "category": "c", "response": "r",
                 "j_lenient": i < ok_lenient, "j_strict": i < ok_strict} for i in range(n)]

    base = _write(tmp_path / "base", "answers_live.jsonl", rows("A7p3", 60, 58, 52))
    stage1 = rows("D7sp3", 60, 30, 30) + rows("A7p3r", 10, 10) + rows("A7p3f", 60, 57)
    run = _write(tmp_path / "run", "answers_live.jsonl", rows("A7sp3", 60, 59, 52) + rows("A7sp3f", 60, 58) + stage1)
    cache = tmp_path / "obs" / "ingest_cache" / "locomo"
    cache.mkdir(parents=True)
    for g, calls in (("conv-48", 47), ("conv-49", 50)):
        (cache / f"{g}.obs.done").write_text(json.dumps({"ingest_s": 600, "facts": 300, "llm": {"calls": calls}}))
    lines, verdict, complete, stop, drift_ok = v10_report.report(run, base=base, obs_src=tmp_path / "obs")
    assert complete and not stop and drift_ok
    assert verdict == {"B28": "pass", "B29": "pass", "B30": "pass", "B31": "pass"}
    assert any("may run once the owner approves" in l for l in lines)
    held = _write(tmp_path / "held", "answers_live.jsonl",
                  rows("A7sp3f", 30, 28, start=100) + rows("A7sp3", 30, 29, 25, start=100))
    verdict = v10_report.report(run, held, base=base, obs_src=tmp_path / "obs")[1]
    assert verdict["B32"] == "on par", "86 of 90 final answers (95.6): the CI reaches below 93.6"
    weak = _write(tmp_path / "weak", "answers_live.jsonl",
                  rows("A7sp3", 60, 59, 45) + rows("A7sp3f", 60, 52) + stage1)
    verdict = v10_report.report(weak, base=base, obs_src=tmp_path / "obs")[1]
    assert verdict["B28"] == "miss" and verdict["B29"] == "miss", "strict −11.7 and 86.7 on final answers"
