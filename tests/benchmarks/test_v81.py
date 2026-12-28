"""prereg v8.1: a stop that retrying cannot fix ends answer-loop, replay judges without a reader, and the queue."""

import asyncio
import json

import pytest

from benchmarks.qa import e2e_qa
from benchmarks.qa.e2e_qa import Ledger, answer_one, fatal_stop


@pytest.mark.parametrize("reason,fatal", [
    (None, False),
    ("LLM error after retries: RuntimeError: HTTP 404: function not found", True),
    ("LLM error after retries: RuntimeError: HTTP 410: Gone", True),
    ("LLM error after retries: RuntimeError: HTTP 429: slow down", False),
    ("LLM error after retries: RuntimeError: HTTP 504: ", False),
    ("LLM error after retries: ReadTimeout: ", False),
    ("budget cap reached: $1.00 >= $1.00", True),
])
def test_fatal_stop(reason, fatal):
    assert fatal_stop(reason) is fatal


def test_replay_is_judged_and_calls_no_reader(tmp_path, monkeypatch):
    calls = []

    async def fake_llm_call(prompt, *, system, effort, max_tokens, stub, model=None):
        calls.append(model)
        return "yes", {"in": 1, "cached": 0, "out": 1, "reasoning": 0}

    monkeypatch.setattr(e2e_qa, "llm_call", fake_llm_call)
    rec = {"arm": "A7p1j@ultra", "bench": "lme", "qid": "q1", "category": "multi-session", "abstention": False,
           "question": "How many?", "answer": "3", "context": "(2023-05-01) three", "date_line": "", "prompt": "p1",
           "reader": "ultra", "replay_response": "Three."}
    ledger = Ledger(tmp_path / "ledger.jsonl", 1.0)
    res = asyncio.run(answer_one(rec, ledger, stub=False, sem=asyncio.Semaphore(2)))
    assert res["response"] == "Three." and res["j"] is True
    assert e2e_qa.READERS["ultra"] not in calls  # only the judge was called
    kinds = [json.loads(x)["call"] for x in open(tmp_path / "ledger.jsonl")]
    assert "replay" in kinds and "answer" not in kinds


def _v7_dir(tmp_path):
    ctx = {"locomo": [], "lme": []}
    ans = []
    for bench, cats in (("locomo", ("single-hop", "temporal")), ("lme", ("multi-session", "temporal-reasoning"))):
        for i in range(60):
            q = f"{bench}-{i:02d}"
            row = {"qid": q, "bench": bench, "category": cats[i % 2], "context": f"ctx {q}", "question": f"q {q}?",
                   "date_line": "", "answer": f"gold {q}", "abstention": False, "arm": "A7p1@ultra"}
            ctx[bench].append(row)
            ans.append({"arm": "A7p1@ultra", "bench": bench, "qid": q, "response": f"said {q}"})
            if bench == "lme" and i < 10:
                ctx[bench].append({**row, "arm": "D8p1@ultra", "abstention": True, "answer": "not there"})
    for bench, rows in ctx.items():
        (tmp_path / f"contexts_{bench}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "answers_live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ans))
    return tmp_path


def test_v81_queue_pairs_replays_with_v7_and_keeps_readers_clean(tmp_path):
    from benchmarks.qa.v8_build import checks
    from benchmarks.qa.v81_build import build, replay_checks

    src = _v7_dir(tmp_path)
    res = build(["kimi", "glm"], pilot=False, src=src)
    recs = res["recs"]
    assert not checks(recs, ["kimi", "glm"], src=src) and not replay_checks(recs, src=src)
    for bench, n in (("locomo", 40), ("lme", 20)):
        judged = [r for r in recs[bench] if r["arm"] == "A7p1j@ultra"]
        assert len(judged) == n and all(r["replay_response"] == f"said {r['qid']}" for r in judged)
    assert {r["arm"] for r in recs["lme"]} == {"A7p1j@ultra", "A7p1@kimi", "D8p1@kimi", "A7p1@glm", "D8p1@glm"}
    assert not any("replay_response" in r for r in recs["lme"] if not r["arm"].startswith("A7p1j@"))


def test_v81_report_uses_the_judge_check_and_lists_reader_arms():
    from benchmarks.qa.v8_report import arms_in, label

    cells = {("lme", "A7p1", "ultra"): {}, ("lme", "A7p1j", "ultra"): {}, ("lme", "A7p1", "glm"): {},
             ("lme", "A7p1", "minimax"): {}}
    assert arms_in(cells) == [("A7p1", "D8p1", "glm"), ("A7p1", "D8p1", "minimax")]
    assert label("A7p1", "glm") == "glm·P1"
    assert "glm" in e2e_qa.READERS


def test_v81_reader_is_nemotron_super():
    """Amended 2026-12-25: the one reader arm is NVIDIA-hosted Nemotron 3.5 Super; Ultra is probed only."""
    from benchmarks.qa import v81_build

    assert v81_build.READERS_V81 == ("super",)
    assert v81_build.PROBE_READERS == ("ultra", "super")
    assert e2e_qa.READERS["super"] == "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
