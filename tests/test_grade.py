import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from bench import grade as g
from bench.label import make_labels


def test_extract_number():
    assert g.extract_number("The answer is 1,234.") == "1234"
    assert g.extract_number("x=3 then 7") == "7"
    assert g.extract_number(None) is None


def test_extract_choice():
    assert g.extract_choice("Answer: (C)") == "C"
    assert g.extract_choice("b") == "B"
    assert g.extract_choice("") is None


class NoCall:
    def __getattr__(self, n):
        raise AssertionError("client called")


P = {"id": "p", "source": "gsm8k", "answer": "7", "messages": [{"role": "user", "content": "q"}]}


def test_none_content_fails():
    a = {"id": "p", "tier": "small", "content": None}
    assert g.judge_open({**P, "source": "open"}, a, a, NoCall()) is False


def test_blank_content_fails_without_call():
    for tier in ("small", "large"):
        for c in ("", "  "):
            a = {"id": "p", "tier": tier, "content": c}
            assert g.judge_open({**P, "source": "open"}, a, a, NoCall()) is False


def test_large_reference_passes_without_call():
    a = {"id": "p", "tier": "large", "content": "x"}
    assert g.judge_open({**P, "source": "open"}, a, a, NoCall()) is True


def _judge(word, served="groq/openai/gpt-oss-120b", calls=None):
    def create(**kw):
        if calls is not None:
            calls.append(kw)
        return NS(headers={"x-litellm-model-name": served, "x-litellm-model-api-base": "https://api.groq.com"},
                  parse=lambda: NS(choices=[NS(message=NS(content=word))]))
    return NS(chat=NS(completions=NS(with_raw_response=NS(create=create))))


def test_judge_verdicts():
    a = {"id": "p", "tier": "small", "content": "x"}
    r = {"id": "p", "tier": "large", "content": "y"}
    assert g.judge_open(P, a, r, _judge("TIE")) is True
    assert g.judge_open(P, a, r, _judge("WORSE")) is False


def test_grade_file_resumes(tmp_path):
    pr = tmp_path / "p.jsonl"
    rows = [{**P, "id": f"p{i}", "source": "open", "answer": None} for i in range(2)] + [{**P, "id": "g"}]
    pr.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ans, ref = tmp_path / "a.jsonl", tmp_path / "r.jsonl"
    ans.write_text("".join(json.dumps({"id": i, "tier": "small", "content": "7", "error": None}) + "\n" for i in ("p0", "g", "p1")))
    ref.write_text("".join(json.dumps({"id": i, "tier": "large", "content": "7", "error": None}) + "\n" for i in ("p0", "p1")))
    out = tmp_path / "o.jsonl"
    g.grade_file(str(pr), str(ans), str(ref), str(out), client=_judge("TIE"), sleep=lambda s: None)
    g.grade_file(str(pr), str(ans), str(ref), str(out), client=NoCall(), sleep=lambda s: None)
    got = [json.loads(l) for l in open(out)]
    assert [r["id"] for r in got] == ["p0", "g", "p1"] and all(r["pass"] for r in got)


def test_make_labels():
    def rows(*v):
        return [{"id": "a", "tier": "x", "pass": x} for x in v]
    assert make_labels({"small": rows(False), "medium": rows(True), "large": rows(True)}) == {"a": "medium"}
    assert make_labels({"small": rows(False), "medium": rows(False), "large": rows(False)}) == {"a": "large"}
    assert make_labels({"small": rows(True), "medium": rows(True), "large": rows(True)}) == {"a": "small"}


def _setup(tmp_path, rows):
    pr, ans, ref, out = (tmp_path / n for n in ("p.jsonl", "a.jsonl", "r.jsonl", "o.jsonl"))
    pr.write_text("".join(json.dumps({**P, "id": i, "source": "open", "answer": None}) + "\n" for i, *_ in rows))
    ans.write_text("".join(json.dumps({"id": i, "tier": t, "content": c, "error": None}) + "\n" for i, t, c in rows))
    ref.write_text("".join(json.dumps({"id": i, "tier": "large", "content": "y", "error": None}) + "\n" for i, *_ in rows))
    return str(pr), str(ans), str(ref), str(out)


def _graded(out):
    return {r["id"]: r for r in map(json.loads, open(out))}


def test_grade_file_blank_and_large_branches(tmp_path):
    pr, ans, ref, out = _setup(tmp_path, [("a", "small", None), ("b", "large", ""), ("c", "large", "x")])
    g.grade_file(pr, ans, ref, out, client=NoCall(), sleep=lambda s: None)
    got = _graded(out)
    assert [got[i]["pass"] for i in "abc"] == [False, False, True]


def test_unparseable_verdict_recorded_after_three_runs(tmp_path):
    pr, ans, ref, out = _setup(tmp_path, [("a", "small", "x")])
    for n in range(3):
        g.grade_file(pr, ans, ref, out, client=_judge("???"), sleep=lambda s: None)
        assert Path(out).exists() is False or n == 2 or "a" not in _graded(out)
    assert _graded(out)["a"]["pass"] is False and _graded(out)["a"]["note"] == "judge_unparseable"


def test_grade_file_regrades_when_answer_rerun(tmp_path):
    prompts, ans, out = tmp_path / "p.jsonl", tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    prompts.write_text(json.dumps({"id": "q", "source": "mmlu", "answer": "B", "messages": []}) + "\n")
    def put(content, ts):
        ans.write_text(json.dumps({"id": "q", "tier": "small", "content": content, "error": None, "ts": ts}) + "\n")
    put("A", 1.0)
    g.grade_file(str(prompts), str(ans), str(ans), str(out))
    assert [json.loads(l)["pass"] for l in open(out)] == [False]
    g.grade_file(str(prompts), str(ans), str(ans), str(out))  # unchanged answer: not re-graded
    assert len(open(out).readlines()) == 1
    put("B", 2.0)  # answer re-run
    g.grade_file(str(prompts), str(ans), str(ans), str(out))
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 1 and rows[0]["pass"] is True and rows[0]["ats"] == 2.0


def test_grade_file_regrades_when_reference_rerun_and_resets_fails(tmp_path):
    prompts, ans, ref, out = (tmp_path / n for n in ("p.jsonl", "a.jsonl", "r.jsonl", "g.jsonl"))
    prompts.write_text(json.dumps({"id": "q", "source": "gsm8k", "answer": "4", "messages": []}) + "\n")
    ans.write_text(json.dumps({"id": "q", "tier": "small", "content": "4", "error": None, "ts": 1.0}) + "\n")
    ref.write_text(json.dumps({"id": "q", "tier": "large", "content": "4", "error": None, "ts": 1.0}) + "\n")
    g.grade_file(str(prompts), str(ans), str(ref), str(out))
    assert json.loads(open(out).read())["rts"] == 1.0
    ref.write_text(json.dumps({"id": "q", "tier": "large", "content": "4", "error": None, "ts": 7.0}) + "\n")
    Path(str(out) + ".fails").write_text(json.dumps({"q": 2}))
    g.grade_file(str(prompts), str(ans), str(ref), str(out))
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 1 and rows[0]["rts"] == 7.0
    assert json.loads(Path(str(out) + ".fails").read_text()) == {}


def _stage_graded(tmp_path, ats=1.0):
    ans, gr, pr = tmp_path / "a.jsonl", tmp_path / "g.jsonl", tmp_path / "p.jsonl"
    pr.write_text('{"id": "a"}\n{"id": "b"}\n')
    ans.write_text("".join(json.dumps({"id": i, "error": None, "ts": 1.0}) + "\n" for i in "ab"))
    gr.write_text(json.dumps({"id": "a", "pass": True, "ats": ats, "rts": 1.0, "judge": "none"}) + "\n")
    return pr, ans, gr


def test_require_fresh_refuses_missing_or_stale(tmp_path):
    import pytest
    pr, ans, gr = _stage_graded(tmp_path)
    with pytest.raises(SystemExit) as e:  # "b" has no graded row
        g.require_fresh(str(pr), {"small": (str(ans), str(ans), str(gr))})
    assert "small" in str(e.value) and "1" in str(e.value)
    gr.write_text("".join(json.dumps({"id": i, "pass": True, "ats": 0.5, "rts": 1.0, "judge": "none"}) + "\n" for i in "ab"))
    with pytest.raises(SystemExit):  # stale
        g.require_fresh(str(pr), {"small": (str(ans), str(ans), str(gr))})
    gr.write_text("".join(json.dumps({"id": i, "pass": True, "ats": 1.0, "rts": 1.0, "judge": "none"}) + "\n" for i in "ab"))
    g.require_fresh(str(pr), {"small": (str(ans), str(ans), str(gr))})


def test_judge_from_fallback_model_raises_and_fallbacks_disabled():
    a = {"id": "p", "tier": "small", "content": "x"}
    r = {"id": "p", "tier": "large", "content": "y"}
    calls = []
    assert g.judge_open(P, a, r, _judge("TIE", calls=calls)) is True
    assert calls[0]["extra_body"] == {"disable_fallbacks": True}
    with pytest.raises(g.WrongModel):
        g.judge_open(P, a, r, _judge("TIE", served="openai/Qwen/Qwen3-8B"))


def test_graded_rows_without_judge_field_are_stale(tmp_path):
    ans, ref, gr = tmp_path / "a.jsonl", tmp_path / "r.jsonl", tmp_path / "g.jsonl"
    ans.write_text(json.dumps({"id": "p", "ts": 1, "error": None}) + "\n")
    ref.write_text(json.dumps({"id": "p", "ts": 2, "error": None}) + "\n")
    gr.write_text(json.dumps({"id": "p", "pass": True, "ats": 1, "rts": 2}) + "\n")
    assert g.fresh_ids(ans, ref, gr) == set()
    gr.write_text(json.dumps({"id": "p", "pass": True, "ats": 1, "rts": 2, "judge": "none"}) + "\n")
    assert g.fresh_ids(ans, ref, gr) == {"p"}
