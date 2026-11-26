import json
from types import SimpleNamespace as NS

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
    assert g.grade_exact(P, a) is False
    assert g.judge_open({**P, "source": "open"}, a, a, NoCall()) is False


def test_large_reference_passes_without_call():
    a = {"id": "p", "tier": "large", "content": "x"}
    assert g.judge_open({**P, "source": "open"}, a, a, NoCall()) is True


def _judge(word):
    return NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=NS(content=word))]))))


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
