import json
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from bench import run_tier as rt


def _rl():
    req = httpx.Request("POST", "http://x")
    return openai.RateLimitError("429", response=httpx.Response(429, request=req), body=None)


SERVED = {"small": "openai/Qwen/Qwen2.5-1.5B-Instruct", "medium": "openai/Qwen/Qwen3-8B",
          "medium-eagle": "openai/Qwen/Qwen3-8B", "large": "groq/openai/gpt-oss-120b"}


class Stream(list):
    def __init__(self, chunks, name, base):
        super().__init__(chunks)
        self.response = NS(headers={"x-litellm-model-name": name, "x-litellm-model-api-base": base})


class Fake:
    def __init__(self, script=None, served=None):
        self.calls, self.script, self.served = [], script or [], served
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if self.script:
            act = self.script.pop(0)
            if isinstance(act, Exception):
                raise act
        name, base = self.served or (SERVED[kw["model"]], f"https://u--adaptivellm-{kw['model']}.modal.run/v1")
        return Stream([
            NS(choices=[NS(delta=NS(content="hi"), finish_reason="stop")], usage=None),
            NS(choices=[], usage=NS(prompt_tokens=5, completion_tokens=2)),
        ], name, base)


def _prompts(tmp_path, n):
    p = tmp_path / "p.jsonl"
    p.write_text("".join(json.dumps({"id": f"p{i}", "messages": [{"role": "user", "content": f"q{i}"}]}) + "\n" for i in range(n)))
    return str(p)


def _rows(p):
    return [json.loads(l) for l in open(p)]


def _run(tmp_path, n=5, client=None, **kw):
    out = str(tmp_path / "out.jsonl")
    kw.setdefault("warmup", False)
    rt.run_tier(_prompts(tmp_path, n), "small", out, rpm=6000, tpm=10**9, client=client or Fake(),
                sleep=lambda s: None, **kw)
    return out


def test_resume_skips_done(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("".join(json.dumps({"id": f"p{i}", "error": None, "max_tokens": 1024}) + "\n" for i in range(3)))
    c = Fake()
    _run(tmp_path, client=c)
    assert [x["messages"][0]["content"] for x in c.calls] == ["q3", "q4"]
    ids = [r["id"] for r in _rows(out)]
    assert sorted(ids) == [f"p{i}" for i in range(5)]


def test_429_backoff_then_stop(tmp_path):
    c = Fake([None, None] + [_rl()] * 50)
    sleeps, t = [], [0.0]
    def sleep(s):
        sleeps.append(s)
        t[0] += s
    out = str(tmp_path / "out.jsonl")
    with pytest.raises(SystemExit) as e:
        rt.run_tier(_prompts(tmp_path, 5), "small", out, 6000, 10**9, warmup=False, client=c, sleep=sleep, clock=lambda: t[0])
    assert e.value.code != 0
    assert len(_rows(out)) == 2
    assert len(c.calls) == 2 + 5
    assert [x for x in sleeps if x >= 1] == [15, 30, 45, 60]  # outlasts the 60 s token window; none after the 5th
    _run(tmp_path, client=Fake())  # rerun resumes
    assert len(_rows(out)) == 5


def test_timeout_retried_once(tmp_path):
    c = Fake([openai.APITimeoutError(httpx.Request("POST", "http://x"))])
    out = _run(tmp_path, n=1, client=c)
    r = _rows(out)
    assert len(r) == 1 and r[0]["error"] is None and len(c.calls) == 2


def test_warmup_not_written(tmp_path):
    c = Fake()
    out = _run(tmp_path, n=2, client=c, warmup=True)
    assert len(c.calls) == 3 and len(_rows(out)) == 2


def test_params(tmp_path):
    c = Fake()
    _run(tmp_path, client=c, warmup=True)
    assert all(x["max_tokens"] == 1024 and x["temperature"] == 0 for x in c.calls)


def test_throttle(tmp_path):
    t = [0.0]
    def sleep(s): t[0] += s
    stamps = []
    c = Fake()
    orig = c.create
    c.chat.completions.create = lambda **kw: (stamps.append(t[0]), orig(**kw))[1]
    rt.run_tier(_prompts(tmp_path, 3), "small", str(tmp_path / "o.jsonl"), rpm=60, tpm=10**9,
                warmup=False, client=c, sleep=sleep, clock=lambda: t[0])
    assert stamps[1] - stamps[0] >= 1 and stamps[2] - stamps[1] >= 1


def test_error_rows_are_retried(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "p0", "error": "boom"}) + "\n" + json.dumps({"id": "p1", "error": None, "max_tokens": 1024}) + "\n")
    c = Fake()
    _run(tmp_path, n=3, client=c)
    assert [x["messages"][0]["content"] for x in c.calls] == ["q0", "q2"]
    ids = sorted(r["id"] for r in _rows(out))
    assert ids == ["p0", "p1", "p2"] and all(r["error"] is None for r in _rows(out))


def test_truncated_last_line_tolerated(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "p0", "error": None, "max_tokens": 1024}) + '\n{"id": "p1", "er')
    _run(tmp_path, n=2)
    assert sorted(r["id"] for r in _rows(out)) == ["p0", "p1"]


def test_5xx_retried_once(tmp_path):
    err = openai.InternalServerError("503", response=httpx.Response(503, request=httpx.Request("POST", "http://x")), body=None)
    c = Fake([err])
    r = _rows(_run(tmp_path, n=1, client=c))
    assert len(r) == 1 and r[0]["error"] is None and len(c.calls) == 2


def _legacy(i, ct, **kw):
    return {"id": f"p{i}", "error": None, "completion_tokens": ct, **kw}


def test_is_done():
    assert rt.MAX_TOKENS == 1024
    assert not rt.is_done(_legacy(0, 300))  # legacy cut
    assert not rt.is_done(_legacy(0, 450))
    assert rt.is_done(_legacy(0, 299))  # legacy short
    assert not rt.is_done(_legacy(0, None))
    assert rt.is_done({"id": "p", "error": None, "max_tokens": 1024, "completion_tokens": 1024})  # new row
    assert not rt.is_done({"id": "p", "error": "boom", "max_tokens": 1024})
    assert not rt.is_done(_legacy(0, 10, error="boom"))


def test_new_rows_record_cap_and_finish_reason(tmp_path):
    r = _rows(_run(tmp_path, n=1))[0]
    assert r["max_tokens"] == 1024 and r["finish_reason"] == "stop"


def test_resume_reruns_only_cut_legacy_rows(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in
                           [_legacy(0, 50, content="a"), _legacy(1, 300, content="cut"), _legacy(2, 120, content="c"),
                            _legacy(3, 300, content="cut")]))
    c = Fake()
    _run(tmp_path, n=4, client=c)
    assert [x["messages"][0]["content"] for x in c.calls] == ["q1", "q3"]
    rows = _rows(out)
    assert sorted(r["id"] for r in rows) == ["p0", "p1", "p2", "p3"]  # one row per id
    by = {r["id"]: r for r in rows}
    assert by["p0"]["content"] == "a" and by["p1"]["max_tokens"] == 1024 and by["p3"]["max_tokens"] == 1024
    c2 = Fake()
    _run(tmp_path, n=4, client=c2)  # now everything is done
    assert c2.calls == [] and len(_rows(out)) == 4


def test_served_model_recorded_and_fallbacks_disabled(tmp_path):
    c = Fake()
    out = _run(tmp_path, n=1, client=c)
    assert c.calls[0]["extra_body"] == {"disable_fallbacks": True}
    assert _rows(out)[0]["served_model"] == "openai/Qwen/Qwen2.5-1.5B-Instruct"


def test_answer_from_a_fallback_model_is_an_error(tmp_path):
    out = str(tmp_path / "out.jsonl")
    rt.run_tier(_prompts(tmp_path, 1), "large", out, rpm=6000, tpm=10**9, warmup=False, sleep=lambda s: None,
                client=Fake(served=("openai/Qwen/Qwen3-8B", "https://u--adaptivellm-medium.modal.run/v1")))
    row = _rows(out)[0]
    assert "served by" in row["error"] and not rt.is_done(row)


def test_medium_served_by_eagle_endpoint_is_an_error():
    with pytest.raises(rt.WrongModel):
        rt.check_served("medium", {"x-litellm-model-name": "openai/Qwen/Qwen3-8B",
                                   "x-litellm-model-api-base": "https://u--adaptivellm-medium-eagle.modal.run/v1"})
