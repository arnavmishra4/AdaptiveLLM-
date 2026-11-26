import json
from collections import Counter

import datasets
import pytest

from bench import data


def _fake_load(name, config=None, split=None, **kw):
    if name == "openai/gsm8k":
        return [{"question": f"gsm q{i}", "answer": f"work\n#### {i}"} for i in range(600)]
    if name == "cais/mmlu":
        return [{"question": f"mmlu q{i}", "choices": list("wxyz"), "answer": i % 4} for i in range(600)]
    if name == "tatsu-lab/alpaca":
        return [{"instruction": f"open task {i}", "input": "", "output": "o"} for i in range(400)]
    if name == "sahil2801/CodeAlpaca-20k":
        return [{"instruction": f"code task {i}", "input": "", "output": "o"} for i in range(400)]
    raise KeyError(name)


def _read(p):
    return [json.loads(l) for l in open(p)]


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(datasets, "load_dataset", _fake_load)
    data.build_datasets(paraphrase=lambda t: "Reworded: " + t)
    return _read("data/train.jsonl"), _read("data/test.jsonl")


def test_no_train_test_overlap(built):
    tr, te = built
    assert len(tr) == 500 and len(te) == 200
    assert not {r["id"] for r in tr} & {r["id"] for r in te}
    txt = lambda rows: {r["messages"][0]["content"] for r in rows if not r["repeat_of"]}
    assert not txt(tr) & txt(te)


def test_mix_proportions(built):
    tr, te = built
    want = {"gsm8k": .35, "mmlu": .35, "open": .2, "code": .1}
    for rows, n in ((tr, 500), ([r for r in te if not r["repeat_of"]], 160)):
        c = Counter(r["source"] for r in rows)
        for s, f in want.items():
            assert abs(c[s] - f * n) <= 1


def test_repeats_point_to_test_originals(built):
    _, te = built
    by_id = {r["id"]: r for r in te}
    reps = [r for r in te if r["repeat_of"]]
    assert len(reps) == 40
    for r in reps:
        o = by_id[r["repeat_of"]]
        assert not o["repeat_of"]
        assert r["messages"][0]["content"] != o["messages"][0]["content"]


def test_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "load_dataset", _fake_load)
    outs = []
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        monkeypatch.chdir(tmp_path / d)
        data.build_datasets(paraphrase=lambda t: "Reworded: " + t)
        outs.append([open(f"data/{f}.jsonl").read() for f in ("train", "test")])
    assert outs[0] == outs[1]


def test_mmlu_repeat_keeps_options(built):
    _, te = built
    by_id = {r["id"]: r for r in te}
    reps = [r for r in te if r["repeat_of"] and r["source"] == "mmlu"]
    assert reps
    for r in reps:
        opts = by_id[r["repeat_of"]]["messages"][0]["content"].split("\n")[-4:]
        assert r["messages"][0]["content"].split("\n")[-4:] == opts
        assert r["answer"] == by_id[r["repeat_of"]]["answer"]


def test_gsm8k_paraphrase_keeps_numbers():
    o = {"source": "gsm8k", "messages": [{"role": "user", "content": "Tom has 12 apples and buys 3.5 more."}]}
    out = data._make_repeat(o, lambda t: "Tom has some apples and buys 3.5 more.")
    assert {"12", "3.5"} <= set(data._numbers(out)) and out != o["messages"][0]["content"]
