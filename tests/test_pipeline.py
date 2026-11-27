import json
from pathlib import Path

import pytest

from bench import pipeline as pl


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def put(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def build():
        for s in ("train", "test"):
            put(tmp_path / f"data/{s}.jsonl", [{"id": f"{s}-{i}"} for i in range(2)])
        calls.append("data")

    def run(prompts, tier, out, rpm, tpm, **kw):
        calls.append(f"run:{tier}:{out}")
        put(tmp_path / out, [{"id": json.loads(l)["id"], "tier": tier, "error": None, "max_tokens": 1024} for l in open(prompts)])

    def grade(prompts, answers, ref, out, **kw):
        calls.append(f"grade:{out}")
        put(tmp_path / out, [{"id": json.loads(l)["id"], "tier": "x", "pass": True, "judge": "none"} for l in open(prompts)])

    def labels(g):
        calls.append("labels")
        return {i["id"]: "small" for i in g["small"]}

    monkeypatch.setattr(pl, "build_datasets", build)
    monkeypatch.setattr(pl, "run_tier", run)
    monkeypatch.setattr(pl, "grade_file", grade)
    monkeypatch.setattr(pl, "make_labels", labels)
    return calls


def test_pipeline_order(env):
    assert pl.main() == 0
    i = env.index
    assert i("data") < i("run:large:results/labels/answers_large.jsonl")
    assert i("labels") > max(k for k, c in enumerate(env) if c.startswith("grade:results/labels"))
    assert i("labels") < min(k for k, c in enumerate(env) if "results/test" in c)
    assert len([c for c in env if c.startswith("run:") and "results/test" in c]) == 4


def test_pipeline_skips_complete_stages(env):
    pl.main()
    env.clear()
    assert pl.main() == 0
    assert env == []


def test_pipeline_stops_cleanly_on_rate_limit(env, monkeypatch, capsys):
    real = pl.run_tier

    def limited(prompts, tier, out, *a, **kw):
        if tier == "large":
            raise SystemExit("cap")
        real(prompts, tier, out, *a, **kw)

    monkeypatch.setattr(pl, "run_tier", limited)
    assert pl.main() == 0
    assert "stopped at" in capsys.readouterr().out
    assert "labels" not in env and not any("results/test" in c for c in env)


def test_train_stages_use_first_300(env, monkeypatch):
    tmp = Path.cwd()
    (tmp / "data").mkdir(exist_ok=True)
    (tmp / "data/train.jsonl").write_text("".join(json.dumps({"id": f"train-{i}"}) + "\n" for i in range(350)))
    (tmp / "data/test.jsonl").write_text("".join(json.dumps({"id": f"test-{i}"}) + "\n" for i in range(200)))
    seen = {}

    def run(prompts, tier, out, *a, **kw):
        if "train" in prompts:
            seen.setdefault(tier, [json.loads(l)["id"] for l in open(prompts)])
        env.append(f"run:{tier}:{out}")
        (tmp / out).parent.mkdir(parents=True, exist_ok=True)
        (tmp / out).write_text("".join(json.dumps({"id": json.loads(l)["id"], "error": None, "max_tokens": 1024}) + "\n" for l in open(prompts)))

    monkeypatch.setattr(pl, "run_tier", run)
    pl.main()
    assert seen["large"] == [f"train-{i}" for i in range(300)]


def test_train_complete_ignores_extra_rows(env, tmp_path):
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data/train.jsonl").write_text("".join(json.dumps({"id": f"train-{i}"}) + "\n" for i in range(350)))
    (tmp_path / "data/test.jsonl").write_text("".join(json.dumps({"id": f"test-{i}"}) + "\n" for i in range(200)))
    ans = tmp_path / "results/labels/answers_large.jsonl"
    ans.parent.mkdir(parents=True)
    ans.write_text("".join(json.dumps({"id": f"train-{i}", "error": None, "max_tokens": 1024}) + "\n" for i in range(320)))
    pl.main()
    assert not any(c.startswith("run:large:results/labels") for c in env)


def test_complete_false_for_cut_legacy_answer(tmp_path):
    prompts, ans = tmp_path / "p.jsonl", tmp_path / "a.jsonl"
    prompts.write_text('{"id": "a"}\n{"id": "b"}\n')
    rows = [{"id": "a", "error": None, "completion_tokens": 40}, {"id": "b", "error": None, "completion_tokens": 300}]
    ans.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not pl._complete(str(prompts), str(ans))
    rows[1] = {"id": "b", "error": None, "completion_tokens": 700, "max_tokens": 1024}
    ans.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert pl._complete(str(prompts), str(ans))  # "a" legacy short, "b" new row


def test_complete_graded_stale_after_answer_rerun(tmp_path):
    prompts, ans, gr = tmp_path / "p.jsonl", tmp_path / "a.jsonl", tmp_path / "g.jsonl"
    prompts.write_text('{"id": "a"}\n')
    ans.write_text(json.dumps({"id": "a", "error": None, "max_tokens": 1024, "ts": 2.0}) + "\n")
    gr.write_text(json.dumps({"id": "a", "pass": False, "ats": 1.0, "rts": 2.0, "judge": "none"}) + "\n")
    assert not pl._complete(str(prompts), str(gr), str(ans), str(ans))
    gr.write_text(json.dumps({"id": "a", "pass": True, "ats": 2.0, "rts": 2.0, "judge": "none"}) + "\n")
    assert pl._complete(str(prompts), str(gr), str(ans), str(ans))


def test_complete_graded_stale_when_reference_rerun(tmp_path):
    prompts, ans, ref, gr = (tmp_path / n for n in ("p.jsonl", "a.jsonl", "r.jsonl", "g.jsonl"))
    prompts.write_text('{"id": "a"}\n')
    ans.write_text(json.dumps({"id": "a", "error": None, "ts": 2.0}) + "\n")
    ref.write_text(json.dumps({"id": "a", "error": None, "ts": 9.0}) + "\n")
    gr.write_text(json.dumps({"id": "a", "pass": True, "ats": 2.0, "rts": 5.0, "judge": "none"}) + "\n")
    assert not pl._complete(str(prompts), str(gr), str(ans), str(ref))
