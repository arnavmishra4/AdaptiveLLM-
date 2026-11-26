import json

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
        put(tmp_path / out, [{"id": json.loads(l)["id"], "tier": tier, "error": None} for l in open(prompts)])

    def grade(prompts, answers, ref, out, **kw):
        calls.append(f"grade:{out}")
        put(tmp_path / out, [{"id": json.loads(l)["id"], "tier": "x", "pass": True} for l in open(prompts)])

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
