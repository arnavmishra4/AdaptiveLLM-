import json

import pytest

from bench.cost import cost_per_1k
from demo.export import TIERS, build

PRICES = {"modal_gpu_per_hour": {"L4": 0.7992},
          "large_list_price": {"input_per_mtok": 0.15, "output_per_mtok": 0.60}}
PROBS = {  # small, medium, large, small
    "a": {"small": 0.9, "medium": 0.05, "large": 0.05},
    "b": {"small": 0.1, "medium": 0.7, "large": 0.2},
    "c": {"small": 0.1, "medium": 0.1, "large": 0.8},
    "d": {"small": 0.8, "medium": 0.1, "large": 0.1},
}


class FakeRouter:
    def probs(self, messages):
        return PROBS[messages[0]["content"]]


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


@pytest.fixture
def fx(tmp_path):
    srcs = ["gsm8k", "mmlu", "open", "code"]
    data = [{"id": f"t-{k}", "source": s, "messages": [{"role": "user", "content": k}], "answer": "1", "repeat_of": None}
            for k, s in zip("abcd", srcs)]
    for t in TIERS:
        ans = [{"id": f"t-{k}", "tier": t, "content": f"{t}-{k}", "latency_s": 1.0 + i, "ttft_s": 0.1,
                "prompt_tokens": 10, "completion_tokens": 20 + i, "error": None, "decode_tok_s": 50.0,
                **({"served_model": "groq/x"} if t == "large" else {})} for i, k in enumerate("abcd")]
        _write(tmp_path / f"answers_{t}.jsonl", ans)
        _write(tmp_path / f"graded_{t}.jsonl", [{"id": f"t-{k}", "pass": k != "d", "judge": "none"} for k in "abcd"])
    _write(tmp_path / "data.jsonl", data)
    return tmp_path


def run(fx):
    return build(fx, fx / "data.jsonl", PRICES, FakeRouter(), date="2026-11-27")


def test_stream_matches_summary_maths(fx):
    out = run(fx)
    rows = []
    for k in "abcd":
        t = {"a": "small", "b": "medium-eagle", "c": "large", "d": "small"}[k]
        rows.append([x for x in map(json.loads, (fx / f"answers_{t}.jsonl").read_text().splitlines()) if x["id"] == f"t-{k}"][0])
    expect = cost_per_1k(rows, 1, PRICES)
    assert sum(r["c"] for r in out["stream"]) / 4 * 1000 == pytest.approx(expect)
    assert [r["p"] for r in out["stream"]] == ["small", "medium-eagle", "large", "small"]


def test_medium_pick_uses_eagle_row(fx):
    out = run(fx)
    ex = next(e for e in out["examples"] if e["id"] == "t-b")
    assert ex["pick"] == "medium"
    assert out["stream"][1]["t"] == 2.0 and out["stream"][1]["ok"] is True


def test_refuses_incomplete_grades(fx):
    p = fx / "graded_medium-eagle.jsonl"
    p.write_text("\n".join(p.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="medium-eagle"):
        run(fx)


def test_refuses_rows_without_served_model(fx):
    p = fx / "answers_large.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    del rows[0]["served_model"]
    _write(p, rows)
    with pytest.raises(ValueError, match="served_model"):
        run(fx)


def test_no_secrets_in_output(fx):
    s = json.dumps(run(fx))
    assert not any(x in s for x in ("gsk_", "sk-", "Bearer"))


def test_table_carries_every_summary_row_with_intervals(fx, tmp_path):
    cols = "strategy,concurrency,accuracy,accuracy_lo,accuracy_hi,cost_per_1k,cost_lo,cost_hi,p50_s,p95_s"
    lines = [cols]
    for i, s in enumerate(["always_large", "always_small", "always_medium", "router_cache_eagle", "router_small_large", "random"]):
        for c in (1, 8):
            lines.append(f"{s},{c},0.{50 + i},0.{40 + i},0.{60 + i},{1 + i}.5,{1 + i}.25,{1 + i}.75,{i}.5,{i}.9")
    summ = tmp_path / "summary.csv"
    summ.write_text("\n".join(lines))
    out = build(fx, fx / "data.jsonl", PRICES, FakeRouter(), date="2026-11-27", summary=summ)
    rows = {r["s"]: r for r in out["table"]}
    assert len(rows) == 6  # every strategy in the file, not just the load-slider five
    assert rows["random"] == {"s": "random", "acc": 0.55, "acc_lo": 0.45, "acc_hi": 0.65,
                              "c1": 6.5, "c1_lo": 6.25, "c1_hi": 6.75, "c8": 6.5, "p50": 5.5, "p95": 5.9}
