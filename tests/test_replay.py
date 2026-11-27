import csv
import math

import numpy as np
import pytest

from bench import replay

PRICES = {"modal_gpu_per_hour": {"L4": 3600.0, "A10G": 7200.0}, "large_list_price": {"input_per_mtok": 1.0, "output_per_mtok": 1.0}}
TIERS = ["small", "medium", "medium-eagle", "large"]


def _data(small_pass=(1,) * 10, repeat_ok=True):
    prompts, answers, passes = [], {t: {} for t in TIERS}, {t: {} for t in TIERS}
    for i in range(10):
        pid = f"p{i}"
        row = {"id": pid, "split": "test", "source": "mmlu", "answer": "A", "repeat_of": None,
               "messages": [{"role": "user", "content": f"q{i}"}]}
        if i >= 8:  # p8 repeats p0, p9 repeats p1
            row["repeat_of"] = f"p{i - 8}"
        prompts.append(row)
        for t in TIERS:
            ok = bool(small_pass[i]) if t == "small" else True
            # a failing answer says B, a passing one says A (grade_exact reads the letter)
            answers[t][pid] = {"id": pid, "tier": t, "content": "The answer is A" if ok else "The answer is B",
                               "latency_s": 1.0 + i, "prompt_tokens": 1000, "completion_tokens": 0, "error": None}
            passes[t][pid] = ok
    vec = {f"q{i}": np.eye(10)[i] for i in range(10)}
    vec["q8"] = vec["q0"]  # identical to its original
    vec["q9"] = (np.eye(10)[1] + np.eye(10)[5]) / np.sqrt(2)  # ~0.29 from its original (p1) and from p5

    def embed(texts):
        return np.array([vec[t.strip()] for t in texts])

    route = {"prompted_v1": lambda r: "small", "prompted_3tier": lambda r: "medium",
             "router": lambda r: ["small", "medium", "large"][int(r["id"][1:]) % 3]}
    return {"prompts": prompts, "answers": answers, "passes": passes, "prices": PRICES,
            "route": route, "embed": embed, "cache_threshold": 0.1}


def test_always_small_matches_small_accuracy():
    d = _data(small_pass=(1, 1, 1, 1, 1, 0, 0, 0, 1, 1))
    r = replay.replay("always_small", d, 1)
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["routing_share"] == {"small": 1.0}
    assert r["p50_s"] == pytest.approx(np.percentile(np.arange(1, 11), 50))


def test_random_is_seeded():
    d = _data()
    a, b = replay.replay("random", d, 1, seed=3), replay.replay("random", d, 1, seed=3)
    assert a == b
    assert set(a["routing_share"]) <= {"small", "medium", "large"}


def test_cache_hits_only_repeats():
    r = replay.replay("router_cache", _data(), 1)
    # p8 hits (same vector); p9 is a repeat but beyond the threshold; others are not repeats
    assert r["cache_hit_rate"] == pytest.approx(1 / 10)
    assert r["routing_share"]["cache"] == pytest.approx(0.1)


def test_hit_on_true_paraphrase_with_wrong_original_is_not_a_false_hit():
    # p0 routed to small (id % 3 == 0) and small fails it; p8 paraphrases p0, so the hit is right but the answer wrong
    d = _data(small_pass=(0,) + (1,) * 9)
    r = replay.replay("router_cache", d, 1)
    assert r["cache_hit_rate"] == pytest.approx(0.1)
    assert r["cache_false_hit_rate"] == 0.0
    assert r["accuracy"] == pytest.approx(0.8)  # p0 and the cached p8 both fail


def test_hit_on_a_different_question_is_a_false_hit():
    d = _data()
    orig = d["embed"]
    d["embed"] = lambda texts: np.array([orig(["q2"])[0] if t.strip() == "q3" else orig([t])[0] for t in texts])
    r = replay.replay("router_cache", d, 1)  # p3 is not a repeat, but sits on top of p2
    assert r["cache_hit_rate"] == pytest.approx(0.2)
    assert r["cache_false_hit_rate"] == pytest.approx(0.5)


def test_wilson_ci():
    lo, hi = replay.wilson(8, 10)
    assert (round(lo, 2), round(hi, 2)) == (0.49, 0.94)


def test_eagle_uses_eagle_answers():
    d = _data()
    r = replay.replay("router_cache_eagle", d, 1)
    assert "medium-eagle" in r["routing_share"] and "medium" not in r["routing_share"]


def test_summary_columns(tmp_path):
    out = tmp_path / "summary.csv"
    replay.write_summary(_data(), out, concurrencies=(1, 8), strategies=["always_small", "router_cache"])
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == ["strategy", "concurrency", "accuracy", "accuracy_lo", "accuracy_hi", "cost_per_1k",
                             "cost_lo", "cost_hi", "p50_s", "p95_s", "latency_kind", "cache_hit_rate",
                             "cache_false_hit_rate", "cost_per_1k_a10g"]
    assert len(rows) == 4


def test_errored_selfhosted_row_counts_in_cost_and_latency():
    d = _data()
    d["answers"]["small"]["p0"].update(error="boom", content=None)
    d["passes"]["small"]["p0"] = False
    r = replay.replay("always_small", d, 1)
    assert r["accuracy"] == pytest.approx(0.9)
    # latencies 1..10 with p0's 1.0 s kept; cost is 10 rows at $1/s-ish prices, so all 10 are billed
    assert r["p50_s"] == pytest.approx(np.percentile(np.arange(1, 11), 50))
    assert r["cost_per_1k"] == pytest.approx(sum(range(1, 11)) / 10 * 1000)


def test_cache_overhead_added_to_every_request():
    d = _data()
    d["cache_threshold"] = -1.0  # no hits: every request is a miss, which embeds twice (check + save)
    base = replay.replay("router", d, 1)
    r = replay.replay("router_cache", d, 1, cache_overhead_s=0.5)
    assert r["p50_s"] == pytest.approx(base["p50_s"] + 1.0)
    assert r["p95_s"] == pytest.approx(base["p95_s"] + 1.0)
    # always_small has no cache, so the overhead must not leak in
    assert replay.replay("always_small", _data(), 1, cache_overhead_s=0.5) == replay.replay("always_small", _data(), 1)


def test_routing_overhead_added():
    base = replay.replay("prompted_v1", _data(), 1)
    r = replay.replay("prompted_v1", _data(), 1, routing_overhead_s={"prompted_v1": 2.0})
    assert r["p50_s"] == pytest.approx(base["p50_s"] + 2.0)
    assert replay.replay("router", _data(), 1, routing_overhead_s={"prompted_v1": 2.0}) == replay.replay("router", _data(), 1)


def test_errored_original_is_a_miss():
    d = _data()
    d["answers"]["small"]["p0"].update(error="boom", content=None)
    d["passes"]["small"]["p0"] = False
    r = replay.replay("router_cache", d, 1)
    assert r["cache_hit_rate"] == 0.0
    assert r["accuracy"] == pytest.approx(0.9)  # p8 served by small, which passes


def test_latency_kind_is_computed(tmp_path):
    out = tmp_path / "s.csv"
    replay.write_summary(_data(), out, concurrencies=(1,), strategies=["always_small"])
    assert next(csv.DictReader(out.open()))["latency_kind"] == "computed"


def test_overhead_measurement_excludes_first_call():
    import time
    calls = []

    def embed(texts):
        if not calls:
            time.sleep(0.5)  # lazy model load on first use
        calls.append(1)
        return np.zeros((len(texts), 2))

    first = {"done": False}

    def slow_first(x):
        if not first["done"]:
            first["done"] = True
            time.sleep(0.5)
        return "small"

    prompts = [{"id": f"p{i}", "messages": [{"role": "user", "content": "q"}]} for i in range(60)]
    oh = replay.measure_overheads(embed, lambda m: slow_first(m), slow_first, slow_first, prompts)
    assert oh["cache_overhead_s"] < 0.05 + 0.002
    assert oh["routing_overhead_s"]["router"] < 0.05
    assert oh["routing_overhead_s"]["prompted_v1"] < 0.05


def test_cli_refuses_incomplete_answers(tmp_path, monkeypatch):
    import json
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/test").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "results/cache_threshold.json").write_text(json.dumps({"threshold": 0.1, "threshold_5pct": 0.05}))
    d = _data()
    (tmp_path / "data/test.jsonl").write_text("\n".join(json.dumps(p) for p in d["prompts"]))
    for t in ["small", "medium", "large"]:
        rows = [r for r in d["answers"][t].values() if not (t == "large" and r["id"] in ("p1", "p2"))]
        (tmp_path / f"results/test/answers_{t}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (tmp_path / f"results/test/graded_{t}.jsonl").write_text("")
    monkeypatch.setattr("sys.argv", ["replay", "--date", "x"])
    with pytest.raises(SystemExit) as e:
        replay.main()
    assert "large" in str(e.value) and "2" in str(e.value)


def test_missing_rows_counted():
    d = _data()
    del d["answers"]["small"]["p3"]
    assert replay.replay("always_small", d, 1)["missing_rows"] == 1
    assert replay.replay("always_medium", d, 1)["missing_rows"] == 0


def test_v1default_strategy_uses_fixed_threshold():
    d = _data()
    d["cache_threshold_v1default"] = 0.35  # loose enough that p9 (0.29 away) also hits
    assert replay.replay("router_cache", d, 1)["cache_hit_rate"] == pytest.approx(0.1)
    assert replay.replay("router_cache_v1default", d, 1)["cache_hit_rate"] == pytest.approx(0.2)
    assert "router_cache_v1default" in replay.STRATEGIES and "router_cache_5pct" not in replay.STRATEGIES


def test_cli_refuses_stale_graded(tmp_path, monkeypatch):
    import json
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results/test").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "results/cache_threshold.json").write_text(json.dumps({"threshold": 0.1, "threshold_5pct": 0.05}))
    d = _data()
    (tmp_path / "data/test.jsonl").write_text("\n".join(json.dumps(p) for p in d["prompts"]))
    for t in ["small", "medium", "large"]:
        (tmp_path / f"results/test/answers_{t}.jsonl").write_text("\n".join(json.dumps(r) for r in d["answers"][t].values()))
        (tmp_path / f"results/test/graded_{t}.jsonl").write_text("")  # complete answers, nothing graded
    monkeypatch.setattr("sys.argv", ["replay", "--date", "x"])
    with pytest.raises(SystemExit) as e:
        replay.main()
    assert "graded" in str(e.value)


def test_router_small_large_sends_medium_picks_to_large():
    r = replay.replay("router_small_large", _data(), 1)
    assert set(r["routing_share"]) == {"small", "large"}
    assert r["routing_share"]["large"] == pytest.approx(0.6)  # ids 1,2,4,5,7,8 (cache off)
    assert replay._tiers_used("router_small_large") == {"small", "large"}


def test_a10g_cost_column_prices_self_hosted_at_a10g():
    d = _data()
    d["prices"] = {**PRICES, "modal_gpu_per_hour": {"L4": 3600.0, "A10G": 7200.0}}
    l4, a10g = replay.replay("always_small", d, 1), replay.replay("always_small", d, 1, gpu="A10G")
    assert a10g["cost_per_1k"] == pytest.approx(2 * l4["cost_per_1k"])
