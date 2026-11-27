import csv
import json

import httpx

from bench import live, plots


def test_live_run_writes_percentiles(tmp_path, monkeypatch):
    prompts = [{"id": str(i), "messages": [{"role": "user", "content": f"q{i}"}]} for i in range(6)]
    (tmp_path / "t.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    (tmp_path / "modal_usage.json").write_text(json.dumps({"idle_cost_usd": 0.5}))
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"reply": "x"}, headers={"X-Server-Time": "0.25"})

    out = live.run(str(tmp_path / "t.jsonl"), str(tmp_path), "http://x", levels=(1, 3), warmup=2,
                   client=httpx.Client(transport=httpx.MockTransport(handler)), cold_probe=lambda: 12.5)
    d = json.loads((tmp_path / "live.json").read_text())
    assert d == out and d["latency_kind"] == "measured" and d["cold_start_s"] == 12.5
    assert d["idle_cost_usd"] == 0.5
    assert set(d["levels"]) == {"1", "3"} and d["levels"]["3"]["server_p50_s"] == 0.25
    assert d["levels"]["1"]["n"] == 6 and d["levels"]["1"]["failures"] == 0
    assert all(b["use_tools"] is False and b["user_id"].startswith(live.USER_ID) for b in seen)


def test_plots_write_pngs(tmp_path):
    with open(tmp_path / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["strategy", "concurrency", "accuracy", "accuracy_lo", "accuracy_hi", "cost_per_1k", "cost_lo", "cost_hi"])
        w.writeheader()
        for s, a, c in (("always_small", .5, .1), ("router", .7, .3)):
            w.writerow(dict(strategy=s, concurrency=1, accuracy=a, accuracy_lo=a - .1, accuracy_hi=a + .1, cost_per_1k=c, cost_lo=c / 2, cost_hi=c * 2))
    (tmp_path / "routing_share.json").write_text(json.dumps({"router": {"small": .5, "large": .5}}))
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"curve": [{"threshold": .1, "hits": 4, "false_hits": 1}]}))
    plots.main(str(tmp_path), str(cache))
    for n in ("cost_vs_quality", "routing_share", "cache_curve"):
        assert (tmp_path / f"{n}.png").stat().st_size > 0


def test_levels_use_distinct_user_ids(tmp_path):
    (tmp_path / "t.jsonl").write_text(json.dumps({"id": "a", "messages": [{"role": "user", "content": "q"}]}) + "\n")
    seen = []

    def handler(req):
        seen.append(json.loads(req.content)["user_id"])
        return httpx.Response(200, json={}, headers={"X-Server-Time": "0.1"})

    live.run(str(tmp_path / "t.jsonl"), str(tmp_path), "http://x", levels=(1, 8), warmup=1,
             client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert "bench-live-c1" in seen and "bench-live-c8" in seen and "bench-live" not in seen


def test_live_counts_tiers_served_models_and_cache_hits(tmp_path):
    (tmp_path / "t.jsonl").write_text("".join(json.dumps({"id": str(i), "messages": [{"role": "user", "content": f"q{i}"}]}) + "\n" for i in range(3)))
    replies = iter([{"model_used": "small", "served_model": "openai/Qwen/Qwen2.5-1.5B-Instruct", "cache_hit": False},
                    {"model_used": "medium", "served_model": "groq/openai/gpt-oss-120b", "cache_hit": False},
                    {"model_used": "cache", "cache_hit": True}])

    def handler(req):
        if json.loads(req.content)["user_id"].endswith("warmup"):
            return httpx.Response(200, json={}, headers={"X-Server-Time": "0.1"})
        return httpx.Response(200, json=next(replies), headers={"X-Server-Time": "0.1"})

    d = live.run(str(tmp_path / "t.jsonl"), str(tmp_path), "http://x", levels=(1,), warmup=1,
                 client=httpx.Client(transport=httpx.MockTransport(handler)))["levels"]["1"]
    assert d["tiers"] == {"small": 1, "medium": 1, "cache": 1}
    assert d["served_models"] == {"openai/Qwen/Qwen2.5-1.5B-Instruct": 1, "groq/openai/gpt-oss-120b": 1}
    assert d["cache_hits"] == 1
