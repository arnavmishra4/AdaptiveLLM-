import asyncio
import json
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# load by path: router_app/app.py is also called "app" on the test path
_spec = importlib.util.spec_from_file_location("demo_api_app", Path(__file__).resolve().parents[1] / "demo" / "api" / "app.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from bench.cost import request_cost  # noqa: E402

SENTINELS = {"GROQ_API_KEY": "sentinel-groq-xyz", "VLLM_API_KEY": "sentinel-vllm-xyz", "MODAL_SECRET": "sentinel-modal-xyz"}


@pytest.fixture
def client(monkeypatch):
    demo._caps.update(day=None, total=0, ip={})
    monkeypatch.setattr(demo, "classify", lambda p: ("small", {"small": 0.9, "medium": 0.05, "large": 0.05}))
    monkeypatch.setattr(demo, "WAIT_S", 0.05)

    async def ok(tier, prompt):
        demo._usage.get().update(prompt_tokens=10, completion_tokens=2)
        await asyncio.sleep(0.01)
        yield "Hel"
        yield "lo"

    monkeypatch.setattr(demo, "complete_stream", ok)
    return TestClient(demo.app)


def events(resp):
    return [json.loads(l[6:]) for l in resp.text.split("\n\n") if l.startswith("data: ")]


def lane(evs, name):
    return [e for e in evs if e.get("lane") == name]


def test_route_returns_pick_and_probs(client):
    r = client.post("/route", json={"prompt": "hi"})
    assert r.status_code == 200
    j = r.json()
    assert j["pick"] == "small" and j["probs"]["small"] == 0.9 and j["route_ms"] >= 0


def test_live_streams_both_lanes(client):
    evs = events(client.post("/live", json={"prompt": "hi"}))
    assert evs[-1] == {"type": "end"}
    for name, tier in (("pick", "small"), ("large", "large")):
        l = lane(evs, name)
        assert l[0] == {"lane": name, "type": "tier", "tier": tier}
        assert "".join(e["text"] for e in l if e["type"] == "token") == "Hello"
        d = l[-1]
        assert d["type"] == "done" and d["tokens_in"] == 10 and d["tokens"] == 2
        row = {"latency_s": d["latency_s"], "prompt_tokens": 10, "completion_tokens": 2, "error": None}
        assert d["cost"] == pytest.approx(request_cost(row, tier, 1, demo.PRICES), rel=0.05, abs=1e-6)


def test_live_one_lane_fails(client, monkeypatch):
    async def mixed(tier, prompt):
        if tier == "large":
            raise type("E", (Exception,), {"status_code": 429})("secret upstream text")
        yield "ok"

    monkeypatch.setattr(demo, "complete_stream", mixed)
    evs = events(client.post("/live", json={"prompt": "hi"}))
    assert lane(evs, "large")[-1]["type"] == "error"
    assert "secret upstream text" not in json.dumps(evs)
    assert lane(evs, "pick")[-1]["type"] == "done"
    assert evs[-1] == {"type": "end"}


def test_live_cold_start_timeout(client, monkeypatch):
    async def slow(tier, prompt):
        if tier != "large":
            await asyncio.sleep(5)
        yield "x"

    monkeypatch.setattr(demo, "complete_stream", slow)
    monkeypatch.setattr(demo, "COLD_START_S", 0.2)
    evs = events(client.post("/live", json={"prompt": "hi"}))
    p = lane(evs, "pick")
    assert any(e["type"] == "waiting" for e in p)
    assert p[-1]["type"] == "error" and "GPU did not start" in p[-1]["message"]
    assert lane(evs, "large")[-1]["type"] == "done"


@pytest.mark.parametrize("prompt", ["x" * 2001, "", "   "])
def test_live_rejects_bad_prompt(client, prompt):
    assert client.post("/live", json={"prompt": prompt}).status_code == 422


def test_ip_cap(client):
    h = {"X-Forwarded-For": "1.2.3.4, 9.9.9.9"}
    for _ in range(5):
        assert client.post("/live", json={"prompt": "hi"}, headers=h).status_code == 200
    r = client.post("/live", json={"prompt": "hi"}, headers=h)
    assert r.status_code == 429 and r.json()["message"]
    assert client.post("/live", json={"prompt": "hi"}, headers={"X-Forwarded-For": "5.5.5.5"}).status_code == 200


def test_global_cap(client):
    for i in range(30):
        assert client.post("/live", json={"prompt": "hi"}, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code == 200
    assert client.get("/health").json() == {"ok": True, "live_left_today": 0}
    assert client.post("/live", json={"prompt": "hi"}, headers={"X-Forwarded-For": "10.0.1.1"}).status_code == 429


def test_errors_do_not_leak_keys(client, monkeypatch):
    for k, v in SENTINELS.items():
        monkeypatch.setenv(k, v)

    async def boom(tier, prompt):
        raise RuntimeError("auth failed with " + " ".join(SENTINELS.values()))
        yield

    monkeypatch.setattr(demo, "complete_stream", boom)
    r = client.post("/live", json={"prompt": "hi"})
    assert all(v not in r.text for v in SENTINELS.values())
    assert lane(events(r), "pick")[-1]["type"] == "error"


def test_medium_pick_streams_eagle(client, monkeypatch):
    monkeypatch.setattr(demo, "classify", lambda p: ("medium-eagle", {"medium": 0.8}))
    evs = events(client.post("/live", json={"prompt": "hi"}))
    assert lane(evs, "pick")[0]["tier"] == "medium-eagle"
    d = lane(evs, "pick")[-1]
    row = {"latency_s": d["latency_s"], "error": None}
    assert d["cost"] == pytest.approx(request_cost(row, "medium-eagle", 1, demo.PRICES), rel=0.05, abs=1e-6)
