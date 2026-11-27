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


class _Upstream:
    """Async iterator that never yields on its own and records aclose()."""

    def __init__(self, tokens=0):
        self.closed, self.tokens = False, tokens

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.tokens:
            self.tokens -= 1
            await asyncio.sleep(0.01)
            return "t"
        await asyncio.sleep(60)

    async def aclose(self):
        self.closed = True


def _run_lane(monkeypatch, up, cancel_after=None):
    monkeypatch.setattr(demo, "complete_stream", lambda tier, prompt: up)

    async def go():
        q = asyncio.Queue()
        t = asyncio.create_task(demo.lane("pick", "small", "hi", q))
        if cancel_after is not None:
            await asyncio.sleep(cancel_after)
            t.cancel()
        await asyncio.gather(t, return_exceptions=True)

    asyncio.run(go())


def test_lane_timeout_closes_upstream(monkeypatch):
    monkeypatch.setattr(demo, "COLD_START_S", 0.1)
    monkeypatch.setattr(demo, "WAIT_S", 0.05)
    up = _Upstream()
    _run_lane(monkeypatch, up)
    assert up.closed


def test_lane_cancel_closes_upstream(monkeypatch):
    up = _Upstream(tokens=3)
    _run_lane(monkeypatch, up, cancel_after=0.1)
    assert up.closed


def test_classify_runs_off_the_event_loop(client, monkeypatch):
    seen = []

    def spy(p):
        try:
            asyncio.get_running_loop()
            seen.append("loop")
        except RuntimeError:
            seen.append("thread")
        return "small", {"small": 1.0}

    monkeypatch.setattr(demo, "classify", spy)
    client.post("/route", json={"prompt": "hi"})
    client.post("/live", json={"prompt": "hi"})
    assert seen == ["thread", "thread"]


def test_classify_embeds_once(monkeypatch):
    import numpy as np
    import classifier

    calls = []

    def fake_embed(texts):
        calls.append(texts)
        return np.zeros((1, 3))

    clf = type("C", (), {"classes_": np.array(["large", "medium", "small"]),
                         "predict_proba": lambda self, X: np.array([[0.1, 0.7, 0.2]])})()
    r = object.__new__(classifier.TierRouter)
    r.clf, r.threshold = clf, 0.5
    monkeypatch.setattr(demo, "_router", r)
    monkeypatch.setattr(demo, "embed", fake_embed)
    monkeypatch.setattr(classifier, "embed", fake_embed)
    pick, probs = demo.classify("hi")
    assert pick == "medium-eagle" and probs == {"large": 0.1, "medium": 0.7, "small": 0.2}
    assert len(calls) == 1


def test_classify_failure_does_not_use_a_run(client, monkeypatch):
    def boom(p):
        raise RuntimeError("model load failed")

    monkeypatch.setattr(demo, "classify", boom)
    c = TestClient(demo.app, raise_server_exceptions=False)
    assert c.post("/live", json={"prompt": "hi"}, headers={"X-Forwarded-For": "7.7.7.7"}).status_code == 500
    assert demo._caps["total"] == 0 and demo._caps["ip"].get("7.7.7.7", 0) == 0
