import contextlib

import pytest
from fastapi.testclient import TestClient

import app as chat_app
import tracing
from test_chat_app import FakeCache, _msg, wired  # noqa: F401  (wired fixture)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(tracing, "_client", None)
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_noop_without_keys(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Langfuse client constructed")

    monkeypatch.setattr(tracing, "Langfuse", boom)
    assert tracing.trace_chat("u1", "hi", "small", False, 0.1, "yo", None) is None


def test_trace_fields(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    seen = []

    class FakeClient:
        def start_as_current_observation(self, **kw):
            seen.append(("span", kw))
            return contextlib.nullcontext()

    @contextlib.contextmanager
    def fake_propagate(**kw):
        seen.append(("attrs", kw))
        yield

    monkeypatch.setattr(tracing, "Langfuse", lambda **kw: FakeClient())
    monkeypatch.setattr(tracing, "propagate_attributes", fake_propagate)
    tracing.trace_chat("u1", "hi", "small", False, 0.1, "yo", None)
    attrs = [kw for k, kw in seen if k == "attrs"]
    spans = [kw for k, kw in seen if k == "span"]
    assert len(attrs) == 1 and len(spans) == 1
    assert attrs[0]["trace_name"] == "chat"
    assert attrs[0]["tags"] == ["tier:small", "cache:miss"]
    assert attrs[0]["user_id"] == "u1"
    assert attrs[0]["metadata"]["cache_hit"] == "False"
    assert attrs[0]["metadata"]["tier"] == "small"
    assert "router_threshold" in attrs[0]["metadata"]


def test_chat_calls_trace_on_cache_hit(wired, monkeypatch):  # noqa: F811
    cache, install, client = wired
    calls = []
    monkeypatch.setattr(chat_app, "trace_chat", lambda *a, **k: calls.append((a, k)))
    install([_msg("first")])
    body = {"text": "hello there", "user_id": "a", "use_tools": False}
    client.post("/chat", json=body)
    client.post("/chat", json=body)
    assert len(calls) == 2
    _, k = calls[1]
    assert k["cache_hit"] is True and k["tier"] == "cache"


def test_trace_failure_does_not_break_chat(wired, monkeypatch):  # noqa: F811
    cache, install, client = wired

    def boom(*a, **k):
        raise RuntimeError("langfuse down")

    monkeypatch.setattr(chat_app, "trace_chat", boom)
    install([_msg("first")])
    r = client.post("/chat", json={"text": "hello there", "use_tools": False})
    assert r.status_code == 200
