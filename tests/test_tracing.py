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


def _fake_sdk(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    seen = {"attrs": [], "span": [], "end": []}

    class FakeSpan:
        def end(self, *, end_time):
            seen["end"].append(end_time)

    class FakeClient:
        def start_observation(self, *, name, input, output, level, status_message, metadata):
            seen["span"].append(dict(name=name, input=input, output=output, level=level,
                                     status_message=status_message, metadata=metadata))
            return FakeSpan()

    @contextlib.contextmanager
    def fake_propagate(*, user_id, trace_name, tags, metadata):
        seen["attrs"].append(dict(user_id=user_id, trace_name=trace_name, tags=tags, metadata=metadata))
        yield

    monkeypatch.setattr(tracing, "Langfuse", lambda **kw: FakeClient())
    monkeypatch.setattr(tracing, "propagate_attributes", fake_propagate)
    return seen


def test_trace_fields(monkeypatch):
    monkeypatch.setenv("ROUTER_THRESHOLD", "0.5")
    seen = _fake_sdk(monkeypatch)
    tracing.trace_chat("u1", "hi", "small", False, 0.25, "yo", None)
    assert seen["attrs"] == [dict(
        user_id="u1", trace_name="chat", tags=["tier:small", "cache:miss"],
        metadata={"tier": "small", "cache_hit": "False", "router_threshold": "0.5"})]
    assert seen["span"] == [dict(
        name="chat", input="hi", output="yo", level=None, status_message=None,
        metadata={"latency_s": 0.25})]
    assert len(seen["end"]) == 1 and isinstance(seen["end"][0], int)


def test_trace_error_fields(monkeypatch):
    seen = _fake_sdk(monkeypatch)
    tracing.trace_chat(None, "hi", "large", False, 1.0, None, "boom")
    assert seen["span"][0]["level"] == "ERROR" and seen["span"][0]["status_message"] == "boom"
    assert seen["attrs"][0]["tags"] == ["tier:large", "cache:miss"]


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


def _recorder(monkeypatch):
    calls = []
    monkeypatch.setattr(chat_app, "trace_chat", lambda **k: calls.append(k))
    return calls


def test_502_is_traced_as_error(wired, monkeypatch):  # noqa: F811
    cache, install, client = wired
    calls = _recorder(monkeypatch)
    install([_msg(None)])
    r = client.post("/chat", json={"text": "hello there", "use_tools": False})
    assert r.status_code == 502
    assert len(calls) == 1 and calls[0]["tier"] == "small" and calls[0]["error"]


def test_pick_tier_exception_is_traced(wired, monkeypatch):  # noqa: F811
    cache, install, client = wired
    calls = _recorder(monkeypatch)

    def boom(messages):
        raise RuntimeError("router died")

    monkeypatch.setattr(chat_app, "pick_tier", boom)
    quiet = TestClient(chat_app.app, raise_server_exceptions=False)
    assert quiet.post("/chat", json={"text": "hello there", "use_tools": False}).status_code == 500
    assert len(calls) == 1 and "router died" in calls[0]["error"] and calls[0]["tier"] == "unrouted"


def test_model_call_exception_is_traced(wired, monkeypatch):  # noqa: F811
    cache, install, client = wired
    calls = _recorder(monkeypatch)

    def boom(**kw):
        raise RuntimeError("litellm down")

    monkeypatch.setattr(chat_app, "llm_create", boom)
    quiet = TestClient(chat_app.app, raise_server_exceptions=False)
    assert quiet.post("/chat", json={"text": "hello there", "use_tools": False}).status_code == 500
    assert len(calls) == 1 and "litellm down" in calls[0]["error"]
