import types

import pytest
from fastapi.testclient import TestClient

import app as chat_app


class FakeCache:
    def __init__(self):
        self.store = {}
        self.saves = []

    def check(self, text, ns, ctx):
        return self.store.get((ns, ctx, text))

    def save(self, prompt, response, ns, ctx):
        self.saves.append(prompt)
        self.store[(ns, ctx, prompt)] = response


def _msg(content=None, tool_calls=None):
    return types.SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        model_dump=lambda: {"role": "assistant", "content": content, "tool_calls": []},
    )


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=self.replies.pop(0))])


@pytest.fixture
def wired(monkeypatch):
    cache = FakeCache()
    monkeypatch.setattr(chat_app, "_router", types.SimpleNamespace(route=lambda messages: "small"))
    monkeypatch.setattr(chat_app, "cache_check", cache.check)
    monkeypatch.setattr(chat_app, "cache_save", cache.save)

    async def no_tools():
        return [{"type": "function", "function": {"name": "search_web", "parameters": {}}}]

    async def run_tool(name, args):
        return "tool result"

    monkeypatch.setattr(chat_app, "get_mcp_tools_as_openai_schema", no_tools)
    monkeypatch.setattr(chat_app, "call_mcp_tool", run_tool)

    def install(replies):
        llm = FakeLLM(replies)
        monkeypatch.setattr(chat_app, "llm_create", llm.create)
        return llm

    return cache, install, TestClient(chat_app.app)


def test_cache_miss_for_other_user(wired):
    cache, install, client = wired
    install([_msg("first"), _msg("second")])
    r1 = client.post("/chat", json={"text": "hello there", "user_id": "a", "use_tools": False}).json()
    r2 = client.post("/chat", json={"text": "hello there", "user_id": "b", "use_tools": False}).json()
    assert r1["cache_hit"] is False and r2["cache_hit"] is False
    assert r2["reply"] == "second"


def test_cache_hit_same_user_same_context(wired):
    cache, install, client = wired
    install([_msg("first")])
    client.post("/chat", json={"text": "hello there", "user_id": "a", "use_tools": False})
    r = client.post("/chat", json={"text": "hello there", "user_id": "a", "use_tools": False}).json()
    assert r == {"reply": "first", "model_used": "cache", "cache_hit": True}


def test_cache_miss_for_other_history(wired):
    cache, install, client = wired
    install([_msg("first"), _msg("second")])
    h = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    client.post("/chat", json={"text": "and the second?", "history": h, "use_tools": False})
    r = client.post("/chat", json={"text": "and the second?", "history": [], "use_tools": False}).json()
    assert r["cache_hit"] is False


def test_no_save_when_tools_used(wired):
    cache, install, client = wired
    call = types.SimpleNamespace(id="c1", function=types.SimpleNamespace(name="search_web", arguments="{}"))
    install([_msg(None, [call]), _msg("answer")])
    r = client.post("/chat", json={"text": "who won", "use_tools": True}).json()
    assert r["reply"] == "answer"
    assert cache.saves == []


def test_use_tools_false_sends_no_tools(wired):
    cache, install, client = wired
    llm = install([_msg("ok")])
    client.post("/chat", json={"text": "reverse a string", "use_tools": False})
    assert "tools" not in llm.calls[0]


def test_tier_override(wired):
    cache, install, client = wired
    llm = install([_msg("ok")])
    r = client.post("/chat", json={"text": "hi", "use_tools": False, "tier_override": "large"}).json()
    assert llm.calls[0]["model"] == "large" and r["model_used"] == "large"


def test_empty_model_content_returns_json_error(wired):
    cache, install, client = wired
    install([_msg(None)])
    r = client.post("/chat", json={"text": "hi", "use_tools": False})
    assert r.status_code == 502
    assert "error" in r.json()


def test_concurrent_requests_overlap(monkeypatch):
    """Blocking model calls must not serialize the event loop: 8 requests at 0.3 s each take ~0.3 s, not 2.4 s."""
    import asyncio
    import time

    import httpx

    monkeypatch.setattr(chat_app, "_router", types.SimpleNamespace(route=lambda messages: "small"))
    monkeypatch.setattr(chat_app, "cache_check", lambda *a: None)
    monkeypatch.setattr(chat_app, "cache_save", lambda *a: None)

    def slow_llm(**kw):
        time.sleep(0.3)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=_msg("ok"))])
    monkeypatch.setattr(chat_app, "llm_create", slow_llm)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=chat_app.app), base_url="http://t") as c:
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[c.post("/chat", json={"text": f"q{i}", "user_id": f"u{i}", "use_tools": False}) for i in range(8)])
            return time.perf_counter() - t0, rs
    took, rs = asyncio.run(go())
    assert all(r.status_code == 200 for r in rs)
    assert took < 1.2


def test_reply_reports_served_model(wired):
    cache, install, client = wired
    m = _msg("hi")
    llm = install([m])
    orig = llm.create
    llm_resp = lambda **kw: types.SimpleNamespace(choices=orig(**kw).choices, model="groq/openai/gpt-oss-120b")
    import app as a
    a.llm_create = llm_resp
    r = client.post("/chat", json={"text": "x", "user_id": "u", "use_tools": False}).json()
    assert r["served_model"] == "groq/openai/gpt-oss-120b"


def test_cache_down_still_answers(wired):
    cache, install, client = wired
    install([_msg("answer")])

    def down(*a):
        raise ConnectionError("cache unreachable")
    import app as a
    a.cache_check, a.cache_save = down, down
    r = client.post("/chat", json={"text": "x", "user_id": "u", "use_tools": False})
    assert r.status_code == 200 and r.json()["reply"] == "answer"
