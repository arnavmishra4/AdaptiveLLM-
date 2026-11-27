import asyncio
import json
import logging
import os
import time

from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import OpenAI
from pydantic import BaseModel

from classifier import TierRouter
from keys import context_hash, namespace, should_cache
from tracing import trace_chat

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_):
    warm_router()  # never raises
    yield


app = FastAPI(lifespan=lifespan)

SEMANTIC_CACHE_URL = os.environ.get("SEMANTIC_CACHE_URL", "http://semantic-cache:8090")
TOOLS_SERVER_URL = os.environ.get("TOOLS_SERVER_URL", "http://tools:8095/mcp")
LITELLM_URL = os.environ.get("LITELLM_URL", "http://litellm-proxy:4000")

_client = None


class ChatRequest(BaseModel):
    text: str
    history: list[dict] = []
    user_id: str | None = None
    use_tools: bool = True
    tier_override: str | None = None


def llm_create(**kwargs):
    global _client
    if _client is None:
        _client = OpenAI(base_url=LITELLM_URL, api_key=os.environ["LITELLM_MASTER_KEY"])
    raw = _client.chat.completions.with_raw_response.create(**kwargs)
    resp = raw.parse()
    resp.model = raw.headers.get("x-litellm-model-name", resp.model)  # the model that actually answered
    return resp


_router = None
_router_failed = False


def _fail(err):
    global _router_failed
    _router_failed = True
    log.error("router unavailable, routing everything to large: %r", err)


def warm_router():
    """Load the router once; on any error remember it and fall back to large."""
    global _router
    if _router is None and not _router_failed:
        try:
            _router = TierRouter(threshold=float(os.environ.get("ROUTER_THRESHOLD", "0.5")))
            _router.route([{"role": "user", "content": "warmup"}])
        except Exception as e:
            _router = None
            _fail(e)


def pick_tier(messages: list[dict]) -> str:
    warm_router()
    if _router is None:
        return "large"
    try:
        return _router.route(messages)
    except Exception as e:
        _fail(e)
        return "large"


def cache_check(text: str, ns: str, ctx: str) -> str | None:
    resp = requests.post(f"{SEMANTIC_CACHE_URL}/check", json={"text": text, "ns": ns, "ctx": ctx}, timeout=10)
    return resp.json().get("cached")


def cache_save(prompt: str, response: str, ns: str, ctx: str) -> None:
    requests.post(
        f"{SEMANTIC_CACHE_URL}/save",
        json={"prompt": prompt, "response": response, "ns": ns, "ctx": ctx},
        timeout=10,
    )


async def get_mcp_tools_as_openai_schema():
    async with streamable_http_client(TOOLS_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = await session.list_tools()
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.inputSchema}}
        for t in mcp_tools.tools
    ]


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    async with streamable_http_client(TOOLS_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return result.content[0].text if result.content else ""


def _optional(fn, *args):
    """The cache is an optimisation: if it is down, answer without it."""
    try:
        return fn(*args)
    except Exception as e:
        log.warning("cache unavailable: %r", e)
        return None


def _trace(req, tier, cache_hit, started, reply, error):
    try:
        trace_chat(user_id=req.user_id, text=req.text, tier=tier, cache_hit=cache_hit,
                   latency_s=time.perf_counter() - started, reply=reply, error=error)
    except Exception as e:  # tracing must never break /chat
        log.warning("tracing failed: %r", e)


@app.post("/chat")
async def chat(req: ChatRequest):
    started = time.perf_counter()
    tier = req.tier_override or "unrouted"
    try:
        ns, ctx = namespace(req.user_id), context_hash(req.history)
        cached = await asyncio.to_thread(_optional, cache_check, req.text, ns, ctx)
        if cached:
            tier = "cache"
            _trace(req, tier, True, started, cached, None)
            return _timed({"reply": cached, "model_used": "cache", "cache_hit": True}, started)

        messages = req.history + [{"role": "user", "content": req.text}]
        tier = req.tier_override or await asyncio.to_thread(pick_tier, messages)
        return await _answer(req, messages, tier, ns, ctx, started)
    except Exception as e:
        _trace(req, tier, False, started, None, repr(e))
        raise


async def _answer(req, messages, model_choice, ns, ctx, started):
    kwargs = {"model": model_choice, "messages": messages}
    if req.use_tools:
        kwargs["tools"] = await get_mcp_tools_as_openai_schema()

    resp = await asyncio.to_thread(llm_create, **kwargs)
    message = resp.choices[0].message
    used_tools = False
    while message.tool_calls:
        used_tools = True
        messages.append(message.model_dump())
        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments or "{}")
            result = await call_mcp_tool(tool_call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
        resp = await asyncio.to_thread(llm_create, **kwargs)
        message = resp.choices[0].message

    if not message.content:
        _trace(req, model_choice, False, started, None, "model returned no content")
        return JSONResponse(status_code=502, content={"error": "model returned no content", "model_used": model_choice})

    if should_cache(used_tools, req.text):
        await asyncio.to_thread(_optional, cache_save, req.text, message.content, ns, ctx)
    _trace(req, model_choice, False, started, message.content, None)
    return _timed({"reply": message.content, "model_used": model_choice, "served_model": getattr(resp, "model", None),
                   "cache_hit": False}, started)


def _timed(body: dict, started: float) -> JSONResponse:
    return JSONResponse(content=body, headers={"X-Server-Time": f"{time.perf_counter() - started:.4f}"})


@app.get("/health")
def health():
    return {"status": "ok"}
