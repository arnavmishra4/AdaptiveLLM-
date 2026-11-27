"""Live demo API: /route picks a tier, /live streams the picked tier and the large model side by side."""
import asyncio
import contextlib
import contextvars
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import yaml
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, StringConstraints

ROOT = Path(__file__).resolve().parents[2]  # repo root locally; /app in the Docker image
for p in (ROOT, ROOT / "router_app"):
    sys.path.insert(0, str(p))
from bench.cost import request_cost  # noqa: E402
from classifier import TierRouter, build_text, embed  # noqa: E402

GLOBAL_CAP, IP_CAP, MAX_CHARS, MAX_TOKENS = 30, 5, 2000, 300
COLD_START_S, WAIT_S = 180, 5
PRICES = yaml.safe_load((ROOT / "bench" / "prices.yaml").read_text())

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Req(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CHARS)]


# ---- routing ----
_router = None


def classify(prompt: str):
    """Blocking (CPU embed): call through asyncio.to_thread."""
    global _router
    if _router is None:
        _router = TierRouter(ROOT / "router_app" / "artifacts" / "router.joblib")
    raw = _router.clf.predict_proba(embed([build_text([{"role": "user", "content": prompt}])]))[0]
    probs = {str(c): float(p) for c, p in zip(_router.clf.classes_, raw)}
    pick = _router.pick(probs)  # same rule as TierRouter.route, without a second embed
    return ("medium-eagle" if pick == "medium" else pick), probs


@app.post("/route")
async def route(req: Req):
    t = time.perf_counter()
    pick, probs = await asyncio.to_thread(classify, req.prompt)
    return {"pick": pick, "probs": probs, "route_ms": round((time.perf_counter() - t) * 1000, 1)}


# ---- caps (in memory, keyed by UTC date; ponytail: resets on restart, use a store if the Space sleeps often) ----
_caps = {"day": None, "total": 0, "ip": {}}


def _today():
    return datetime.now(timezone.utc).date().isoformat()


def _roll():
    if _caps["day"] != _today():
        _caps.update(day=_today(), total=0, ip={})


def client_ip(request: Request):
    xff = request.headers.get("x-forwarded-for")
    return xff.split(",")[0].strip() if xff else (request.client.host if request.client else "unknown")


@app.get("/health")
def health():
    _roll()
    return {"ok": True, "live_left_today": GLOBAL_CAP - _caps["total"]}


# ---- upstream ----
# the real complete_stream records token usage here; each lane task has its own dict
_usage = contextvars.ContextVar("usage")
_clients = {}


def _client(tier):
    from openai import AsyncOpenAI

    if tier not in _clients:
        e = os.environ
        if e.get("DEMO_BACKEND", "direct") == "litellm":
            _clients[tier] = AsyncOpenAI(base_url=e.get("LITELLM_URL", "http://localhost:4000"), api_key=e["LITELLM_MASTER_KEY"])
        elif tier == "large":
            _clients[tier] = AsyncOpenAI(base_url="https://api.groq.com/openai/v1", api_key=e["GROQ_API_KEY"])
        else:
            url = e["SMALL_URL"] if tier == "small" else e["MEDIUM_EAGLE_URL"]
            _clients[tier] = AsyncOpenAI(
                base_url=url, api_key=e["VLLM_API_KEY"],
                default_headers={"Modal-Key": e["MODAL_KEY"], "Modal-Secret": e["MODAL_SECRET"]},
            )
    return _clients[tier]


async def complete_stream(tier, prompt):
    litellm = os.environ.get("DEMO_BACKEND", "direct") == "litellm"
    if litellm:
        model, extra = tier, {"disable_fallbacks": True}
    else:
        model = {"small": "Qwen/Qwen2.5-1.5B-Instruct", "medium-eagle": "Qwen/Qwen3-8B", "large": "openai/gpt-oss-120b"}[tier]
        extra = {"include_reasoning": False, "reasoning_effort": "low"} if tier == "large" else {}
    if tier == "medium-eagle":
        extra = {**extra, "chat_template_kwargs": {"enable_thinking": False}}
    stream = await _client(tier).chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS, stream=True,
        stream_options={"include_usage": True}, extra_body=extra,
    )
    try:
        async for chunk in stream:
            if chunk.usage:
                _usage.get().update(prompt_tokens=chunk.usage.prompt_tokens, completion_tokens=chunk.usage.completion_tokens)
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    finally:
        await stream.close()  # closing this generator alone would leave the HTTP response (and the model) running


def _error_message(exc):
    # never str(exc): upstream messages can echo headers or keys
    code = getattr(exc, "status_code", None)
    if code == 429:
        return "The model is rate limited right now, try again in a minute."
    return f"Upstream error ({code})" if code else f"Upstream error ({type(exc).__name__})"


async def lane(name, tier, prompt, out: asyncio.Queue):
    usage = {}
    _usage.set(usage)
    await out.put({"lane": name, "type": "tier", "tier": tier})
    t0 = time.perf_counter()
    ttft = None
    it = complete_stream(tier, prompt).__aiter__()
    budget = COLD_START_S if tier != "large" else float("inf")  # only self-hosted tiers cold-start
    pending = asyncio.ensure_future(it.__anext__())
    try:
        while True:
            while ttft is None:  # before the first token: "waiting" every WAIT_S until the budget runs out
                left = budget - (time.perf_counter() - t0)
                if left <= 0:
                    pending.cancel()
                    raise TimeoutError
                done, _ = await asyncio.wait({pending}, timeout=min(WAIT_S, left))
                if done:
                    break
                await out.put({"lane": name, "type": "waiting"})
            text = await pending
            if ttft is None:
                ttft = time.perf_counter() - t0
            await out.put({"lane": name, "type": "token", "text": text})
            pending = asyncio.ensure_future(it.__anext__())
    except StopAsyncIteration:
        latency = time.perf_counter() - t0
        tin, tout = usage.get("prompt_tokens"), usage.get("completion_tokens")
        row = {"latency_s": latency, "prompt_tokens": tin, "completion_tokens": tout, "error": None}
        try:
            cost = request_cost(row, tier, 1, PRICES)
        except ValueError:  # token counts missing (large): report null rather than guess
            cost = None
        await out.put({"lane": name, "type": "done", "latency_s": round(latency, 3),
                       "ttft_s": None if ttft is None else round(ttft, 3), "tokens_in": tin, "tokens": tout, "cost": cost})
    except TimeoutError:
        await out.put({"lane": name, "type": "error", "message": "GPU did not start in time, please retry."})
    except Exception as exc:  # noqa: BLE001
        await out.put({"lane": name, "type": "error", "message": _error_message(exc)})
    finally:
        # stop the upstream model: settle the pending read, then close the stream (aclose fails while a read is running)
        pending.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await pending
        with contextlib.suppress(Exception):
            await it.aclose()
        await out.put(None)


def _over_cap(ip):
    _roll()
    if _caps["ip"].get(ip, 0) >= IP_CAP:
        return JSONResponse({"message": f"Limit of {IP_CAP} live runs per day reached, come back tomorrow."}, status_code=429)
    if _caps["total"] >= GLOBAL_CAP:
        return JSONResponse({"message": "Today's live demo budget is used up, come back tomorrow."}, status_code=429)
    return None


@app.post("/live")
async def live(req: Req, request: Request):
    ip = client_ip(request)
    if over := _over_cap(ip):
        return over
    pick, _ = await asyncio.to_thread(classify, req.prompt)
    # count the run only once classify worked; re-check because other requests ran during the await
    if over := _over_cap(ip):
        return over
    _caps["total"] += 1
    _caps["ip"][ip] = _caps["ip"].get(ip, 0) + 1

    async def events():
        q = asyncio.Queue()
        tasks = [asyncio.create_task(lane("pick", pick, req.prompt, q)), asyncio.create_task(lane("large", "large", req.prompt, q))]
        try:
            finished = 0
            while finished < 2:
                ev = await q.get()
                if ev is None:
                    finished += 1
                else:
                    yield f"data: {json.dumps(ev)}\n\n"
            yield 'data: {"type": "end"}\n\n'
        finally:
            for t in tasks:
                t.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
