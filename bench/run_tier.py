"""Resumable benchmark runner: one tier, one prompt file, appends rows to a jsonl."""
import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import openai

from bench import metrics_parse


MAX_TOKENS = 1024
OLD_CAP = 300  # legacy rows had no max_tokens key and were cut at this many tokens


def is_done(row):
    """A finished, trustworthy answer row: no error, and not cut by the old 300-token cap."""
    if row.get("error") is not None:
        return False
    if "max_tokens" in row:
        return row["max_tokens"] == MAX_TOKENS
    ct = row.get("completion_tokens")
    return ct is not None and ct < OLD_CAP


# What each tier must be served by. LiteLLM falls back silently (large -> medium under Groq's per-minute cap
# put medium answers in the 2026-11-27 large test file), so every call disables fallbacks and checks the server.
EXPECTED_MODEL = {"small": "Qwen2.5-1.5B", "medium": "Qwen3-8B", "medium-eagle": "Qwen3-8B", "large": "gpt-oss-120b"}


class WrongModel(RuntimeError):
    pass


def check_served(tier, headers):
    """Return the served model name, or raise WrongModel if another deployment answered."""
    name, base = headers.get("x-litellm-model-name", ""), headers.get("x-litellm-model-api-base", "")
    if EXPECTED_MODEL[tier] not in name or ("medium-eagle" in base) != (tier == "medium-eagle"):
        raise WrongModel(f"{tier} served by {name or 'unknown'}")
    return name


def _client():
    return openai.OpenAI(base_url="http://localhost:4000", api_key=os.environ["LITELLM_MASTER_KEY"],
                         timeout=120, max_retries=0)


def _ask(client, tier, messages):
    t0 = time.perf_counter()
    ttft, parts, usage, finish = None, [], None, None
    stream = client.chat.completions.create(
        model=tier, messages=messages, max_tokens=MAX_TOKENS, temperature=0,
        stream=True, stream_options={"include_usage": True}, extra_body={"disable_fallbacks": True})
    served = check_served(tier, stream.response.headers)
    for ch in stream:
        if ch.choices and ch.choices[0].delta.content:
            if ttft is None:
                ttft = time.perf_counter() - t0
            parts.append(ch.choices[0].delta.content)
        if ch.choices and getattr(ch.choices[0], "finish_reason", None):
            finish = ch.choices[0].finish_reason
        if ch.usage:
            usage = ch.usage
    return {"content": "".join(parts), "latency_s": time.perf_counter() - t0, "ttft_s": ttft,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "max_tokens": MAX_TOKENS, "finish_reason": finish, "served_model": served}


def _snap(fetch, tier):
    """Spec-decode counters for a self-hosted tier; never raises (metrics are optional)."""
    try:
        text = fetch(tier)
        return metrics_parse.parse_spec_decode(text) if text else {}
    except Exception as e:
        print(f"metrics snapshot failed for {tier}: {e!r}")
        return {}


def _record(side, before, after, rows):
    """Add this segment's spec-decode delta to the sidecar; bad deltas are logged, not added."""
    if not before or not after:
        return
    tot = json.loads(side.read_text()) if side.exists() else {}
    d = metrics_parse.spec_delta(before, after)
    if "reason" in d:
        tot.setdefault("reasons", []).append(d["reason"])
    else:
        tot["accepted_tokens"] = tot.get("accepted_tokens", 0) + d["accepted_tokens"]
        tot["draft_tokens"] = tot.get("draft_tokens", 0) + d["draft_tokens"]
        tot["acceptance_rate"] = tot["accepted_tokens"] / tot["draft_tokens"]
        tot["segments"] = tot.get("segments", 0) + 1
        tot["rows_covered"] = tot.get("rows_covered", 0) + rows
    side.write_text(json.dumps(tot))


def run_tier(prompts_path, tier, out_path, rpm, tpm, warmup=True, client=None, sleep=time.sleep, clock=time.monotonic,
             metrics_fetch=metrics_parse.fetch_metrics):
    client = client or _client()
    prompts = [json.loads(l) for l in open(prompts_path)]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    good = []  # keep only done rows; errored and cut-at-old-cap ones are redone, a torn last line is dropped
    for l in (open(out) if out.exists() else []):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if is_done(r):
            good.append(r)
    tmp = Path(str(out) + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in good))
    os.replace(tmp, out)
    done = {r["id"] for r in good}
    todo = [p for p in prompts if p["id"] not in done]
    if warmup and todo:
        try:
            _ask(client, tier, [{"role": "user", "content": "Say hi."}])
        except Exception:
            pass
    before = _snap(metrics_fetch, tier) if todo else {}
    last, window = None, deque()  # window: (time, tokens) within the last 60 s
    with out.open("a") as f:
        for p in todo:
            est = sum(len(m["content"]) for m in p["messages"]) // 4 + 300
            while True:
                now = clock()
                while window and now - window[0][0] >= 60:
                    window.popleft()
                wait = max(0, last + 60 / rpm - now) if last is not None else 0
                if window and sum(t for _, t in window) + est > tpm:
                    wait = max(wait, window[0][0] + 60 - now)
                if wait <= 0:
                    break
                sleep(wait)
            last = clock()
            row = {"id": p["id"], "tier": tier, "content": None, "latency_s": None, "ttft_s": None,
                   "prompt_tokens": None, "completion_tokens": None, "ts": time.time(), "error": None}
            rate_tries, timeouts = 0, 0
            while True:
                try:
                    row.update(_ask(client, tier, p["messages"]))
                    break
                except openai.RateLimitError:
                    rate_tries += 1
                    if rate_tries >= 5:
                        f.flush()
                        raise SystemExit(f"rate limit (or daily cap) after 5 tries; rerun to resume ({out_path})")
                    sleep(15 * rate_tries)  # Groq limits tokens per 60 s window
                except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                    timeouts += 1  # timeout / dropped connection / 5xx (cold Modal): retry once
                    if timeouts > 1:
                        row["error"] = repr(e)
                        break
                except openai.APIStatusError as e:
                    timeouts += 1
                    if e.status_code < 500 or timeouts > 1:
                        row["error"] = repr(e)
                        break
                except Exception as e:
                    row["error"] = repr(e)
                    break
            window.append((clock(), (row["prompt_tokens"] or 0) + (row["completion_tokens"] or 0) or est))
            row["decode_tok_s"] = metrics_parse.decode_rate(row["completion_tokens"], row["latency_s"], row["ttft_s"])
            f.write(json.dumps(row) + "\n")
            f.flush()
    if todo:
        _record(Path(str(out) + ".metrics.json"), before, _snap(metrics_fetch, tier), len(todo))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rpm", type=int, required=True)
    ap.add_argument("--tpm", type=int, required=True)
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    run_tier(a.prompts, a.tier, a.out, a.rpm, a.tpm, warmup=not a.no_warmup)
