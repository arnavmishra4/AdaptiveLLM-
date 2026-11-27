# Langfuse tracing and dashboard

## Turn it on

1. Create a Langfuse project (cloud or self-hosted) and copy its keys.
2. Put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` (and `LANGFUSE_HOST` if not `https://cloud.langfuse.com`) in `.env`.
3. In `config.yaml`, uncomment `success_callback` and `failure_callback` under `litellm_settings`, then restart `litellm-proxy`.

Without keys, `router_app` tracing is a no-op. Leave the LiteLLM callbacks commented until keys exist: without keys LiteLLM still serves requests but logs a 401 export error on every call.

## What gets recorded

`router_app` records one trace named `chat` per `/chat` call, including cache hits and failures (errors are traced, then the HTTP response is unchanged).

- Tags: `tier:<small|medium|medium-eagle|large|cache>` (`tier:unrouted` if it failed before routing) and `cache:hit|miss`.
- `user_id` is set. Metadata: `tier`, `cache_hit`, `router_threshold` (strings).
- The `chat` span's duration is the request latency, so Langfuse's trace latency is real. Errors carry level ERROR and the exception text as status message.
- **Privacy:** the user's prompt text is sent to Langfuse as the trace input, and the reply as output.

Once the LiteLLM callbacks are enabled (see above), each model call is also a generation with model, tokens, cost and latency.

## Widgets to create (Dashboards > New dashboard > Add widget)

All widgets below use Traces unless noted, and only fields that are emitted.

| Widget | Metric | Filter / group by | Chart |
|---|---|---|---|
| p50 / p95 latency by tier | Latency p50 and p95 | Filter name = `chat`; group by tag (`tier:*`) | Bar |
| Routing share by tier | Count | Filter name = `chat`; group by tag (`tier:*`) | Pie |
| Cache hit rate | Count | Two big numbers: name = `chat` AND tag `cache:hit`, and name = `chat` (all). Rate = first / second | Big number |
| Error count | Count | Filter name = `chat` AND level = ERROR (or Observations view, level = ERROR) | Big number |
| Cost by tier per day | Total cost (Observations view) | Needs the LiteLLM callbacks enabled. Group by `model`; day granularity. Cost lives on the generations, not on `chat` traces, so tier is the underlying model name (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-8B`, `openai/gpt-oss-120b`) | Stacked bar |

Cache hits never reach LiteLLM, so they appear only in the trace widgets (tier `cache`) and cost nothing.

**Privacy:** traces send the full user prompt and the reply to Langfuse cloud. Do not enable tracing for data you may not share with a third party.
