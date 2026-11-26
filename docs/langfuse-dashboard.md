# Langfuse tracing and dashboard

## Turn it on

1. Create a Langfuse project (cloud or self-hosted) and copy its keys.
2. Put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` (and `LANGFUSE_HOST` if not `https://cloud.langfuse.com`) in `.env`.
3. In `config.yaml`, uncomment `success_callback` and `failure_callback` under `litellm_settings`, then restart `litellm-proxy`.

Without keys, `router_app` tracing is a no-op. Leave the LiteLLM callbacks commented until keys exist: without keys LiteLLM still serves requests but logs a 401 export error on every call.

## What gets recorded

- `router_app`: one trace named `chat` per `/chat` call (cache hits included). Tags `tier:<small|medium|medium-eagle|large|cache>` and `cache:hit|miss`; `user_id` set; metadata `tier`, `cache_hit`, `router_threshold`; errors have level ERROR.
- LiteLLM: one generation per model call with model, tokens, cost and latency.

## Widgets to create (Dashboards > New dashboard > Add widget)

| Widget | View | Metric | Group by / filter | Chart |
|---|---|---|---|---|
| Cost by tier per day | Observations | Total cost | Group by `model`; time dimension day | Stacked bar |
| p50 / p95 latency by tier | Observations | Latency p50 and p95 | Group by `model` | Line / bar |
| Cache hit rate | Traces | Count | Filter tags contains `cache:hit`, divided by the count of all traces named `chat` (make two Count widgets, or one big-number each, and divide) | Big number |
| Routing share by tier | Traces | Count | Filter name = `chat`; group by tag (`tier:*`) | Pie |
| Error count | Observations | Count | Filter level = `ERROR` | Big number / bar |

Notes: `model` is the LiteLLM-reported model name; for the self-hosted tiers it shows the underlying model (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-8B`, `openai/gpt-oss-120b`), so map them to tiers when reading. Cache hits never reach LiteLLM, so they appear only in the Traces widgets (tier `cache`).
