# AdaptiveLLM

A cost-aware LLM gateway. Each request is routed to the cheapest tier that can answer it (small and medium self-hosted vLLM models on Modal, or a large model on Groq), repeat prompts can be served from a semantic cache, and models can call MCP tools. The repo also contains the benchmark that measures whether this saves money without losing accuracy.

> **Status:** experimental reference implementation. A GPU is optional (the `gpu` Compose profile runs vLLM locally); the default path uses Modal and Groq.

## Architecture

```text
Client
  |
  v
router_app :8080  (trained tier router, X-Server-Time header)
  |-- semantic-cache :8090 --> Redis Stack :6379
  |       | hit: return saved response
  |
  |-- tier router --> small | medium | medium-eagle | large
  |                         |
  |                         v
  |                  LiteLLM :4000 (fallbacks in config.yaml)
  |                   |                      |
  |                   v                      v
  |        Modal vLLM: small,          Groq: large
  |        medium, medium-eagle        (gpt-oss-120b)
  |
  `-- MCP tools :8095 --> SerpAPI web search

Prometheus :9090 <-- vLLM / LiteLLM --> Grafana :3000
```

## Prerequisites

- Docker Desktop or Docker Engine with Docker Compose v2
- A Modal account (self-hosted tiers) and a Groq API key (large tier)
- A Hugging Face token with access to the selected models
- A SerpAPI key if you want web-search tool calls
- Optional: an NVIDIA GPU with the NVIDIA Container Toolkit, only for `docker compose --profile gpu`

## Quick start

1. Clone and enter the repo.

   ```bash
   git clone https://github.com/arnavmishra4/AdaptiveLLM.git
   cd AdaptiveLLM
   ```

2. Deploy the Modal tiers and fill `.env` as described in the next section.

3. Start the gateway and send a request.

   ```bash
   docker compose up -d
   curl -X POST http://localhost:8080/chat -H "Content-Type: application/json" \
     -d '{"text":"Summarize the benefits of semantic caching.","use_tools":false}'
   ```

   The response has `reply`, `model_used` and `cache_hit`; the `X-Server-Time` header is the server-side seconds.

## Deploy the self-hosted tiers on Modal

The `small`, `medium` and `medium-eagle` tiers run as vLLM servers on [Modal](https://modal.com). `large` is Groq-hosted `openai/gpt-oss-120b` with low reasoning effort. Groq's free limits for it are 1,000 requests/day and 8,000 tokens/minute.

1. Create the Modal secret that holds the Hugging Face token and the bearer key for the vLLM endpoints:

   ```bash
   modal secret create adaptivellm HF_TOKEN=... VLLM_API_KEY=...
   ```

2. Deploy the servers:

   ```bash
   modal deploy serving/modal_app.py
   ```

3. Set the printed URLs in `.env`, with `/v1` appended, plus the Groq and LiteLLM keys:

   ```dotenv
   SMALL_URL=https://<small-url>/v1
   MEDIUM_URL=https://<medium-url>/v1
   MEDIUM_EAGLE_URL=https://<medium-eagle-url>/v1
   VLLM_API_KEY=...
   GROQ_API_KEY=...
   LITELLM_MASTER_KEY=...
   ```

4. Start the gateway. No local GPU is needed.

   ```bash
   docker compose up -d
   ```

   To run vLLM locally instead, use `docker compose --profile gpu up -d` (requires an NVIDIA GPU).

Details:

- vLLM is pinned to `0.34.0` in `serving/modal_app.py`.
- Modal functions request an L4 GPU and fall back to A10G when L4 capacity is short.
- Containers scale to zero after 2 minutes idle, so the first request after a pause waits for a cold start.
- Every endpoint requires the `VLLM_API_KEY` bearer token.

## API

### `POST /chat`

Routes a prompt, checks the semantic cache first, optionally runs MCP tools, and returns the response.

```json
{
  "text": "What are the latest developments in quantum computing?",
  "history": [
    {"role": "user", "content": "Earlier question"},
    {"role": "assistant", "content": "Earlier answer"}
  ]
}
```

`history` is optional. A cache hit reports `"model_used": "cache"`.

### Health checks

```bash
curl http://localhost:8080/health
curl http://localhost:8090/health
```

## Routing and caching

A trained router (embeddings truncated to 96 tokens) picks `small`, `medium` or `large`; `medium-eagle` is the medium model with EAGLE-3 speculative decoding, benchmarked as its own strategy. Before routing, `router_app` checks the semantic cache (Redis vector index, one-hour expiry) with the cosine-distance threshold from `results/cache_threshold.json`. LiteLLM fallbacks are set in `config.yaml`.

## Results

Source: results/2026-11-27/

Held-out test set of 200 prompts (GSM8K, MMLU, open-ended and code, with paraphrased repeats). Accuracy and cost carry confidence intervals (see Method and limits); differences inside them are not claims. Latency here is "computed" from saved per-request latencies plus measured overheads.

### Headline

- **Routing does not save money against a cheap hosted large model.** At list price, `always_large` (Groq `gpt-oss-120b`) is both the cheapest and the most accurate strategy: **$0.20 per 1k requests at accuracy 0.885**. Self-hosting the medium model on a rented GPU costs $2.37 per 1k with one request in flight and $0.30 with eight, at accuracy 0.87.
- **EAGLE-3 nearly doubles decode speed at no quality cost:** 29.9 → 56.5 tokens/s (1.89×), median latency 9.5 s → 5.26 s, same accuracy (0.87).
- **The v1 cache threshold was unsafe:** at 0.15 it returned a wrong cached answer for 29.4% of non-paraphrase pairs on QQP and 53.7% on PAWS. The tuned threshold leaves the cache effectively off.

### Cost and quality by strategy

| Strategy | Accuracy (interval) | Cost / 1k, c=1 | Cost / 1k, c=8 | p50 / p95 latency (s, computed) |
|---|---|---|---|---|
| always_small | 0.665 (0.597–0.727) | $0.57 | $0.07 | 2.5 / 4.2 |
| always_medium | 0.87 (0.816–0.910) | $2.37 | $0.30 | 9.5 / 23.2 |
| always_large | **0.885** (0.833–0.922) | **$0.20** | **$0.20** | 14.5 / 51.4 |
| random | 0.785 (0.723–0.836) | $1.07 | $0.19 | 8.7 / 28.0 |
| prompted_v1 (old router) | 0.695 (0.628–0.755) | $0.51 | $0.09 | 3.1 / 18.1 |
| prompted_3tier | 0.67 (0.602–0.731) | $0.59 | $0.07 | 2.7 / 4.4 |
| router (trained) | 0.75 (0.686–0.805) | $1.34 | $0.17 | 3.3 / 17.2 |
| router_cache | 0.75 (0.686–0.805) | $1.34 | $0.17 | 3.6 / 17.5 |
| router_cache_eagle | 0.75 (0.686–0.805) | $0.90 | $0.11 | 3.5 / 11.2 |
| router_cache_v1default | 0.73 (0.665–0.787) | $1.07 | $0.13 | 3.1 / 17.1 |
| router_small_large (post-hoc fix row) | 0.76 (0.696–0.814) | $0.45 | $0.13 | 3.3 / 42.9 |

- `router` and `router_cache` have the same accuracy and cost because the tuned cache threshold is 0.0, so the cache never hits; `router_cache` only adds the lookup time.
- The trained router sends 61.5% of test prompts to `small` and 38.5% to `medium`, and none to `large`.
- `router_small_large` sends the router's `medium` picks to Groq instead of a self-hosted GPU. It was added after seeing the results, as the spec's fix-it-honestly row, and is not a headline. At eight in flight it costs less than `always_large` but is clearly less accurate.
- The prompted baselines are small chat models choosing a tier; their picks are not exactly repeatable between runs (re-running moved `prompted_v1` from 0.72 to 0.695).

![Cost vs quality](results/2026-11-27/cost_vs_quality.png)

### EAGLE-3

Qwen3-8B with `RedHatAI/Qwen3-8B-speculator.eagle3` on vLLM, same GPU type with and without:

| | Without | With EAGLE-3 |
|---|---|---|
| Decode speed (tokens/s, median) | 29.9 | **56.5** (1.89×) |
| Median latency (s) | 9.5 | **5.26** |
| Median time to first token (s) | 0.62 | 0.62 |
| Draft acceptance rate | – | 0.31 |

It needs a higher GPU memory setting than the plain server; see Method and limits.

### Semantic cache

| Threshold (cosine distance) | QQP hit rate | QQP false-hit rate | PAWS false-hit rate |
|---|---|---|---|
| 0.15 (v1 default) | 70.1% | 29.4% | 53.7% |
| 0.0 (tuned, see Method and limits) | 0.1% | 0.0% | 12.8% |

On the test set the v1 threshold served 19.5% of requests from cache, and 33.3% of those hits were wrong.

![Cache curve](results/2026-11-27/cache_curve.png)

### Router accuracy and latency

- Five-fold cross-validated accuracy on the 300 training labels: 0.527. The labels (smallest tier that passed) are noisy at this size; growing the labeled set is the next step.
- Router overhead: 14.0 ms per request on CPU (mean, test prompts).

### Live latency

LIVE_PENDING

Every number in this section is checked against the files named above by `tests/test_readme_numbers.py`.

## Method and limits

- **Costing is at list price.** Groq `gpt-oss-120b` is priced at $0.15 / $0.60 per million input / output tokens as if paid, although the free tier was used. Modal GPUs are priced per second: L4 $0.000222/s, and A10G from Modal's "Nvidia A10" row, $0.000306/s. Prices live in `bench/prices.yaml`.
- **Small sample.** The router trains on 300 prompts and is tested on 200 prompts. Answers are capped at 1024 tokens for every tier (300 cut off correct reasoning). Accuracy carries 95% Wilson intervals and cost carries 95% bootstrap intervals; differences inside the intervals are not claims.
- **Computed vs measured latency.** Latency in `summary.csv` is "computed": saved per-request latencies from the answer runs plus measured overheads. Latency from `bench/live.py` is "measured": real requests through `POST :8080/chat` with `use_tools=false`, at concurrency 1 and 8 after a warmup.
- **Cold start and idle cost are separate.** Cold start is measured once on its own, and idle billing is typed by hand into `results/<date>/modal_usage.json` (for example `{"idle_cost_usd": 0.42, "note": "from the Modal usage page"}`). Neither is mixed into per-request cost.
- **Overheads are always paid.** Cache lookup and routing overhead (`overheads.json`) are added to every request that uses them, cache hits included.
- **Failures count.** A failed or missing request is wrong, and its cost is still counted.
- **Judging.** `always_large` is its own judge on open-ended and code prompts, so its accuracy there is 1.0 by construction. A cache hit on an open or code prompt reuses the original's grade.
- **Cache threshold.** The rule is the largest cosine-distance threshold with at most 1% false hits on QQP. No threshold meets it, so it is 0.0 and the semantic cache is effectively off. The v1 default of 0.15 was measured at 29.4% false hits on QQP and 53.7% on PAWS (`results/cache_threshold.json`).
- **Router speed.** Router embeddings are truncated to 96 tokens to fit a CPU budget of 20 ms. On a laptop the median is under that, but the 95th percentile varies with background load (17–23 ms seen), so the test checks the median.
- **EAGLE-3 memory.** The EAGLE-3 server runs with `--gpu-memory-utilization 0.95`; at 0.9 the target and draft weights leave too little KV cache for the 4096-token context and vLLM refuses to start.
- **Large tier.** `gpt-oss-120b` on Groq, because `llama-3.3-70b` was retired there.

## Reproduce

The labeling and answer runs are resumable and rate-limited, so they run daily:

```bash
scripts/daily_run.sh          # runs bench.pipeline until Groq's daily cap
# ops/com.adaptivellm.daily.plist schedules it with launchd (copy to ~/Library/LaunchAgents)
python -m bench.replay --date YYYY-MM-DD   # results/<date>/summary.csv, overheads.json
python -m bench.live --date YYYY-MM-DD     # results/<date>/live.json (needs the stack up)
python -m bench.plots --date YYYY-MM-DD    # PNG plots
```

## Observability

- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`
- GPU metrics (only with `--profile gpu`): DCGM Exporter at `http://localhost:9835/metrics`

Optional Langfuse tracing (per-request traces, cost and latency by tier): see [docs/langfuse-dashboard.md](docs/langfuse-dashboard.md). It is off unless the `LANGFUSE_*` keys are set.

The Prometheus configuration scrapes vLLM, LiteLLM and (gpu profile) DCGM Exporter every 15 seconds. The vLLM and GPU targets exist only when the `gpu` profile is running.

## Project layout

```text
.
├── Agentic_tools/       # MCP server and SerpAPI-backed web-search tool
├── bench/              # replay, live latency, plots
├── observability/       # Prometheus scrape configuration
├── router_app/          # FastAPI chat API and trained tier router
├── semantic_cache/      # FastAPI cache service and Redis vector index
├── config.yaml          # LiteLLM model and fallback configuration
├── docker-compose.yml   # Full local deployment
└── main.py              # Minimal interactive client
```

## Configuration notes

- Keep `.env` private. Do not commit tokens, API keys, or local cache paths.
- `config.yaml` controls LiteLLM models and fallback behavior. Change it to use a different cloud provider or local model.
- EAGLE-3 runs as its own Modal endpoint (`medium-eagle`); `docker-compose.live.yml` points the `medium` tier at it for the live run.
- GPU resource declarations in `docker-compose.yml` require NVIDIA Container Toolkit support.

## Known limitations

- The router, embedding model, and vLLM model each download independently on first use; cold starts are significant.
- The cache key covers the user, the prior turns and the last message, but the tuned threshold is 0.0, so in practice only near-identical prompts hit.
- Treat the included configuration as a development setup. Use a secret manager, authentication, TLS, rate limits, and persistent monitoring before exposing it publicly.

## Contributing

Issues and pull requests are welcome. For changes that affect routing, cache behavior, or model configuration, include a reproducible request and note the local/cloud model used.

## License

No license has been specified yet. Add one before distributing or accepting external contributions.
