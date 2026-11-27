# AdaptiveLLM

A cost-aware LLM gateway. Each request is routed to the cheapest tier that can answer it (small and medium self-hosted vLLM models on Modal, or a large model on Groq), repeat prompts can be served from a semantic cache, and models can call MCP tools. The repo also contains the benchmark that measures whether this saves money without losing accuracy.

> **Status:** experimental reference implementation. A GPU is optional (the `gpu` Compose profile runs vLLM locally); the default path uses Modal and Groq.

Live demo: https://adaptivellm.vercel.app (recorded mode: replays the real benchmark answers; live mode is off until the GPU endpoints are redeployed). Deploy notes: [docs/demo-deploy.md](docs/demo-deploy.md).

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

Test set of 200 prompts, 9 strategies, priced at list price on an L4 GPU (the `cost_per_1k_a10g` column in `summary.csv` has A10G prices). Cost is US dollars per 1k requests. Concurrency 8 assumes 8 requests share one GPU perfectly, so its GPU cost is a lower bound; the Groq large tier is billed per token and costs the same at both levels. Latency is computed from saved per-request latencies plus measured overheads, not measured end to end: the live run (`bench/live.py`) was skipped to save GPU credit. Brackets are 95% intervals.

| Strategy | Accuracy | Cost / 1k, concurrency 1 | Cost / 1k, concurrency 8 | p50 latency | p95 latency |
|---|---|---|---|---|---|
| `always_large` (Groq) | 90% [85.1%–93.4%] | 0.186 [0.162–0.210] | 0.186 [0.162–0.210] | 0.73 s | 2.59 s |
| `always_small` | 47% [40.2%–53.9%] | 0.565 [0.534–0.597] | 0.071 [0.067–0.075] | 2.50 s | 4.22 s |
| `always_medium` | 63% [56.1%–69.4%] | 2.373 [2.203–2.552] | 0.297 [0.275–0.319] | 9.50 s | 23.20 s |
| `router_cache_eagle` | 76% [69.6%–81.4%] | 0.564 [0.509–0.623] | 0.164 [0.142–0.189] | 3.11 s | 7.21 s |
| `router_small_large` | 77% [70.7%–82.3%] | 0.420 [0.384–0.457] | 0.161 [0.138–0.185] | 2.09 s | 3.73 s |
| `prompted_v1` | 56% [49.1%–62.7%] | 0.483 [0.451–0.519] | 0.084 [0.075–0.095] | 2.58 s | 4.18 s |

**Headline.** At one request per GPU, always sending to the large model on Groq is the cheapest, the fastest (lowest computed p50 and p95) and the most accurate strategy; its accuracy and cost intervals separate from every other strategy. When 8 requests share a GPU, the router's point estimate drops below always-large ($0.164 vs $0.186 per 1k), but the cost intervals overlap and accuracy is clearly lower (76% vs 90%). Under this cost model the break-even concurrency for `router_cache_eagle` against `always_large` lies between the two measured levels, toward the upper end, so routing only pays off on a well-shared GPU, and then trades accuracy for a small saving. The open-ended and code prompts are judged by the large model against its own answer, which inflates its score there (see Method and limits).

**EAGLE-3.** Speculative decoding on the medium model gave a 1.89× throughput speedup (56.5 vs 29.9 tok/s), with a 30.8% draft acceptance rate. Median latency fell from 9.50 s to 5.26 s and accuracy was unchanged at 63% with and without it (`eagle.json`).

**Routing share.** The trained router (`router_cache_eagle`) sent 51% of prompts to small, 12% to medium-eagle and 37% to large; the two-tier `router_small_large` sent 51% to small and 49% to large. The prompted router `prompted_v1` sent 84% to small, which is why it is cheap and inaccurate. The trained router adds 13.4 ms per request, against 405 ms for `prompted_v1` and 227 ms for `prompted_3tier`, which call an LLM to decide (`overheads.json`).

**Router quality.** In cross-validation on the 300 training labels the router reached 60.3% accuracy at picking the right tier, above the majority-class baseline (46.7%) but below simply picking the most common tier per prompt category (64.0%) (`results/router_cv.json`). The router did not beat the category baseline; the likely cause is too few training labels.

**Cache.** At the tuned threshold the cache hit rate is 0%, so `router_cache` costs the same as `router` and only adds the lookup time (342 ms). The v1 default threshold's false-hit rates are in Method and limits.

Plots: [cost vs quality](results/2026-11-27/cost_vs_quality.png), [routing share](results/2026-11-27/routing_share.png), [cache curve](results/2026-11-27/cache_curve.png).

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

## Demo

A static results page plus a capped live API. Deploy steps and Modal proxy auth: [docs/demo-deploy.md](docs/demo-deploy.md).
