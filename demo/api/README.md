---
title: AdaptiveLLM Live Demo API
sdk: docker
app_port: 7860
---

Live API for the AdaptiveLLM demo page. `POST /route`, `POST /live` (SSE), `GET /health`.

Env: `DEMO_BACKEND` (`direct` or `litellm`), `SMALL_URL`, `MEDIUM_EAGLE_URL`, `VLLM_API_KEY`,
`MODAL_KEY`, `MODAL_SECRET`, `GROQ_API_KEY`, `LITELLM_URL`, `LITELLM_MASTER_KEY`, `ALLOWED_ORIGINS`.

Caps: 30 live runs per UTC day overall, 5 per IP, 2,000 characters, 300 output tokens.
