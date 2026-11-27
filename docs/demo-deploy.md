# Deploying the demo

Three pieces: the Modal vLLM tiers (see the README), a static page on Vercel, and a live API on a Hugging Face Space.

## 1. Modal proxy auth

The Modal endpoints require a proxy auth token, so nobody else can spend your GPU time.

1. Modal dashboard, Settings, Proxy Auth Tokens, create a token. Keep the token id and secret.
2. `modal deploy serving/modal_app.py` (needs the `adaptivellm` secret with `HF_TOKEN` and `VLLM_API_KEY`).
3. Set `MODAL_KEY` (token id) and `MODAL_SECRET` (token secret) in `.env`; `config.yaml` sends them as `Modal-Key` / `Modal-Secret` headers to every self-hosted tier.
4. In the Modal dashboard, set the workspace spend limit to $30.

When you are not demoing, run:

```bash
modal app stop adaptivellm
```

## 2. Data for the page

```bash
python -m demo.export --date 2026-11-27
```

## 3. Live API (Hugging Face Space)

`demo/api` is a Docker Space (the front matter in its README configures it). Push that folder to a Space and add these as Space secrets:

| Env | Meaning |
| --- | --- |
| `DEMO_BACKEND` | `direct` (call the tiers straight) or `litellm` |
| `SMALL_URL`, `MEDIUM_EAGLE_URL` | Modal URLs, with `/v1` appended |
| `VLLM_API_KEY` | bearer key set in the Modal secret |
| `MODAL_KEY`, `MODAL_SECRET` | Modal proxy auth token |
| `GROQ_API_KEY` | `large` tier |
| `LITELLM_URL`, `LITELLM_MASTER_KEY` | only when `DEMO_BACKEND=litellm` |
| `ALLOWED_ORIGINS` | your Vercel URL, e.g. `https://<project>.vercel.app` |

With `DEMO_BACKEND=litellm`, the LiteLLM host also needs `MODAL_KEY` and `MODAL_SECRET` in its environment (it forwards them to Modal).

Live caps: 30 runs per day overall, 5 per IP per day.

## 4. Static page (Vercel)

1. Edit `demo/web/config.js`: `window.DEMO_API = "https://<space>.hf.space";`
2. `vercel deploy demo/web`
3. Put the resulting URL in the Space's `ALLOWED_ORIGINS`.
