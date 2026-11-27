"""Self-hosted tiers on Modal: OpenAI-compatible vLLM servers that scale to zero.

Deploy:  modal deploy serving/modal_app.py
Needs a Modal secret named `adaptivellm` holding HF_TOKEN and VLLM_API_KEY.
Endpoints also require a Modal proxy auth token (Modal-Key / Modal-Secret headers).
"""
import subprocess

import modal

VLLM_VERSION = "0.34.0"
GPU = ["L4", "A10G"]  # fall back when L4 capacity is short

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
hf_cache = modal.Volume.from_name("adaptivellm-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("adaptivellm-vllm-cache", create_if_missing=True)
app = modal.App("adaptivellm")

COMMON = dict(
    image=image,
    gpu=GPU,
    scaledown_window=120,
    timeout=60 * 60,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("adaptivellm")],
)

EAGLE = '{"model":"RedHatAI/Qwen3-8B-speculator.eagle3","method":"eagle3","num_speculative_tokens":5}'


def _serve(model: str, *extra: str, mem: str = "0.9") -> None:
    cmd = [
        "vllm", "serve", model,
        "--host", "0.0.0.0", "--port", "8000",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", mem,
        "--api-key", "$VLLM_API_KEY",
        *extra,
    ]
    subprocess.Popen(" ".join(cmd), shell=True)


@app.function(**COMMON)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=15 * 60, requires_proxy_auth=True)
def small():
    _serve("Qwen/Qwen2.5-1.5B-Instruct")


@app.function(**COMMON)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=15 * 60, requires_proxy_auth=True)
def medium():
    _serve("Qwen/Qwen3-8B")


@app.function(**COMMON)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=15 * 60, requires_proxy_auth=True)
def medium_eagle():
    # The draft model adds ~1 GiB; at 0.9 only 0.14 GiB KV cache remains on a 24 GB GPU (< 0.58 GiB for 4096 tokens).
    _serve("Qwen/Qwen3-8B", "--speculative-config", f"'{EAGLE}'", mem="0.95")
