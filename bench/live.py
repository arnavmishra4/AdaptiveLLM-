"""Live latency run: python -m bench.live --date YYYY-MM-DD [--url http://localhost:8080]
Sends data/test.jsonl through POST /chat (use_tools=false) at each concurrency level after a warmup.
Cold start is measured once, separately, by --cold-url (a scaled-to-zero tier's /health) if given.
Idle billing is typed by hand into results/<date>/modal_usage.json: {"idle_cost_usd": 0.42, "note": "..."}"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from bench.metrics_parse import modal_headers

USER_ID = "bench-live"  # fixed so every run shares one cache namespace


def _body(p):
    m = p["messages"]
    return {"text": m[-1]["content"], "history": m[:-1], "use_tools": False, "user_id": USER_ID}


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else 0.0


def _level(client, url, bodies, c):
    bodies = [{**b, "user_id": f"{USER_ID}-c{c}"} for b in bodies]  # own cache namespace per level

    def one(b):
        t0 = time.perf_counter()
        try:
            r = client.post(f"{url}/chat", json=b, timeout=180)
            r.raise_for_status()
            return time.perf_counter() - t0, float(r.headers["X-Server-Time"]), r.json()
        except Exception:
            return None
    with ThreadPoolExecutor(c) as ex:
        res = list(ex.map(one, bodies))
    ok = [r for r in res if r]
    return {"n": len(res), "failures": len(res) - len(ok),
            "e2e_p50_s": _pct([r[0] for r in ok], 50), "e2e_p95_s": _pct([r[0] for r in ok], 95),
            "server_p50_s": _pct([r[1] for r in ok], 50), "server_p95_s": _pct([r[1] for r in ok], 95),
            # which tier the router picked and which model really answered, so a fallback shows up here
            "tiers": dict(Counter(r[2]["model_used"] for r in ok if r[2].get("model_used"))),
            "served_models": dict(Counter(r[2]["served_model"] for r in ok if r[2].get("served_model"))),
            "cache_hits": sum(bool(r[2].get("cache_hit")) for r in ok)}


def cold_start_s(url, key=None):
    """Seconds for one request to a scaled-to-zero endpoint (wait ~3 min idle first)."""
    t0 = time.perf_counter()
    httpx.get(url, headers={**({"Authorization": f"Bearer {key}"} if key else {}), **modal_headers()}, timeout=600).raise_for_status()
    return time.perf_counter() - t0


def run(prompts_path, out_dir, url, levels=(1, 8), warmup=5, client=None, cold_probe=None):
    client = client or httpx.Client()
    bodies = [_body(json.loads(l)) for l in open(prompts_path) if l.strip()]
    cold = cold_probe() if cold_probe else None  # first, so nothing warms the tier before it
    with ThreadPoolExecutor(max(levels)) as ex:  # warm at the highest concurrency so every container is up
        list(ex.map(lambda b: client.post(f"{url}/chat", json={**b, "user_id": USER_ID + "-warmup"}, timeout=180),
                    [bodies[i % len(bodies)] for i in range(max(warmup, max(levels)))]))
    usage = Path(out_dir) / "modal_usage.json"
    out = {"latency_kind": "measured", "cold_start_s": cold,
           "idle_cost_usd": json.loads(usage.read_text()).get("idle_cost_usd") if usage.exists() else None,
           "levels": {str(c): _level(client, url, bodies, c) for c in levels}}
    (Path(out_dir) / "live.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--cold-url", help="e.g. <small-url>/health; uses VLLM_API_KEY")
    a = ap.parse_args()
    out = Path(f"results/{a.date}")
    probe = (lambda: cold_start_s(a.cold_url, os.environ.get("VLLM_API_KEY"))) if a.cold_url else None
    print(json.dumps(run("data/test.jsonl", out, a.url, cold_probe=probe), indent=2))


if __name__ == "__main__":
    main()
