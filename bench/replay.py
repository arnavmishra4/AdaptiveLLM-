"""Replay saved per-tier answers under each routing strategy. No model calls except the CLI's routers/embedder."""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np

from bench.cost import request_cost
from bench.grade import grade_exact

STRATEGIES = ["always_small", "always_medium", "always_large", "random", "prompted_v1", "prompted_3tier",
              "router", "router_cache", "router_cache_eagle", "router_cache_v1default", "router_small_large"]
LATENCY_KIND = "computed"  # saved per-request latencies plus measured overheads, not a live run
COLUMNS = ["strategy", "concurrency", "accuracy", "accuracy_lo", "accuracy_hi", "cost_per_1k", "cost_lo",
           "cost_hi", "p50_s", "p95_s", "latency_kind", "cache_hit_rate", "cache_false_hit_rate", "cost_per_1k_a10g"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _bootstrap_mean_ci(xs, seed, n=1000):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs, dtype=float)
    if len(xs) == 0:
        return 0.0, 0.0
    means = xs[rng.integers(0, len(xs), (n, len(xs)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _choose(strategy, data, rng):
    """Tier per prompt, in replay order."""
    tiers = []
    for p in data["prompts"]:
        if strategy.startswith("always_"):
            t = strategy[7:]
        elif strategy == "random":
            t = rng.choice(["small", "medium", "large"])
        else:
            t = data["route"]["router" if strategy.startswith("router") else strategy](p)
        if strategy == "router_cache_eagle" and t == "medium":
            t = "medium-eagle"
        if strategy == "router_small_large" and t == "medium":  # spec 10.1 fix row: no self-hosted medium GPU
            t = "large"
        tiers.append(t)
    return tiers


def replay(strategy, data, concurrency, seed=7, cache_overhead_s=0.0, routing_overhead_s=None, gpu="L4"):
    prompts, answers, passes = data["prompts"], data["answers"], data["passes"]
    rng = random.Random(seed)
    tiers = _choose(strategy, data, rng)
    served = {}  # id -> (tier, answer row) the strategy gave
    use_cache = strategy.startswith("router_cache")
    threshold = data["cache_threshold_v1default"] if strategy == "router_cache_v1default" else data.get("cache_threshold")
    missing = 0
    if use_cache:
        from router_app.classifier import build_text
        vecs = np.asarray(data["embed"]([build_text(p["messages"]) for p in prompts]), dtype=float)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    ok, costs, lats, share = [], [], [], {}
    hits = false_hits = 0
    extra = (routing_overhead_s or {}).get(strategy, 0.0) + (cache_overhead_s if use_cache else 0.0)
    for i, (p, t) in enumerate(zip(prompts, tiers)):
        # a real cache searches every earlier answer it saved, not just the designated original
        cands = [j for j in range(i) if prompts[j]["id"] in served and served[prompts[j]["id"]][1] is not None
                 and served[prompts[j]["id"]][1].get("error") is None] if use_cache else []
        if cands:
            dist = 1 - vecs[cands] @ vecs[i]
            j = cands[int(np.argmin(dist))]
        if cands and float(dist.min()) < threshold:
            mid = prompts[j]["id"]
            m_tier, m_row = served[mid]
            false = p.get("repeat_of") != mid  # served an answer to a different question
            if p["source"] in ("gsm8k", "mmlu"):
                passed = grade_exact(p, m_row)
            else:
                passed = False if false else bool(passes[m_tier].get(mid, False))
            hits += 1
            false_hits += false
            ok.append(passed)
            costs.append(0.0)
            lats.append(extra)  # a hit costs only the routing and cache lookup time
            share["cache"] = share.get("cache", 0) + 1
            continue
        row = answers[t].get(p["id"])
        served[p["id"]] = (t, row)
        share[t] = share.get(t, 0) + 1
        if row is None:  # never answered: wrong, no model cost or latency, overhead still paid
            missing += 1
            ok.append(False)
            costs.append(0.0)
            lats.append(extra)
            continue
        failed = row.get("error") is not None
        ok.append(False if failed else bool(passes[t].get(p["id"], False)))
        costs.append(request_cost(row, t, concurrency, data["prices"], gpu))
        # a miss embeds twice: the lookup, then the save (ponytail: time-sensitive prompts skip the save; counted anyway)
        lats.append((row.get("latency_s") or 0.0) + extra + (cache_overhead_s if use_cache else 0.0))
    n = len(prompts)
    lo, hi = wilson(sum(ok), n)
    k = [c * 1000 for c in costs]
    clo, chi = _bootstrap_mean_ci(k, seed)
    return {"accuracy": sum(ok) / n, "accuracy_ci": (lo, hi),
            "cost_per_1k": float(np.mean(k)) if k else 0.0, "cost_ci": (clo, chi),
            "p50_s": float(np.percentile(lats, 50)) if lats else 0.0,
            "p95_s": float(np.percentile(lats, 95)) if lats else 0.0,
            "routing_share": {t: c / n for t, c in share.items()},
            "missing_rows": missing, "cache_hit_rate": hits / n, "cache_false_hit_rate": false_hits / hits if hits else 0.0}


def write_summary(data, out_path, concurrencies=(1, 8), strategies=STRATEGIES, cache_overhead_s=0.0, routing_overhead_s=None):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    shares = {}
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for s in strategies:
            for c in concurrencies:
                r = replay(s, data, c, cache_overhead_s=cache_overhead_s, routing_overhead_s=routing_overhead_s)
                shares[s] = r["routing_share"]  # same at every concurrency
                # which GPU Modal gave each request was not recorded (L4 or A10G allowed): report both prices
                a10g = replay(s, data, c, cache_overhead_s=cache_overhead_s, routing_overhead_s=routing_overhead_s,
                              gpu="A10G")["cost_per_1k"]
                w.writerow({"strategy": s, "concurrency": c, "accuracy": r["accuracy"],
                            "accuracy_lo": r["accuracy_ci"][0], "accuracy_hi": r["accuracy_ci"][1],
                            "cost_per_1k": r["cost_per_1k"], "cost_lo": r["cost_ci"][0], "cost_hi": r["cost_ci"][1],
                            "p50_s": r["p50_s"], "p95_s": r["p95_s"], "latency_kind": LATENCY_KIND,
                            "cache_hit_rate": r["cache_hit_rate"], "cache_false_hit_rate": r["cache_false_hit_rate"],
                            "cost_per_1k_a10g": a10g})
    (Path(out_path).parent / "routing_share.json").write_text(json.dumps(shares, indent=2))


def measure_overheads(embed, route, route_v1, route_v3, prompts):
    """Mean seconds per call. Each model is warmed once first so lazy loading is not timed."""
    import time
    from router_app.classifier import build_text
    texts = [build_text(p["messages"]) for p in prompts]

    def mean_s(fn, items):
        fn(items[0])  # warm-up, untimed
        t0 = time.perf_counter()
        for x in items:
            fn(x)
        return (time.perf_counter() - t0) / len(items)

    router_oh = mean_s(lambda p: route(p["messages"]), prompts[:50])
    return {"cache_overhead_s": mean_s(lambda t: embed([t]), texts[:20]),  # one embedding; Redis time is in the live run
            "routing_overhead_s": {"router": router_oh, "router_cache": router_oh, "router_cache_eagle": router_oh,
                                   "router_cache_v1default": router_oh,
                                   "router_small_large": router_oh, "prompted_v1": mean_s(route_v1, texts[:20]),
                                   "prompted_3tier": mean_s(route_v3, texts[:20])}}


def _tiers_used(strategy):
    if strategy.startswith("always_"):
        return {strategy[7:]}
    if strategy == "router_small_large":
        return {"small", "large"}
    return {"small", "medium-eagle", "large"} if strategy == "router_cache_eagle" else {"small", "medium", "large"}


def require_complete(prompts, answers, strategies):
    need = set().union(*(_tiers_used(s) for s in strategies))
    problems = []
    for t in sorted(need):
        miss = [p["id"] for p in prompts if p["id"] not in answers.get(t, {})]
        if miss:
            problems.append(f"{t}: {len(miss)} missing ids (e.g. {miss[0]})")
    if problems:
        raise SystemExit("incomplete answers, refusing to replay: " + "; ".join(problems))


def _jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    thr_path = Path("results/cache_threshold.json")
    if not thr_path.exists():
        raise SystemExit(f"{thr_path} is missing: run the cache threshold step (Task 9) first")
    thr = json.loads(thr_path.read_text())
    res = Path("results/test")
    tiers = ["small", "medium", "large"]
    eagle = res / "answers_medium-eagle.jsonl"
    eagle_json = Path(f"results/{a.date}/eagle.json")
    has_eagle = eagle.exists() and not (eagle_json.exists() and json.loads(eagle_json.read_text()).get("supported") is False)
    if has_eagle:
        tiers.append("medium-eagle")
    answers = {t: {r["id"]: r for r in _jsonl(res / f"answers_{t}.jsonl")} for t in tiers}
    passes = {t: {r["id"]: r["pass"] for r in _jsonl(res / f"graded_{t}.jsonl")} for t in tiers}
    prompts = _jsonl("data/test.jsonl")
    strategies = [s for s in STRATEGIES if has_eagle or s != "router_cache_eagle"]
    require_complete(prompts, answers, strategies)
    from bench.grade import require_fresh
    require_fresh("data/test.jsonl", {t: (res / f"answers_{t}.jsonl", res / "answers_large.jsonl",
                                          res / f"graded_{t}.jsonl") for t in tiers})
    from router_app.classifier import TierRouter, build_text
    from router_app.prompted import route_prompted3, route_v1

    router = TierRouter()

    import torch

    def qwen_embed_on(device, cache=True):
        m, seen = [], {}

        def embed(texts):
            if not m:
                from sentence_transformers import SentenceTransformer
                m.append(SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=device))
            if not cache:
                return m[0].encode(texts, normalize_embeddings=True)
            todo = [t for t in dict.fromkeys(texts) if t not in seen]
            if todo:
                seen.update(zip(todo, m[0].encode(todo, normalize_embeddings=True)))
            return np.array([seen[t] for t in texts])
        return embed

    # bulk cache decisions on the Mac GPU, embedded once per prompt; the cache-lookup overhead is
    # timed on CPU because the deployed semantic-cache container (Docker on a Mac) has no GPU
    qwen_embed = qwen_embed_on("mps" if torch.backends.mps.is_available() else "cpu")

    def memo(fn):  # real routers run once per prompt, not once per replay
        seen = {}

        def call(p):
            if p["id"] not in seen:
                seen[p["id"]] = fn(p)
            return seen[p["id"]]
        return call

    data = {"prompts": prompts, "answers": answers, "passes": passes,
            "prices": yaml.safe_load(open("bench/prices.yaml")), "cache_threshold": thr["threshold"],
            "cache_threshold_v1default": thr["v1default"]["threshold"], "embed": qwen_embed,
            "route": {"prompted_v1": memo(lambda p: route_v1(build_text(p["messages"]))),
                      "prompted_3tier": memo(lambda p: route_prompted3(build_text(p["messages"]))),
                      "router": memo(lambda p: router.route(p["messages"]))}}
    oh = measure_overheads(qwen_embed_on("cpu", cache=False), router.route, route_v1, route_prompted3, prompts)
    cache_oh, routing = oh["cache_overhead_s"], oh["routing_overhead_s"]
    out = Path(f"results/{a.date}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "overheads.json").write_text(json.dumps(oh, indent=2))
    write_summary(data, out / "summary.csv", strategies=strategies, cache_overhead_s=cache_oh, routing_overhead_s=routing)


if __name__ == "__main__":
    main()
