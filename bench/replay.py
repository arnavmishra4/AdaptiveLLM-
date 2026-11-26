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
              "router", "router_cache", "router_cache_eagle"]
LATENCY_KIND = "replayed"  # saved per-request latencies, not a live run
COLUMNS = ["strategy", "concurrency", "accuracy", "accuracy_lo", "accuracy_hi", "cost_per_1k", "cost_lo",
           "cost_hi", "p50_s", "p95_s", "latency_kind", "cache_hit_rate", "cache_false_hit_rate"]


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
        tiers.append(t)
    return tiers


def replay(strategy, data, concurrency, seed=7):
    prompts, answers, passes = data["prompts"], data["answers"], data["passes"]
    rng = random.Random(seed)
    tiers = _choose(strategy, data, rng)
    served = {}  # id -> (tier, answer row) the strategy gave
    use_cache = strategy.startswith("router_cache")
    if use_cache:
        from router_app.classifier import build_text
        vecs = np.asarray(data["embed"]([build_text(p["messages"]) for p in prompts]), dtype=float)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        index = {p["id"]: i for i, p in enumerate(prompts)}
    ok, costs, lats, share = [], [], [], {}
    hits = false_hits = 0
    for i, (p, t) in enumerate(zip(prompts, tiers)):
        orig = p.get("repeat_of")
        if use_cache and orig in served and index[orig] < i and \
                1 - float(vecs[i] @ vecs[index[orig]]) < data["cache_threshold"]:
            row = served[orig][1]
            passed = grade_exact(p, row) if p["source"] in ("gsm8k", "mmlu") else passes[served[orig][0]][orig]
            hits += 1
            false_hits += not passed
            ok.append(passed)
            costs.append(0.0)
            lats.append(0.0)  # ponytail: embed lookup time ignored; measure it if cache latency matters
            share["cache"] = share.get("cache", 0) + 1
            continue
        row = answers[t].get(p["id"])
        served[p["id"]] = (t, row)
        share[t] = share.get(t, 0) + 1
        if row is None or row.get("error") is not None:
            ok.append(False)  # no usable answer: counts wrong, unbilled, no latency
            continue
        ok.append(bool(passes[t].get(p["id"], False)))
        costs.append(request_cost(row, t, concurrency, data["prices"]))
        lats.append(row["latency_s"])
    n = len(prompts)
    lo, hi = wilson(sum(ok), n)
    k = [c * 1000 for c in costs]
    clo, chi = _bootstrap_mean_ci(k, seed)
    return {"accuracy": sum(ok) / n, "accuracy_ci": (lo, hi),
            "cost_per_1k": float(np.mean(k)) if k else 0.0, "cost_ci": (clo, chi),
            "p50_s": float(np.percentile(lats, 50)) if lats else 0.0,
            "p95_s": float(np.percentile(lats, 95)) if lats else 0.0,
            "routing_share": {t: c / n for t, c in share.items()},
            "cache_hit_rate": hits / n, "cache_false_hit_rate": false_hits / hits if hits else 0.0}


def write_summary(data, out_path, concurrencies=(1, 8), strategies=STRATEGIES):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for s in strategies:
            for c in concurrencies:
                r = replay(s, data, c)
                w.writerow({"strategy": s, "concurrency": c, "accuracy": r["accuracy"],
                            "accuracy_lo": r["accuracy_ci"][0], "accuracy_hi": r["accuracy_ci"][1],
                            "cost_per_1k": r["cost_per_1k"], "cost_lo": r["cost_ci"][0], "cost_hi": r["cost_ci"][1],
                            "p50_s": r["p50_s"], "p95_s": r["p95_s"], "latency_kind": LATENCY_KIND,
                            "cache_hit_rate": r["cache_hit_rate"], "cache_false_hit_rate": r["cache_false_hit_rate"]})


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
    threshold = json.loads(thr_path.read_text())["threshold"]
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
    from router_app.classifier import TierRouter, build_text
    from router_app.prompted import route_prompted3, route_v1

    router = TierRouter()

    def qwen_embed(texts, _m=[]):
        if not _m:
            from sentence_transformers import SentenceTransformer
            _m.append(SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu"))
        return _m[0].encode(texts, normalize_embeddings=True)

    def memo(fn):  # real routers run once per prompt, not once per replay
        seen = {}
        return lambda p: seen.setdefault(p["id"], fn(p)) if p["id"] not in seen else seen[p["id"]]

    data = {"prompts": prompts, "answers": answers, "passes": passes,
            "prices": yaml.safe_load(open("bench/prices.yaml")), "cache_threshold": threshold, "embed": qwen_embed,
            "route": {"prompted_v1": memo(lambda p: route_v1(build_text(p["messages"]))),
                      "prompted_3tier": memo(lambda p: route_prompted3(build_text(p["messages"]))),
                      "router": memo(lambda p: router.route(p["messages"]))}}
    strategies = [s for s in STRATEGIES if has_eagle or s != "router_cache_eagle"]
    write_summary(data, Path(f"results/{a.date}/summary.csv"), strategies=strategies)


if __name__ == "__main__":
    main()
