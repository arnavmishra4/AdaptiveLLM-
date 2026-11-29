"""Export the benchmark results as one JSON file for the static demo page."""
import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path

import yaml

from bench.cost import request_cost

TIERS = ["small", "medium", "medium-eagle", "large"]
SOURCES = ["gsm8k", "mmlu", "open", "code"]
STRATEGIES = ["always_large", "always_small", "always_medium", "router_cache_eagle", "router_small_large"]
THRESHOLD = 0.5


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pick_tier(p, threshold=THRESHOLD):
    """Same rule as TierRouter.route. Returns small|medium|large."""
    p_up = p.get("medium", 0.0) + p.get("large", 0.0)
    if p_up == 0 or p_up < threshold:
        return "small"
    return "large" if p.get("large", 0.0) / p_up >= threshold else "medium"


def _serve(pick):
    return "medium-eagle" if pick == "medium" else pick


def _p50(xs):
    return round(st.median(xs), 3)


def _load_tiers(results_dir):
    answers, grades = {}, {}
    for t in TIERS:
        answers[t] = {r["id"]: r for r in _jsonl(results_dir / f"answers_{t}.jsonl")}
        grades[t] = {r["id"]: r for r in _jsonl(results_dir / f"graded_{t}.jsonl")}
    for r in answers["large"].values():
        if not r.get("served_model"):
            raise ValueError(f"large answer {r['id']} has no served_model (fallback contamination cannot be ruled out)")
    return answers, grades


def _cost(row, tier, prices):
    return request_cost(row, tier, 1, prices)


def build(results_dir, data_path, prices, router, date=None, summary=None):
    results_dir = Path(results_dir)
    prompts = _jsonl(data_path)
    answers, grades = _load_tiers(results_dir)
    for p in prompts:
        for t in TIERS:
            if p["id"] not in grades[t]:
                raise ValueError(f"no graded row for {p['id']} in tier {t}")
            if p["id"] not in answers[t]:
                raise ValueError(f"no answer row for {p['id']} in tier {t}")

    probs = {p["id"]: {k: float(v) for k, v in router.probs(p["messages"]).items()} for p in prompts}
    pick = {p["id"]: pick_tier(probs[p["id"]]) for p in prompts}

    stream = []
    for p in prompts:
        i, tier = p["id"], _serve(pick[p["id"]])
        user = p["messages"][-1]["content"]
        stream.append({
            "s": p["source"], "q": re.sub(r"\s+", " ", user).strip()[:70], "p": tier,
            "ok": grades[tier][i]["pass"], "c": _cost(answers[tier][i], tier, prices),
            "cl": _cost(answers["large"][i], "large", prices), "okl": grades["large"][i]["pass"],
            "t": round(answers[tier][i]["latency_s"], 2),
        })

    examples, taken = [], dict.fromkeys(SOURCES, 0)
    for p in sorted(prompts, key=lambda p: p["id"]):
        if p["repeat_of"] or taken[p["source"]] >= 2:
            continue
        i = p["id"]
        lanes = {}
        for t in TIERS:
            a = answers[t][i]
            lanes[t] = {"text": a["content"], "latency_s": a["latency_s"], "ttft_s": a["ttft_s"],
                        "tokens_in": a["prompt_tokens"], "tokens": a["completion_tokens"],
                        "cost": _cost(a, t, prices), "correct": grades[t][i]["pass"], "judge": grades[t][i]["judge"]}
        taken[p["source"]] += 1
        examples.append({"id": i, "source": p["source"], "prompt": p["messages"][-1]["content"],
                         "probs": probs[i], "pick": pick[i], "lanes": lanes})
    examples.sort(key=lambda e: (SOURCES.index(e["source"]), e["id"]))

    bytype = {}
    for src in SOURCES:
        ids = [p["id"] for p in prompts if p["source"] == src]
        if not ids:
            continue

        def stats(tier_of):
            rows = [(answers[tier_of(i)][i], tier_of(i), i) for i in ids]
            return {"acc": sum(grades[t][i]["pass"] for _, t, i in rows) / len(rows),
                    "cost_per_1k": sum(_cost(a, t, prices) for a, t, _ in rows) / len(rows) * 1000,
                    "p50_s": _p50([a["latency_s"] for a, _, _ in rows])}

        tiers = {}
        for t in TIERS:
            tiers[t] = stats(lambda i, t=t: t)
            tiers[t]["out_tokens"] = int(st.median(answers[t][i]["completion_tokens"] for i in ids))
        share = {t: sum(_serve(pick[i]) == t for i in ids) / len(ids) for t in ("small", "medium-eagle", "large")}
        bytype[src] = {"n": len(ids), "tiers": tiers, "router": stats(lambda i: _serve(pick[i])), "router_share": share}

    load, table = {}, []
    if summary:
        with open(summary) as f:
            rows = {(r["strategy"], int(r["concurrency"])): r for r in csv.DictReader(f)}
        for s in STRATEGIES:
            load[s] = {"acc": float(rows[s, 1]["accuracy"]), "c1": float(rows[s, 1]["cost_per_1k"]),
                       "c8": float(rows[s, 8]["cost_per_1k"])}
        for (s, c), r in rows.items():  # every strategy, in file order, with its 95% intervals
            if c == 1:
                f = lambda k, r=r: float(r[k])
                table.append({"s": s, "acc": f("accuracy"), "acc_lo": f("accuracy_lo"), "acc_hi": f("accuracy_hi"),
                              "c1": f("cost_per_1k"), "c1_lo": f("cost_lo"), "c1_hi": f("cost_hi"),
                              "c8": float(rows[s, 8]["cost_per_1k"]), "p50": f("p50_s"), "p95": f("p95_s")})

    speed = []
    for t in ["large", "small", "medium-eagle", "medium"]:
        ok = [r for r in answers[t].values() if r.get("error") is None]
        med = lambda k: st.median(r[k] for r in ok if r.get(k) is not None)  # decode_tok_s is None on some rows
        speed.append({"k": t, "tok": med("completion_tokens"), "tps": med("decode_tok_s"), "ttft": med("ttft_s")})

    return {"stream": stream, "examples": examples, "bytype": bytype, "load": load, "table": table, "speed": speed,
            "meta": {"date": date, "n": len(prompts)}}


class _RealRouter:
    def __init__(self):
        from router_app.classifier import TierRouter, build_text, embed
        self.r, self._bt, self._emb = TierRouter(), build_text, embed

    def probs(self, messages):
        return dict(zip(self.r.clf.classes_, self.r.clf.predict_proba(self._emb([self._bt(messages)]))[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", default="demo/web/demo.json")
    a = ap.parse_args()
    out = build(Path("results/test"), Path("data/test.jsonl"), yaml.safe_load(open("bench/prices.yaml")),
                _RealRouter(), date=a.date, summary=f"results/{a.date}/summary.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    s = out["stream"]
    print(a.out, len(s), sum(r["ok"] for r in s) / len(s), sum(r["c"] for r in s) / len(s) * 1000)
