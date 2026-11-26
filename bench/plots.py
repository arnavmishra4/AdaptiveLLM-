"""python -m bench.plots --date YYYY-MM-DD: cost_vs_quality.png, routing_share.png, cache_curve.png."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(out_dir, cache_json="results/cache_threshold.json", concurrency="1"):
    d = Path(out_dir)
    rows = [r for r in csv.DictReader(open(d / "summary.csv")) if r["concurrency"] == concurrency]
    f = lambda r, k: float(r[k])
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in rows:
        ax.errorbar(f(r, "cost_per_1k"), f(r, "accuracy"),
                    xerr=[[f(r, "cost_per_1k") - f(r, "cost_lo")], [f(r, "cost_hi") - f(r, "cost_per_1k")]],
                    yerr=[[f(r, "accuracy") - f(r, "accuracy_lo")], [f(r, "accuracy_hi") - f(r, "accuracy")]], fmt="o", capsize=3)
        ax.annotate(r["strategy"], (f(r, "cost_per_1k"), f(r, "accuracy")), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel=f"cost per 1k requests (USD, list price, concurrency {concurrency})", ylabel="accuracy (95% interval)")
    fig.savefig(d / "cost_vs_quality.png", dpi=150, bbox_inches="tight")

    share = json.loads((d / "routing_share.json").read_text())
    tiers = sorted({t for s in share.values() for t in s})
    fig, ax = plt.subplots(figsize=(8, 4))
    left = [0.0] * len(share)
    for t in tiers:
        vals = [share[s].get(t, 0) for s in share]
        ax.barh(list(share), vals, left=left, label=t)
        left = [a + b for a, b in zip(left, vals)]
    ax.set(xlabel="share of requests")
    ax.legend(fontsize=7)
    fig.savefig(d / "routing_share.png", dpi=150, bbox_inches="tight")

    curve = json.loads(Path(cache_json).read_text())["curve"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([c["threshold"] for c in curve], [c["false_hits"] / max(c["hits"], 1) for c in curve])
    ax.axhline(0.01, ls="--", c="gray")
    ax.set(xlabel="cosine-distance threshold", ylabel="false-hit rate (QQP)")
    fig.savefig(d / "cache_curve.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    main(f"results/{ap.parse_args().date}")
