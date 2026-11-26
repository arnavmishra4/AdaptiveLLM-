"""Cheapest tier that passes, per train prompt (python -m bench.label)."""
import json
from pathlib import Path

ORDER = ["small", "medium", "large"]


def make_labels(graded_by_tier):
    passed = {t: {r["id"] for r in graded_by_tier.get(t, []) if r["pass"]} for t in ORDER}
    ids = {r["id"] for t in ORDER for r in graded_by_tier.get(t, [])}
    return {i: next((t for t in ORDER if i in passed[t]), "large") for i in sorted(ids)}


if __name__ == "__main__":
    from bench.grade import require_fresh
    base = "results/labels"
    require_fresh("data/train_used.jsonl", {t: (f"{base}/answers_{t}.jsonl", f"{base}/answers_large.jsonl",
                                                f"{base}/graded_{t}.jsonl") for t in ORDER})
    g = {t: [json.loads(l) for l in open(f"results/labels/graded_{t}.jsonl")] for t in ORDER}
    Path("data/labels.json").write_text(json.dumps(make_labels(g), indent=1))
