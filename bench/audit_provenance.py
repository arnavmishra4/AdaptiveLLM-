"""Flag answer rows that a LiteLLM fallback probably served (no row recorded the served model before this fix).
Evidence per row: decode speed vs the tier's own range, and byte-identical content to another tier.
python -m bench.audit_provenance  ->  results/provenance_audit.json"""
import json
import statistics
from pathlib import Path

from bench.metrics_parse import decode_rate

# decode tok/s far outside a tier's range means another model served it (Groq ~480, Qwen3-8B ~30, 1.5B ~100+)
SUSPECT = {"large": lambda v: v < 150, "medium": lambda v: v > 150, "small": lambda v: v < 50}


def _rows(path):
    return {r["id"]: r for r in map(json.loads, open(path))} if Path(path).exists() else {}


def audit(dirs=("results/labels", "results/test")):
    out = {}
    for d in dirs:
        tiers = {t: _rows(f"{d}/answers_{t}.jsonl") for t in ("small", "medium", "large")}
        for t, rows in tiers.items():
            rates, bad = [], []
            for i, r in rows.items():
                if r.get("error") is not None:
                    continue
                v = decode_rate(r.get("completion_tokens"), r.get("latency_s"), r.get("ttft_s"))
                same = [o for o in tiers if o != t and r.get("content") and tiers[o].get(i, {}).get("content") == r["content"]]
                if v is not None:
                    rates.append(v)
                if (v is not None and SUSPECT[t](v)) or same:
                    bad.append({"id": i, "tok_s": v, "identical_to": same})
            out[f"{d}/{t}"] = {"rows": len(rows), "median_tok_s": statistics.median(rates) if rates else None,
                              "suspect": len(bad), "suspect_ids": [b["id"] for b in bad]}
    return out


if __name__ == "__main__":
    res = audit()
    Path("results/provenance_audit.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v["rows"], "rows, median tok/s", round(v["median_tok_s"] or 0), "suspect", v["suspect"])
