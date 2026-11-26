"""vLLM /metrics spec-decode counters and the EAGLE-3 report."""
import json
import os
import re
import statistics
from pathlib import Path

import httpx

_LINE = re.compile(r"^vllm:spec_decode_num_(accepted|draft)_tokens(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")
_URL_ENV = {"small": "SMALL_URL", "medium": "MEDIUM_URL", "medium-eagle": "MEDIUM_EAGLE_URL"}


def parse_spec_decode(text):
    """Sum the counters across label sets; {} when the counters are absent."""
    tot = {}
    for l in text.splitlines():
        m = _LINE.match(l)
        if m:
            tot[m.group(1)] = tot.get(m.group(1), 0) + float(m.group(2))
    if "accepted" not in tot or "draft" not in tot:
        return {}
    a, d = tot["accepted"], tot["draft"]
    return {"accepted_tokens": a, "draft_tokens": d, "acceptance_rate": a / d if d else None}


def spec_delta(before, after):
    if not before or not after:
        return {}
    a = after["accepted_tokens"] - before["accepted_tokens"]
    d = after["draft_tokens"] - before["draft_tokens"]
    return {"accepted_tokens": a, "draft_tokens": d, "acceptance_rate": a / d if d else None}


def fetch_metrics(tier):
    """Metrics text for a self-hosted tier, or None if the tier/URL env is not set. Raises on HTTP errors."""
    url = os.environ.get(_URL_ENV.get(tier, ""), "")
    if not url:
        return None
    base = url.rstrip("/").removesuffix("/v1")
    r = httpx.get(base + "/metrics", headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"},
                  timeout=15)
    r.raise_for_status()
    return r.text


def _tok_s(path):
    vals = []
    for l in open(path):
        r = json.loads(l)
        if r.get("error") is not None:
            continue
        v = r.get("decode_tok_s")
        if v is None and r.get("completion_tokens") and r.get("latency_s") and r.get("ttft_s") is not None \
                and r["latency_s"] > r["ttft_s"]:
            v = r["completion_tokens"] / (r["latency_s"] - r["ttft_s"])
        if v is not None:
            vals.append(v)
    return statistics.median(vals) if vals else None


def write_eagle_report(results_dir, before, after, unsupported_file="results/eagle_unsupported.txt"):
    """Write <results_dir>/eagle.json from two spec-decode snapshots plus the medium / medium-eagle answers."""
    d, unsupported = Path(results_dir), Path(unsupported_file)
    with_f, without_f = d / "medium-eagle.jsonl", d / "medium.jsonl"
    rep = {"supported": True, "acceptance_rate": None, "tok_s_with": None, "tok_s_without": None, "error": None}
    if unsupported.exists():
        rep.update(supported=False, error=unsupported.read_text().strip() or "unsupported")
    elif not with_f.exists():
        rep.update(supported=False, error="no medium-eagle answers")
    else:
        rep["acceptance_rate"] = spec_delta(before, after).get("acceptance_rate")
        rep["tok_s_with"] = _tok_s(with_f)
        rep["tok_s_without"] = _tok_s(without_f) if without_f.exists() else None
    (d / "eagle.json").write_text(json.dumps(rep, indent=2))
    return rep
