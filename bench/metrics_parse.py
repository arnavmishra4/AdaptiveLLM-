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
    if a < 0 or d <= 0 or a > d:  # container restart / different replica
        return {"reason": f"bad counter delta (accepted={a}, draft={d})"}
    return {"accepted_tokens": a, "draft_tokens": d, "acceptance_rate": a / d}


def decode_rate(completion_tokens, latency_s, ttft_s):
    """Decode tokens/s, or None when the decode window is too small to mean anything."""
    if ttft_s is None or latency_s is None or not completion_tokens or completion_tokens <= 1 \
            or latency_s - ttft_s < 0.05:
        return None
    return completion_tokens / (latency_s - ttft_s)


def modal_headers():
    """Modal proxy auth headers from env, empty when neither is set."""
    k, sec = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
    if bool(k) != bool(sec):
        raise ValueError("set both MODAL_KEY and MODAL_SECRET, or neither")
    return {"Modal-Key": k, "Modal-Secret": sec} if k and sec else {}


def fetch_metrics(tier):
    """Metrics text for a self-hosted tier, or None if the tier/URL env is not set. Raises on HTTP errors."""
    url = os.environ.get(_URL_ENV.get(tier, ""), "")
    if not url:
        return None
    base = url.rstrip("/").removesuffix("/v1")
    r = httpx.get(base + "/metrics", headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}", **modal_headers()},
                  timeout=60)
    r.raise_for_status()
    return r.text


def _tok_s(path):
    vals = []
    with open(path) as f:
        for l in f:
            r = json.loads(l)
            if r.get("error") is not None:
                continue
            v = decode_rate(r.get("completion_tokens"), r.get("latency_s"), r.get("ttft_s"))
            if v is not None:
                vals.append(v)
    return statistics.median(vals) if vals else None


def _median(path, key):
    with open(path) as f:
        vals = [r[key] for r in map(json.loads, f) if r.get("error") is None and r.get(key) is not None]
    return statistics.median(vals) if vals else None


def write_eagle_report(results_dir, unsupported_file="results/eagle_unsupported.txt", answers_dir=None):
    """Write <results_dir>/eagle.json from the medium / medium-eagle answers and the run_tier metrics sidecar."""
    d, unsupported = Path(results_dir), Path(unsupported_file)
    a = Path(answers_dir) if answers_dir else d
    with_f, without_f = a / "answers_medium-eagle.jsonl", a / "answers_medium.jsonl"
    rep = {"supported": True, "acceptance_rate": None, "tok_s_with": None, "tok_s_without": None, "error": None}
    if unsupported.exists():
        rep.update(supported=False, error=unsupported.read_text().strip() or "unsupported")
    elif not with_f.exists():
        rep.update(supported=False, error="no medium-eagle answers")
    else:
        side = Path(str(with_f) + ".metrics.json")
        if side.exists():
            rep["acceptance_rate"] = json.loads(side.read_text()).get("acceptance_rate")
        rep["tok_s_with"] = _tok_s(with_f)
        rep["tok_s_without"] = _tok_s(without_f) if without_f.exists() else None
        if rep["tok_s_with"] and rep["tok_s_without"]:
            rep["speedup"] = rep["tok_s_with"] / rep["tok_s_without"]
        for side, tier in (("with", "medium-eagle"), ("without", "medium")):
            g = a / f"graded_{tier}.jsonl"
            passes = [r["pass"] for r in map(json.loads, open(g))] if g.exists() else []
            rep[f"accuracy_{side}"] = sum(passes) / len(passes) if passes else None
        for k in ("latency_s", "ttft_s"):
            rep[f"p50_{k}_with"] = _median(with_f, k)
            rep[f"p50_{k}_without"] = _median(without_f, k) if without_f.exists() else None
        missing = [k for k in ("acceptance_rate", "tok_s_with", "tok_s_without") if rep[k] is None]
        if missing:
            rep["error"] = "missing: " + ", ".join(missing)
    (d / "eagle.json").write_text(json.dumps(rep, indent=2))
    return rep
