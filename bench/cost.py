"""List-price cost accounting. Self-hosted tiers are billed by GPU time, large by tokens."""

SELF_HOSTED = {"small", "medium", "medium-eagle"}


def _need(value, name):
    if value is None:
        raise ValueError(f"{name} is not set in prices.yaml")
    return value


def request_cost(answer_row, tier, concurrency, prices, gpu="L4"):
    rid = answer_row.get("id")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    # A cache hit costs 0 for the model. The embedding call is not priced here.
    if tier == "cache":
        return 0.0
    failed = answer_row.get("error") is not None
    if tier in SELF_HOSTED:
        latency = answer_row.get("latency_s")
        if latency is None:
            if failed:
                return 0.0  # failed before any timing was recorded
            raise ValueError(f"row {rid} ({tier}): latency_s is missing")
        per_hour = _need(prices["modal_gpu_per_hour"].get(gpu), f"modal_gpu_per_hour.{gpu}")
        return latency * per_hour / 3600 / concurrency  # failed calls still used GPU time
    if tier == "large":
        if failed:
            return 0.0  # Groq does not bill failed calls
        p_tok, c_tok = answer_row.get("prompt_tokens"), answer_row.get("completion_tokens")
        if p_tok is None or c_tok is None:
            raise ValueError(f"row {rid} ({tier}): token counts are missing")
        p = prices["large_list_price"]
        in_rate = _need(p["input_per_mtok"], "large_list_price.input_per_mtok")
        out_rate = _need(p["output_per_mtok"], "large_list_price.output_per_mtok")
        return (p_tok * in_rate + c_tok * out_rate) / 1_000_000
    raise ValueError(f"row {rid}: unknown tier {tier}")


def cost_per_1k(rows, concurrency, prices, gpu="L4"):
    if not rows:
        raise ValueError("no rows")
    # Every row counts in the average, including failed ones, so failures are not hidden.
    total = sum(request_cost(r, r.get("tier"), concurrency, prices, gpu) for r in rows)
    return total / len(rows) * 1000
