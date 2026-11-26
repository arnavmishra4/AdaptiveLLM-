"""List-price cost accounting. Self-hosted tiers are billed by GPU time, large by tokens."""

SELF_HOSTED = {"small", "medium", "medium-eagle"}


def _need(value, name):
    if value is None:
        raise ValueError(f"{name} is not set in prices.yaml")
    return value


def request_cost(answer_row, tier, concurrency, prices, gpu="L4"):
    # A cache hit costs 0 for the model. The embedding call is not priced here.
    if tier == "cache":
        return 0.0
    if tier in SELF_HOSTED:
        per_hour = _need(prices["modal_gpu_per_hour"].get(gpu), f"modal_gpu_per_hour.{gpu}")
        return answer_row["latency_s"] * per_hour / 3600 / concurrency
    if tier == "large":
        p = prices["large_list_price"]
        in_rate = _need(p["input_per_mtok"], "large_list_price.input_per_mtok")
        out_rate = _need(p["output_per_mtok"], "large_list_price.output_per_mtok")
        return (answer_row["prompt_tokens"] * in_rate + answer_row["completion_tokens"] * out_rate) / 1_000_000
    raise ValueError(f"unknown tier: {tier}")


def cost_per_1k(rows, concurrency, prices, gpu="L4"):
    good = [r for r in rows if r.get("error") is None]  # errored rows were never billed as answers
    total = sum(request_cost(r, r["tier"], concurrency, prices, gpu) for r in good)
    return total / len(good) * 1000 if good else 0.0
