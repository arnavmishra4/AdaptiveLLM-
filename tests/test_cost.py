import pytest

from bench import cost

PRICES = {
    "modal_gpu_per_hour": {"L4": 0.80, "A10G": 1.1016},
    "large_list_price": {"input_per_mtok": 0.59, "output_per_mtok": 0.79},
}


def test_selfhosted_cost():
    row = {"tier": "small", "latency_s": 1.8, "prompt_tokens": 10, "completion_tokens": 5}
    assert cost.request_cost(row, "small", 1, PRICES) == pytest.approx(0.0004)
    assert cost.request_cost(row, "small", 8, PRICES) == pytest.approx(0.00005)


def test_large_cost():
    row = {"tier": "large", "latency_s": 0.4, "prompt_tokens": 1000, "completion_tokens": 300}
    assert cost.request_cost(row, "large", 1, PRICES) == pytest.approx(0.000827)


def test_cache_hit_free():
    row = {"tier": "cache", "latency_s": 0.01, "prompt_tokens": 1000, "completion_tokens": 300}
    assert cost.request_cost(row, "cache", 1, PRICES) == 0.0


def test_cost_per_1k_averages_good_rows():
    rows = [
        {"tier": "small", "latency_s": 1.8, "error": None},
        {"tier": "small", "latency_s": 1.8, "error": None},
        {"tier": "cache", "latency_s": 0.01, "error": None},
        {"tier": "small", "latency_s": None, "error": "boom"},  # failed, no latency: costs 0 but counts
    ]
    # two rows at 0.0004, one free cache hit, one failed row at 0 -> 0.0008 / 4 per request
    assert cost.cost_per_1k(rows, 1, PRICES) == pytest.approx(0.0008 / 4 * 1000)


def test_error_rows_count_in_average():
    good = [
        {"id": "a", "tier": "large", "latency_s": 0.4, "prompt_tokens": 1000, "completion_tokens": 300, "error": None},
        {"id": "b", "tier": "large", "latency_s": 0.4, "prompt_tokens": 1000, "completion_tokens": 300, "error": None},
    ]
    bad = {"id": "c", "tier": "large", "latency_s": None, "prompt_tokens": None, "completion_tokens": None,
           "error": "timeout"}
    assert cost.cost_per_1k(good + [bad], 1, PRICES) == pytest.approx(2 * 0.000827 / 3 * 1000)


def test_selfhosted_error_row_priced_by_latency():
    row = {"id": "e", "tier": "small", "latency_s": 1.8, "error": "boom"}
    assert cost.request_cost(row, "small", 1, PRICES) == pytest.approx(0.0004)
    assert cost.cost_per_1k([row], 1, PRICES) == pytest.approx(0.4)


def test_malformed_row_names_id():
    row = {"id": "p7", "tier": "large", "latency_s": 0.4, "prompt_tokens": None, "completion_tokens": 300,
           "error": None}
    with pytest.raises(ValueError, match="p7.*large"):
        cost.cost_per_1k([row], 1, PRICES)


def test_empty_rows_raise():
    with pytest.raises(ValueError, match="no rows"):
        cost.cost_per_1k([], 1, PRICES)


def test_concurrency_below_one_raises():
    row = {"id": "z", "tier": "small", "latency_s": 1.8, "error": None}
    with pytest.raises(ValueError):
        cost.request_cost(row, "small", 0, PRICES)


def test_a10g_price_path():
    row = {"id": "g", "tier": "small", "latency_s": 1.8, "error": None}
    assert cost.request_cost(row, "small", 1, PRICES, gpu="A10G") == pytest.approx(1.8 * 1.1016 / 3600)


def test_prices_yaml_complete():
    from pathlib import Path

    import yaml

    d = yaml.safe_load((Path(__file__).parents[1] / "bench" / "prices.yaml").read_text())
    for gpu in ("L4", "A10G"):
        assert isinstance(d["modal_gpu_per_hour"][gpu], (int, float)) and d["modal_gpu_per_hour"][gpu] > 0, gpu
    large = d["large_list_price"]
    for k in ("input_per_mtok", "output_per_mtok"):
        assert isinstance(large[k], (int, float)) and large[k] > 0, k
    for src in (d["modal_source"], large):
        assert src["source_url"].startswith("https://")
        assert src["date"] is not None
