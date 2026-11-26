import pytest

from bench import cost

PRICES = {
    "modal_gpu_per_hour": {"L4": 0.80, "A10G": 1.10},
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
        {"tier": "small", "latency_s": None, "error": "boom"},
    ]
    # three good rows: two at 0.0004 and one free -> 0.0008 / 3 per request
    assert cost.cost_per_1k(rows, 1, PRICES) == pytest.approx(0.0008 / 3 * 1000)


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
