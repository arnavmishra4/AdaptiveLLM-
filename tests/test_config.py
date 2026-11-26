import pathlib

import yaml

CFG = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "config.yaml").read_text())


def test_tiers_and_fallbacks():
    names = {m["model_name"] for m in CFG["model_list"]}
    assert {"small", "medium", "medium-eagle", "large"} <= names
    fallbacks = CFG["router_settings"]["fallbacks"]
    assert {"small": ["medium", "large"]} in fallbacks
    assert {"medium": ["large"]} in fallbacks
    assert {"large": ["medium"]} in fallbacks


def test_no_literal_secrets():
    for m in CFG["model_list"]:
        key = m["litellm_params"].get("api_key", "dummy")
        assert key == "dummy" or key.startswith("os.environ/"), m["model_name"]
    assert CFG["general_settings"]["master_key"].startswith("os.environ/")


def test_large_is_gpt_oss():
    large = next(m for m in CFG["model_list"] if m["model_name"] == "large")["litellm_params"]
    assert large["model"] == "groq/openai/gpt-oss-120b"
    assert large["reasoning_effort"] == "low"
    assert large["extra_body"] == {"include_reasoning": False}
