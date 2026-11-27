import ast
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_modal_endpoints_require_proxy_auth():
    tree = ast.parse((ROOT / "serving/modal_app.py").read_text())
    calls = [
        d for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for d in f.decorator_list
        if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "web_server"
    ]
    assert len(calls) == 3
    for c in calls:
        assert any(k.arg == "requires_proxy_auth" and getattr(k.value, "value", None) is True
                   for k in c.keywords)


def test_litellm_sends_modal_auth_headers():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    own = [m for m in cfg["model_list"] if m["model_name"] != "large"]
    assert len(own) == 3
    for m in own:
        assert m["litellm_params"]["extra_headers"] == {
            "Modal-Key": "os.environ/MODAL_KEY", "Modal-Secret": "os.environ/MODAL_SECRET"}, m["model_name"]


def test_bench_tools_send_modal_headers(monkeypatch):
    from bench import live, metrics_parse

    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append(headers)
        return type("R", (), {"text": "", "raise_for_status": lambda self: None})()

    monkeypatch.setattr("httpx.get", fake_get)
    monkeypatch.setenv("SMALL_URL", "http://x/v1")
    monkeypatch.setenv("VLLM_API_KEY", "k")
    monkeypatch.setenv("MODAL_KEY", "mk")
    monkeypatch.setenv("MODAL_SECRET", "ms")
    metrics_parse.fetch_metrics("small")
    live.cold_start_s("http://x", "k")
    for h in seen:
        assert h["Modal-Key"] == "mk" and h["Modal-Secret"] == "ms" and h["Authorization"] == "Bearer k"
    monkeypatch.delenv("MODAL_KEY")
    monkeypatch.delenv("MODAL_SECRET")
    seen.clear()
    live.cold_start_s("http://x", "k")
    assert seen == [{"Authorization": "Bearer k"}]


def test_modal_headers_half_set_is_an_error(monkeypatch):
    import pytest
    from bench.metrics_parse import modal_headers

    monkeypatch.setenv("MODAL_KEY", "mk")
    monkeypatch.delenv("MODAL_SECRET", raising=False)
    with pytest.raises(ValueError):
        modal_headers()
    monkeypatch.delenv("MODAL_KEY")
    assert modal_headers() == {}
