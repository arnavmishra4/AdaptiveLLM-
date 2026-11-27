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
