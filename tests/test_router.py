import time

import pytest

import prompted
from classifier import TierRouter
from router_train.train import fit

TIERS = {"small", "medium", "large"}


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    rows = (
        [("Fix the grammar in sentence number %d." % i, "small") for i in range(10)]
        + [("Summarize this article about topic %d in a few lines." % i, "medium") for i in range(10)]
        + [("Prove rigorously that theorem %d holds for all groups, step by step." % i, "large") for i in range(10)]
    )
    p = tmp_path_factory.mktemp("art") / "router.joblib"
    fit([t for t, _ in rows], [l for _, l in rows], p)
    return p


@pytest.fixture(scope="module")
def router(artifact):
    return TierRouter(artifact)


def msgs(text):
    return [{"role": "user", "content": text}]


def test_returns_valid_tier(router):
    assert router.route(msgs("What is 2+2?")) in TIERS


def test_empty_and_long_prompt(router):
    assert router.route(msgs("")) in TIERS
    assert router.route([]) in TIERS
    assert router.route(msgs("word " * 2500)) in TIERS


@pytest.mark.slow
def test_latency_under_20ms(router):
    m = msgs("explain how the system works " * 40)  # 200 words
    for _ in range(5):
        router.route(m)
    ts = []
    for _ in range(50):
        t = time.perf_counter()
        router.route(m)
        ts.append(time.perf_counter() - t)
    assert sorted(ts)[25] < 0.020  # median; p95 swings 17-23 ms with laptop load (ledger ruling)


def test_threshold_monotonic(artifact):
    prompts = [msgs(f"{w} item {i}") for i, w in enumerate(["Fix grammar", "Summarize text", "Prove theorem", "hello"] * 13)][:50]
    r = TierRouter(artifact)
    counts = []
    for th in (0.9, 0.7, 0.5, 0.3, 0.1):
        r.threshold = th
        counts.append(sum(r.route(p) == "small" for p in prompts))
    assert counts == sorted(counts, reverse=True)


def test_route_v1_mapping(monkeypatch):
    monkeypatch.setattr(prompted, "_generate", lambda prompt: "cloud-glm")
    assert prompted.route_v1("hard thing") == "large"
    monkeypatch.setattr(prompted, "_generate", lambda prompt: "local-model")
    assert prompted.route_v1("easy") == "small"


def test_route_prompted3(monkeypatch):
    monkeypatch.setattr(prompted, "_generate", lambda prompt: "medium")
    assert prompted.route_prompted3("x") == "medium"
    monkeypatch.setattr(prompted, "_generate", lambda prompt: "garbage")
    assert prompted.route_prompted3("x") == "small"


def test_chat_uses_router(monkeypatch):
    import app as chat_app

    class Fake:
        def route(self, messages):
            return "large"

    monkeypatch.setattr(chat_app, "_router", Fake())
    assert chat_app.pick_tier(msgs("hi")) == "large"


def test_train_missing_labels(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, "-m", "router_train.train", "--labels", str(tmp_path / "nope.json")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "labels file not found" in (r.stderr + r.stdout)


def _app_state(monkeypatch, tmp_path):
    import types as t
    import app as chat_app

    monkeypatch.setattr(chat_app, "_router", None)
    monkeypatch.setattr(chat_app, "_router_failed", False)
    monkeypatch.setattr(chat_app, "cache_check", lambda *a: None)
    monkeypatch.setattr(chat_app, "cache_save", lambda *a: None)
    monkeypatch.setattr(chat_app, "llm_create", lambda **k: t.SimpleNamespace(
        choices=[t.SimpleNamespace(message=t.SimpleNamespace(content="ok", tool_calls=None))]))
    return chat_app


def test_pick_tier_falls_back_when_artifact_missing(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    chat_app = _app_state(monkeypatch, tmp_path)
    loads = []

    def bad_load(*a, **k):
        loads.append(1)
        raise FileNotFoundError("nope")

    monkeypatch.setattr(chat_app, "TierRouter", bad_load)
    c = TestClient(chat_app.app)
    for _ in range(2):
        r = c.post("/chat", json={"text": "hi there", "use_tools": False})
        assert r.status_code == 200 and r.json()["model_used"] == "large"
    assert len(loads) == 1


def test_pick_tier_falls_back_on_predict_error(monkeypatch, tmp_path):
    chat_app = _app_state(monkeypatch, tmp_path)

    class Boom:
        def route(self, m):
            raise RuntimeError("x")

    monkeypatch.setattr(chat_app, "_router", Boom())
    assert chat_app.pick_tier(msgs("hi")) == "large"
    assert chat_app.pick_tier(msgs("hi")) == "large"


def test_startup_warmup_failure_does_not_crash(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    chat_app = _app_state(monkeypatch, tmp_path)
    monkeypatch.setattr(chat_app, "TierRouter", lambda *a, **k: (_ for _ in ()).throw(OSError("bad")))
    with TestClient(chat_app.app) as c:
        assert c.get("/health").status_code == 200
    assert chat_app._router_failed


def test_route_with_tool_call_history(router):
    m = [{"role": "user", "content": "weather?"},
         {"role": "assistant", "tool_calls": [{"id": "1"}]},
         {"role": "tool", "content": "sunny", "tool_call_id": "1"},
         {"role": "user", "content": "thanks"}]
    assert router.route(m) in TIERS
    assert router.route([{"role": "assistant", "tool_calls": []}, {"role": "user", "content": "x"}]) in TIERS


@pytest.mark.parametrize("probs,want", [
    ((0.60, 0.30, 0.10), "small"),    # p_up 0.40 < 0.5
    ((0.49, 0.26, 0.25), "medium"),   # p_up 0.51, large share 0.49 < 0.5
    ((0.49, 0.255, 0.255), "large"),  # large share exactly 0.5
    ((0.50, 0.25, 0.25), "large"),    # p_up exactly 0.5 is not below threshold
    ((0.0, 0.0, 1.0), "large"),
    ((1.0, 0.0, 0.0), "small"),
])
def test_decision_rule_boundaries(probs, want, monkeypatch):
    import numpy as np
    import classifier

    monkeypatch.setattr(classifier, "embed", lambda texts: None)

    r = TierRouter.__new__(TierRouter)
    r.threshold = 0.5
    r.clf = type("C", (), {"classes_": ["small", "medium", "large"],
                           "predict_proba": lambda self, X: np.array([probs])})()
    assert r.route(msgs("x")) == want


def test_p_up_zero_no_division(monkeypatch):
    import numpy as np
    import classifier

    monkeypatch.setattr(classifier, "embed", lambda t: None)
    r = TierRouter.__new__(TierRouter)
    r.threshold = 0.0
    r.clf = type("C", (), {"classes_": ["small", "medium", "large"],
                           "predict_proba": lambda self, X: np.array([(1.0, 0.0, 0.0)])})()
    assert r.route(msgs("x")) in TIERS
