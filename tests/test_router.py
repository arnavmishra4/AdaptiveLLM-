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
    assert sorted(ts)[47] < 0.020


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
