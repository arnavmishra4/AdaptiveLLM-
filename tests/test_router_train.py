from router_train.train import cv_baselines


def test_cv_baselines():
    # source a is always "small", source b always "large"; overall majority is small (6 of 10)
    sources = ["a"] * 6 + ["b"] * 4
    y = ["small"] * 6 + ["large"] * 4
    b = cv_baselines(sources, y)
    assert b["category_majority"] == 1.0
    assert abs(b["majority"] - 0.6) < 1e-9
