from bench.cache_threshold import pick_threshold


def test_pick_threshold():
    para = [0.05 + 0.05 * i / 49 for i in range(50)]
    non = [0.12 + 0.3 * i / 49 for i in range(50)]
    t = pick_threshold(para + non, [True] * 50 + [False] * 50)
    assert 0.10 <= t < 0.12


def test_no_valid_threshold_returns_zero():
    assert pick_threshold([0.1, 0.2, 0.3], [False] * 3) == 0.0
