from bench.cache_threshold import pick_threshold


def test_pick_threshold():
    para = [0.05 + 0.05 * i / 49 for i in range(50)]
    non = [0.12 + 0.3 * i / 49 for i in range(50)]
    t = pick_threshold(para + non, [True] * 50 + [False] * 50)
    assert 0.10 <= t < 0.12


def test_no_valid_threshold_returns_zero():
    assert pick_threshold([0.1, 0.2, 0.3], [False] * 3) == 0.0


def _fake(name, n, seed):
    # qqp: duplicates close to each other, non-duplicates far; paws: everything identical-ish
    if name == "qqp":
        return ["a%d" % i for i in range(n)], ["b%d" % i for i in range(n)], [i % 2 == 0 for i in range(n)]
    return ["a%d" % i for i in range(n)], ["b%d" % i for i in range(n)], [i % 2 == 0 for i in range(n)]


def _embed(texts):
    import numpy as np
    out = []
    for t in texts:
        i = int(t[1:])
        # pairs a_i/b_i differ by an angle: small for even i (paraphrase), large for odd i
        ang = 0.05 if i % 2 == 0 else 1.0
        out.append([1.0, 0.0] if t[0] == "a" else [np.cos(ang), np.sin(ang)])
    return np.array(out)


def test_cli_writes_qqp_and_paws_sections(tmp_path):
    import json
    from bench.cache_threshold import main
    out = tmp_path / "r.json"
    main(n=100, load=_fake, embed=_embed, out=str(out))
    d = json.loads(out.read_text())
    assert d["tuning_set"] == "qqp" and 0.0012 <= d["threshold"] < 0.4 and d["hit_rate"] == 1.0
    assert d["paws_stress"]["n_pairs"] == 100 and "best_threshold_meeting_1pct" in d["paws_stress"]


def test_curve_has_no_negative_thresholds(tmp_path):
    import json
    from bench.cache_threshold import main
    out = tmp_path / "r.json"
    main(n=100, load=_fake, embed=_embed, out=str(out))
    assert all(c["threshold"] >= 0 for c in json.loads(out.read_text())["curve"])


def test_v1default_section_written(tmp_path):
    import json
    from bench.cache_threshold import main
    out = tmp_path / "r.json"
    main(n=100, load=_fake, embed=_embed, out=str(out))
    d = json.loads(out.read_text())
    assert "threshold_5pct" not in d
    v = d["v1default"]
    assert v["threshold"] == 0.15 and v["hit_rate"] == 1.0 and v["false_hit_rate"] == 0.0
    assert v["paws_hit_rate"] == 1.0 and v["paws_false_hit_rate"] == 0.0
