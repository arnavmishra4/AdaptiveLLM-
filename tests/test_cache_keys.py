from keys import build_knn_query, context_hash, is_time_sensitive, namespace, should_cache


def test_same_text_different_history_differs():
    h1 = [{"role": "user", "content": "list two films"}, {"role": "assistant", "content": "A and B"}]
    h2 = [{"role": "user", "content": "list two books"}, {"role": "assistant", "content": "C and D"}]
    assert context_hash(h1) != context_hash(h2)
    assert context_hash(h1) == context_hash([dict(m) for m in h1])


def test_empty_history_is_constant():
    assert context_hash([]) == context_hash([])
    assert context_hash([]) != ""


def test_namespace_default():
    assert namespace(None) == "anon"
    assert namespace("u1") == "u1"


def test_time_sensitive():
    for text in ["what's the weather today", "latest news", "price of bitcoin now", "2026 election results"]:
        assert is_time_sensitive(text), text
    assert not is_time_sensitive("reverse a string in python")


def test_should_cache():
    assert not should_cache(used_tools=True, text="reverse a string")
    assert not should_cache(used_tools=False, text="latest news")
    assert should_cache(used_tools=False, text="reverse a string")


def test_knn_query_filters():
    q = build_knn_query("u1", "abc", 1)
    assert "@ns:{u1}" in q and "@ctx:{abc}" in q and "KNN 1" in q


def test_knn_query_escapes_tag_chars():
    q = build_knn_query("user-1:x", "abc", 1)
    assert r"@ns:{user\-1\:x}" in q


def test_cache_threshold_comes_from_tuned_file_not_unsafe_default(tmp_path):
    import json
    import pytest
    from keys import cache_threshold
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"threshold": 0.0}))
    assert cache_threshold({}, f) == 0.0
    assert cache_threshold({"CACHE_THRESHOLD": "0.05"}, f) == 0.05
    with pytest.raises(FileNotFoundError):
        cache_threshold({}, tmp_path / "missing.json")
