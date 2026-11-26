import search_web as sw


class FakeClient:
    def __init__(self, api_key=None):
        pass

    def search(self, params):
        return {"organic_results": [{"title": f"t{i}", "link": f"l{i}"} for i in range(10)]}


def test_search_web_respects_limit(monkeypatch):
    monkeypatch.setenv("SERP_API", "test")
    monkeypatch.setattr(sw.serpapi, "Client", FakeClient)
    out = sw.search_web(query="x", limit=3)
    assert len(out.splitlines()) == 3


def test_registry_imports_without_key(monkeypatch):
    monkeypatch.delenv("SERP_API", raising=False)
    import importlib
    import registry
    importlib.reload(registry)
    assert [t.__name__ for t in registry.ALL_Tools] == ["search_web"]
