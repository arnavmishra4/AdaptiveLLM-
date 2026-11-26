import os

import serpapi


def search_web(query: str, limit: int = 3) -> str:
    """Search the web and return the top results as 'title: link' lines."""
    client = serpapi.Client(api_key=os.environ.get("SERP_API", ""))
    try:
        results = client.search({"engine": "google", "q": query, "hl": "en"})
    except serpapi.HTTPError as e:
        return f"Search API error ({e.status_code}): {e.error}"
    except serpapi.TimeoutError as e:
        return f"Search timed out: {e}"

    if "error" in results:
        return f"Search API returned an error: {results['error']}"

    organic_results = results.get("organic_results", [])[:limit]
    if not organic_results:
        return "No results found."
    return "\n".join(f"{r.get('title')}: {r.get('link')}" for r in organic_results)
