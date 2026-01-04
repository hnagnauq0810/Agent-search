from __future__ import annotations
import time
import requests
from typing import Any
from config import settings


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(n)))


def _tavily_headers() -> dict[str, str]:
    if not settings.tavily_api_key:
        raise RuntimeError("Missing TAVILY_API_KEY in .env")
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.tavily_api_key}",
    }


def tavily_search(query: str, max_results: int) -> dict[str, Any]:
    url = settings.tavily_base_url.rstrip("/") + "/search"
    max_results = _clamp(max_results, 0, 20)

    payload: dict[str, Any] = {
        "query": query,
        "topic": settings.tavily_topic,
        "search_depth": settings.tavily_search_depth,
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "timeout": float(settings.tavily_timeout_sec),
    }

    # optional filters (generic)
    include_domains = list(settings.tavily_include_domains or [])
    exclude_domains = list(settings.tavily_exclude_domains or [])
    if include_domains:
        payload["include_domains"] = include_domains
    if exclude_domains:
        payload["exclude_domains"] = exclude_domains

    if str(settings.tavily_search_depth).lower() == "advanced":
        payload["chunks_per_source"] = _clamp(settings.tavily_chunks_per_source, 1, 3)

    last_err = None
    for attempt in range(3):
        try:
            resp = requests.post(
                url,
                headers=_tavily_headers(),
                json=payload,
                timeout=settings.tavily_timeout_sec + 5,
            )
            if resp.status_code == 429:
                time.sleep(1.2 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Tavily HTTP {resp.status_code}: {resp.text[:400]}")
            return resp.json()
        except Exception as e:
            last_err = e
            time.sleep(0.6 * (attempt + 1))

    raise RuntimeError(f"Tavily search failed: {last_err}")


def search_web(query: str, provider: str = "tavily", max_results: int = 10) -> list[dict]:
    provider = (provider or "tavily").lower()
    if provider not in ("tavily", "tavily_search"):
        raise RuntimeError(f"Unsupported SEARCH_PROVIDER={provider}. Use 'tavily'.")

    data = tavily_search(query, max_results=max_results)
    results = data.get("results") or []

    items: list[dict] = []
    for r in results:
        items.append(
            {
                "engine": "tavily",
                "title": r.get("title") or "",
                "href": r.get("url") or "",
                "body": r.get("content") or "",
                "score": r.get("score"),
                "published_date": r.get("published_date"),
            }
        )
    return items
