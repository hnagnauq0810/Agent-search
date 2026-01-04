from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_KEYS = {
    "fbclid", "gclid", "yclid", "mc_cid", "mc_eid",
    "igshid", "spm", "ref", "ref_src", "utm_source", "utm_medium",
    "utm_campaign", "utm_term", "utm_content",
}

_BAD_EXT_RE = re.compile(r"\.(jpg|jpeg|png|gif|webp|svg|mp4|mov|avi|mkv|mp3|wav|zip|rar|7z|tar|gz)(?:$|\?)", re.I)
_BAD_PATH_RE = re.compile(r"/(login|signin|signup|register|account|privacy|terms)(?:/|$)", re.I)
_BAD_HOST_RE = re.compile(r"(^|\.)facebook\.com$|(^|\.)t\.co$|(^|\.)m\.facebook\.com$", re.I)

def canonicalize_url(url: str, default_scheme: str = "https") -> str:
    """
    - normalize scheme/host lower
    - drop fragments
    - remove common tracking params (utm_*, fbclid, gclid...)
    """
    u = (url or "").strip()
    if not u:
        return ""

    sp = urlsplit(u)

    scheme = (sp.scheme or default_scheme).lower()
    netloc = (sp.netloc or "").lower()
    path = sp.path or ""

    # if url like "example.com/..." without scheme
    if not netloc and sp.path and "://" not in u:
        sp2 = urlsplit(f"{default_scheme}://{u}")
        scheme = sp2.scheme.lower()
        netloc = sp2.netloc.lower()
        path = sp2.path or ""
        query = sp2.query
    else:
        query = sp.query

    # remove tracking params
    q_out = []
    for k, v in parse_qsl(query, keep_blank_values=True):
        kl = (k or "").lower()
        if kl.startswith("utm_") or kl in _TRACKING_KEYS:
            continue
        q_out.append((k, v))
    query2 = urlencode(q_out, doseq=True)

    return urlunsplit((scheme, netloc, path, query2, ""))

def is_trash_url(url: str) -> bool:
    u = (url or "").strip()
    if not u:
        return True
    sp = urlsplit(u)
    host = (sp.netloc or "").lower()
    path = (sp.path or "").lower()

    if not host:
        return True
    if _BAD_HOST_RE.search(host):
        return True
    if _BAD_EXT_RE.search(u):
        return True
    if _BAD_PATH_RE.search(path):
        return True
    return False

def dedupe_search_items(items: List[Dict[str, Any]], url_key: str = "href") -> List[Dict[str, Any]]:
    """
    Dedupe by canonical URL.
    - keep item with higher 'score' if present, else longer 'body'
    - merge query_used into list 'queries_used'
    """
    best: Dict[str, Dict[str, Any]] = {}

    def item_score(it: Dict[str, Any]) -> Tuple[float, int]:
        s = it.get("score")
        try:
            s = float(s) if s is not None else -1.0
        except Exception:
            s = -1.0
        body_len = len((it.get("body") or it.get("snippet") or "") or "")
        return (s, body_len)

    for it in items:
        raw = (it.get(url_key) or it.get("url") or "").strip()
        can = canonicalize_url(raw)
        if not can or is_trash_url(can):
            continue

        it2 = dict(it)
        it2[url_key] = can

        q_used = it2.get("query_used")
        if q_used:
            it2["queries_used"] = [q_used] if isinstance(q_used, str) else list(q_used)

        if can not in best:
            best[can] = it2
            continue

        # merge queries_used
        prev = best[can]
        prev_qs = prev.get("queries_used") or []
        new_qs = it2.get("queries_used") or []
        merged_qs = []
        for x in list(prev_qs) + list(new_qs):
            if x and x not in merged_qs:
                merged_qs.append(x)
        if merged_qs:
            prev["queries_used"] = merged_qs

        # choose better item
        if item_score(it2) > item_score(prev):
            # keep merged queries_used
            it2["queries_used"] = prev.get("queries_used")
            best[can] = it2

    return list(best.values())
