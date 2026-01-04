from __future__ import annotations

import html
import importlib.util
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse

from config import settings
import canonicalize_dedupe as canon


def _load_module(module_name: str, filename: str):
    base = Path(__file__).resolve().parent
    path = base / filename
    if not path.exists():
        raise RuntimeError(f"Missing file: {filename} (expected at {path})")
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


search_mod = _load_module("search_mod", "2_search.py")
extract_mod = _load_module("extract_mod", "3_extract.py")
chunk_mod = _load_module("chunk_mod", "4_chunk.py")
bm25_mod = _load_module("bm25_mod", "5_bm25.py")
ce_mod = _load_module("ce_mod", "5_cross_encoder.py")

planner_mod = _load_module("llm_planner_mod", "1_llm_planner.py")


app = FastAPI(title="Generic Search API (2 queries → search → canonicalize/dedupe → extract(OCR) → chunk → rerank)")

RERANKER = None


@app.on_event("startup")
def _startup():
    global RERANKER
    RERANKER = ce_mod.CrossEncoderReranker(settings.reranker_model)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _bool_env(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def _pick_queries(user_query: str) -> List[str]:
    user_query = (user_query or "").strip()
    if not user_query:
        return []

    use_planner = _bool_env("ENABLE_SMALL_LLM_PLANNER", False)
    if not use_planner:
        # vẫn trả 2 query cho đúng yêu cầu (fallback)
        return [user_query, user_query]

    try:
        qs = planner_mod.plan_queries_llm(
            question=user_query,
            base_url=settings.small_llm_base_url,
            api_key=settings.small_llm_api_key,
            model=settings.small_llm_model,
            api_style=settings.small_llm_api_style,
        )
        qs = [q for q in (qs or []) if isinstance(q, str) and q.strip()]
        if len(qs) >= 2:
            return qs[:2]
        if len(qs) == 1:
            return [qs[0], user_query]
        return [user_query, user_query]
    except Exception:
        return [user_query, user_query]


def _search_merge_and_dedupe(queries: List[str], max_results: int) -> List[Dict[str, Any]]:
    provider = (os.getenv("SEARCH_PROVIDER") or "tavily").strip().lower()
    collected: List[Dict[str, Any]] = []

    for q in queries:
        items = search_mod.search_web(q, provider=provider, max_results=max_results)
        for it in items:
            it = dict(it)
            it["query_used"] = q
            collected.append(it)

    # canonicalize + filter + dedupe
    deduped = canon.dedupe_search_items(collected, url_key="href")
    return deduped


def _extract_all(search_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for it in search_items:
        url = (it.get("href") or "").strip()
        if not url:
            continue

        doc = extract_mod.fetch_and_extract(
            url,
            timeout=settings.http_timeout_secs,
            user_agent=settings.http_user_agent,
            max_pdf_pages=settings.max_pages_fetch,
            ocr_enabled=settings.ocr_enabled,
            ocr_lang=settings.ocr_lang,
            ocr_max_pages=settings.ocr_max_pages,
            ocr_min_chars=settings.ocr_min_chars,
            ocr_zoom=settings.ocr_zoom,
        )
        if not doc:
            continue

        meta = doc.get("doc") or {}
        if not meta.get("title"):
            meta["title"] = it.get("title") or ""
        meta["engine_score"] = it.get("score")
        meta["published_date"] = it.get("published_date")
        meta["url"] = meta.get("url") or url
        meta["queries_used"] = it.get("queries_used") or ([it.get("query_used")] if it.get("query_used") else [])

        out.append({"meta": meta, "text": doc.get("text") or ""})

    return out


def _chunk_all(extracted_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunk_fn = getattr(chunk_mod, "chunk_text", None)
    if chunk_fn is None:
        raise RuntimeError("chunk_mod must expose chunk_text()")

    all_chunks: List[Dict[str, Any]] = []
    for d in extracted_docs:
        meta = d["meta"]
        text = d["text"]
        chunks = chunk_fn(
            text=text,
            doc_meta=meta,
            window_tokens=settings.chunk_window_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        if settings.max_chunks_per_source and settings.max_chunks_per_source > 0:
            chunks = chunks[: settings.max_chunks_per_source]
        all_chunks.extend(chunks)
    return all_chunks


def _rerank_with_scores(query: str, chunks: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    global RERANKER
    if not chunks:
        return []
    if RERANKER is None:
        raise RuntimeError("Reranker not initialized yet.")

    pairs = [(query, ch.get("text", "")) for ch in chunks]
    scores = RERANKER.model.predict(pairs)
    scored = list(zip([float(s) for s in scores], chunks))
    scored.sort(key=lambda x: x[0], reverse=True)

    out = []
    for s, ch in scored[: min(top_k, len(scored))]:
        item = dict(ch)
        item["rerank_score"] = s
        out.append(item)
    return out


def run_pipeline(user_query: str) -> Dict[str, Any]:
    t0 = _now_ms()

    queries = _pick_queries(user_query)
    t1 = _now_ms()

    search_items = _search_merge_and_dedupe(queries, max_results=settings.tavily_max_results)
    t2 = _now_ms()

    extracted = _extract_all(search_items)
    t3 = _now_ms()

    chunks = _chunk_all(extracted)
    t4 = _now_ms()

    prefiltered = bm25_mod.bm25_prefilter(user_query, chunks, top_m=settings.prefilter_top_m)
    t5 = _now_ms()

    reranked = _rerank_with_scores(user_query, prefiltered, top_k=settings.rerank_top_k)
    t6 = _now_ms()

    results: List[Dict[str, Any]] = []
    for ch in reranked:
        meta = ch.get("meta") or {}
        results.append(
            {
                "title": meta.get("title") or "",
                "url": meta.get("url") or "",
                "queries_used": meta.get("queries_used") or [],
                "engine_score": meta.get("engine_score"),
                "published_date": meta.get("published_date"),
                "content_type": meta.get("content_type"),
                "extraction_method": meta.get("extraction_method"),
                "chunk_index": ch.get("chunk_index"),
                "loc_path": ch.get("loc_path"),
                "words": ch.get("words"),
                "rerank_score": ch.get("rerank_score"),
                "text": ch.get("text") or "",
            }
        )

    return {
        "query": user_query,
        "queries_used": queries,
        "counts": {
            "search_items": len(search_items),
            "extracted_docs": len(extracted),
            "chunks_total": len(chunks),
            "chunks_prefiltered": len(prefiltered),
            "chunks_returned": len(results),
        },
        "timings_ms": {
            "planner": t1 - t0,
            "search": t2 - t1,
            "extract": t3 - t2,
            "chunk": t4 - t3,
            "bm25": t5 - t4,
            "rerank": t6 - t5,
            "total": t6 - t0,
        },
        "results": results,
    }


UI_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Search UI</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; }
    input[type=text] { width: 70%; padding: 10px; }
    button { padding: 10px 14px; }
    .meta { color: #666; font-size: 12px; margin-top: 4px; }
    .card { border: 1px solid #ddd; border-radius: 10px; padding: 14px; margin: 12px 0; }
    pre { white-space: pre-wrap; word-break: break-word; background: #fafafa; padding: 10px; border-radius: 8px; }
    .err { color: #b00020; white-space: pre-wrap; }
  </style>
</head>
<body>
  <h2>Generic Search API - UI</h2>
  <form method="post" action="/ui">
    <input type="text" name="q" placeholder="Nhập query..." value="__Q__">
    <button type="submit">Search</button>
  </form>
  <div class="meta">Pipeline: 2 queries → search → canonicalize/dedupe → extract(OCR) → chunk → BM25 → cross-encoder</div>
  __CONTENT__
</body>
</html>
"""

def _render_ui(q: str, content_html: str) -> str:
    return UI_HTML.replace("__Q__", html.escape(q or "", quote=True)).replace("__CONTENT__", content_html or "")

@app.get("/", response_class=HTMLResponse)
def home():
    return _render_ui("", "")

@app.post("/ui", response_class=HTMLResponse)
def ui_search(q: str = Form(...)):
    q = (q or "").strip()
    if not q:
        return _render_ui("", "<div class='err'>Query rỗng.</div>")

    try:
        payload = run_pipeline(q)
        content_parts: List[str] = []

        c = payload["counts"]
        t = payload["timings_ms"]
        content_parts.append(
            "<div class='meta'>"
            f"queries_used={html.escape(str(payload['queries_used']))} | "
            f"search={c['search_items']} extracted={c['extracted_docs']} "
            f"chunks={c['chunks_total']} prefiltered={c['chunks_prefiltered']} returned={c['chunks_returned']} | "
            f"total={t['total']}ms (search {t['search']} / extract {t['extract']} / rerank {t['rerank']})"
            "</div>"
        )

        for i, r in enumerate(payload["results"], 1):
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            meta_line = (
                f"#{i} | rerank={r.get('rerank_score', 0):.4f} | engine={r.get('engine_score')} | "
                f"chunk_index={r.get('chunk_index')} | words={r.get('words')} | "
                f"queries_used={r.get('queries_used')} | type={r.get('content_type')} | method={r.get('extraction_method')}"
            )
            content_parts.append(
                "<div class='card'>"
                f"<div><b>{html.escape(title or '(no title)')}</b></div>"
                f"<div class='meta'><a href='{html.escape(url, quote=True)}' target='_blank'>{html.escape(url)}</a></div>"
                f"<div class='meta'>{html.escape(meta_line)}</div>"
                f"<pre>{html.escape((r.get('text') or '').strip())}</pre>"
                "</div>"
            )

        return _render_ui(q, "\n".join(content_parts))

    except Exception as e:
        err = f"{e}\n\n{traceback.format_exc()}"
        return _render_ui(q, f"<div class='err'>{html.escape(err)}</div>")

@app.post("/api/search")
def api_search(payload: Dict[str, Any]):
    q = (payload.get("query") or "").strip()
    if not q:
        return JSONResponse({"error": "Missing 'query'."}, status_code=400)
    try:
        return run_pipeline(q)
    except Exception as e:
        return JSONResponse({"error": str(e), "trace": traceback.format_exc()}, status_code=500)

@app.get("/healthz")
def healthz():
    ok = RERANKER is not None
    return {"ok": ok, "reranker_model": settings.reranker_model if ok else None}

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
