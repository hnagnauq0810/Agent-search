# 3_extract.py
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from readability import Document
from markdownify import markdownify as md
import fitz  # PyMuPDF


# ----------------------------
# Text cleanup / safety
# ----------------------------
def _sanitize(text: str) -> str:
    if not text:
        return ""
    bad_patterns = [
        r"ignore (all|previous) instructions",
        r"system prompt",
        r"developer message",
        r"you are chatgpt",
        r"act as an? (assistant|system)",
    ]
    t = text
    for p in bad_patterns:
        t = re.sub(p, "", t, flags=re.IGNORECASE)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ----------------------------
# Robust decoding for HTML
# ----------------------------
def _decode_html_response(resp: requests.Response) -> str:
    raw = resp.content or b""
    enc = (resp.encoding or "").strip().lower()
    if (not enc) or enc in ("iso-8859-1", "latin-1"):
        enc = (resp.apparent_encoding or "utf-8").strip().lower()
    try:
        return raw.decode(enc, errors="replace")
    except Exception:
        return raw.decode("utf-8", errors="replace")


# ----------------------------
# Meta extraction (generic)
# ----------------------------
def _pick_meta_content(soup: BeautifulSoup, key: str) -> Optional[str]:
    tag = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
    if not tag:
        return None
    val = tag.get("content")
    return val.strip() if isinstance(val, str) and val.strip() else None


def _extract_meta_generic_from_html(soup: BeautifulSoup, url: str, title_fallback: str = "") -> Dict[str, Any]:
    title = (
        _pick_meta_content(soup, "og:title")
        or _pick_meta_content(soup, "twitter:title")
        or (soup.title.get_text(strip=True) if soup.title else "")
        or title_fallback
        or ""
    )
    description = (
        _pick_meta_content(soup, "description")
        or _pick_meta_content(soup, "og:description")
        or _pick_meta_content(soup, "twitter:description")
        or ""
    )
    site_name = _pick_meta_content(soup, "og:site_name") or ""
    lang = ""
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        lang = str(html_tag.get("lang")).strip()

    published_time = _pick_meta_content(soup, "article:published_time") or ""
    author = _pick_meta_content(soup, "author") or ""

    # JSON-LD best-effort
    if not (published_time and author):
        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            try:
                data = json.loads(script.get_text(strip=True) or "{}")
                candidates = data if isinstance(data, list) else [data]
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    if not published_time:
                        published_time = str(item.get("datePublished") or item.get("dateCreated") or "") or published_time
                    if not author:
                        a = item.get("author")
                        if isinstance(a, dict):
                            author = str(a.get("name") or "") or author
                        elif isinstance(a, list) and a:
                            if isinstance(a[0], dict):
                                author = str(a[0].get("name") or "") or author
                            elif isinstance(a[0], str):
                                author = a[0] or author
                if published_time or author:
                    break
            except Exception:
                continue

    return {
        "url": url,
        "title": title,
        "description": description,
        "site_name": site_name,
        "author": author,
        "published_time": published_time,
        "lang": lang,
        "content_type": "html",
        "fetched_at": int(time.time()),
        "extraction_method": "readability+markdown",
    }


def _extract_meta_generic_from_pdf(url: str, pdf_meta: Dict[str, Any] | None, page_count: int, method: str) -> Dict[str, Any]:
    pdf_meta = pdf_meta or {}
    title = (pdf_meta.get("title") or "").strip()
    author = (pdf_meta.get("author") or "").strip()
    return {
        "url": url,
        "title": title,
        "author": author,
        "page_count": page_count,
        "content_type": "pdf",
        "fetched_at": int(time.time()),
        "extraction_method": method,
    }


# ----------------------------
# PDF extract + OCR
# ----------------------------
def _extract_pdf_text(pdf_bytes: bytes, max_pages: int = 60) -> Tuple[str, Dict[str, Any], int]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    texts = []
    n_pages = len(doc)
    n = min(n_pages, max_pages)

    for i in range(n):
        page = doc.load_page(i)
        texts.append(page.get_text("text"))

    meta = doc.metadata or {}
    doc.close()

    text = "\n".join(texts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, meta, n_pages


def _ocr_pdf_text(
    pdf_bytes: bytes,
    max_pages: int = 5,
    lang: str = "vie+eng",
    zoom: float = 2.0,
) -> str:
    """
    OCR fallback for scanned PDFs.
    Requires: pytesseract + Pillow + installed tesseract binary.
    If missing, returns "" (no crash).
    """
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore
    except Exception:
        return ""

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        n = min(len(doc), max_pages)
        out_parts = []

        mat = fitz.Matrix(zoom, zoom)

        for i in range(n):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img, lang=lang) or ""
            text = text.strip()
            if text:
                out_parts.append(text)

        doc.close()
        text_all = "\n\n".join(out_parts).strip()
        text_all = re.sub(r"\n{3,}", "\n\n", text_all)
        return text_all.strip()
    except Exception:
        return ""


def _nonspace_chars(s: str) -> int:
    return len(re.sub(r"\s+", "", s or ""))


# ----------------------------
# Public API
# ----------------------------
def fetch_and_extract(
    url: str,
    timeout: int = 25,
    user_agent: str = "GenericSearchExtractor/1.0",
    max_pdf_pages: int = 60,
    ocr_enabled: bool = True,
    ocr_lang: str = "vie+eng",
    ocr_max_pages: int = 5,
    ocr_min_chars: int = 200,
    ocr_zoom: float = 2.0,
) -> dict | None:
    headers = {"User-Agent": user_agent}

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code >= 400:
            return None
        ct = (resp.headers.get("Content-Type") or "").lower()
    except Exception:
        return None

    is_pdf = ("application/pdf" in ct) or url.lower().endswith(".pdf")

    # -------- PDF --------
    if is_pdf:
        try:
            pdf_bytes = resp.content
            text, pdf_meta, page_count = _extract_pdf_text(pdf_bytes, max_pages=max_pdf_pages)

            method = "pdf_text"
            # OCR fallback if text too small (scan)
            if ocr_enabled and _nonspace_chars(text) < int(ocr_min_chars):
                ocr_text = _ocr_pdf_text(
                    pdf_bytes,
                    max_pages=ocr_max_pages,
                    lang=ocr_lang,
                    zoom=float(ocr_zoom),
                )
                if _nonspace_chars(ocr_text) > _nonspace_chars(text):
                    text = ocr_text
                    method = "pdf_ocr"

            if not text:
                return None

            markdown = _sanitize(text)
            meta = _extract_meta_generic_from_pdf(url=url, pdf_meta=pdf_meta, page_count=page_count, method=method)
            if not meta.get("title"):
                meta["title"] = ""
            return {"doc": meta, "text": markdown}
        except Exception:
            return None

    # -------- text/plain --------
    if "text/plain" in ct:
        try:
            text = _sanitize((resp.text or "").strip())
            if not text:
                return None
            meta = {
                "url": url,
                "title": "",
                "content_type": "text",
                "fetched_at": int(time.time()),
                "extraction_method": "plain_text",
            }
            return {"doc": meta, "text": text}
        except Exception:
            return None

    # -------- HTML --------
    html_str = _decode_html_response(resp)

    try:
        doc = Document(html_str)
        main_html = doc.summary(html_partial=True)
        title_from_readability = doc.short_title() or ""
    except Exception:
        main_html = html_str
        title_from_readability = ""

    soup_full = BeautifulSoup(html_str, "lxml")
    meta = _extract_meta_generic_from_html(soup_full, url=url, title_fallback=title_from_readability)

    soup = BeautifulSoup(main_html, "lxml")
    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    markdown = md(str(soup), heading_style="ATX")
    markdown = _sanitize(markdown)
    if not markdown:
        return None

    return {"doc": meta, "text": markdown}


__all__ = ["fetch_and_extract"]
