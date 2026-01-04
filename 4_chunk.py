from __future__ import annotations
import re
from typing import List, Dict, Any, Optional, Tuple


# =========================
# Normalize
# =========================
_SENT_END_RE = re.compile(r"[.!?…]+")
_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ0-9]+")

def normalize_text(text: str) -> str:
    """
    Normalize for robust paragraph/sentence chunking.
    - normalize newlines
    - join hyphen line-breaks
    - collapse multiple blank lines
    - trim spaces
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(ln.rstrip() for ln in text.splitlines())

    # join word broken by "-\n" (PDF artifacts)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # collapse many blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def word_count(s: str) -> int:
    return len(_WORD_RE.findall(s or ""))


def approx_tokens_from_words(words: int) -> int:
    # Rough token ~= 1.15 * words (stable for vi/en mix)
    return max(1, int(words * 1.15))


def approx_words_from_tokens(tokens: int) -> int:
    # inverse of approx_tokens_from_words
    return max(1, int(tokens / 1.15))


# =========================
# Paragraph & sentence splitting
# =========================
def split_paragraph_units(text: str) -> List[str]:
    """
    Return paragraph-like units.
    Priority:
      1) real paragraphs split by blank lines
      2) if no blank lines: group lines into pseudo-paragraphs using sentence-end heuristic
      3) fallback: whole text
    """
    text = text.strip()
    if not text:
        return []

    # 1) true paragraphs
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) >= 2:
        return paras

    # 2) pseudo paragraphs from lines (PDF often has 1 sentence per line)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    units: List[str] = []
    cur: List[str] = []
    cur_words = 0

    def flush():
        nonlocal cur, cur_words
        if cur:
            units.append(" ".join(cur).strip())
        cur = []
        cur_words = 0

    for ln in lines:
        # start new unit if this line looks like a bullet and current already has content
        is_bullet = bool(re.match(r"^\s*(?:[-*•]|(\d+[\)\.] )|([a-zđ]\))|([IVXLC]+\.) )", ln, flags=re.I))
        if is_bullet and cur_words >= 40:
            flush()

        cur.append(ln)
        cur_words += word_count(ln)

        # heuristic: if line ends a sentence and we already have enough words, end paragraph
        if cur_words >= 60 and _SENT_END_RE.search(ln[-3:]):
            flush()

    flush()
    if len(units) >= 2:
        return units

    # 3) fallback
    return [text]


def split_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter for vi/en:
    - split on punctuation end (. ! ? …) followed by whitespace/newline
    - keep punctuation with sentence
    """
    s = (text or "").strip()
    if not s:
        return []

    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()

    # Split by end punctuation boundary
    parts = re.split(r"(?<=[.!?…])\s+", s)
    out = [p.strip() for p in parts if p.strip()]
    return out if out else [s]


def split_long_unit_by_sentences(unit: str, max_words: int) -> List[str]:
    """
    If a single paragraph unit is too long, split it by sentences into segments <= max_words.
    """
    unit = (unit or "").strip()
    if not unit:
        return []

    if word_count(unit) <= max_words:
        return [unit]

    sents = split_sentences(unit)
    segs: List[str] = []
    cur: List[str] = []
    cur_w = 0

    def flush():
        nonlocal cur, cur_w
        if cur:
            segs.append(" ".join(cur).strip())
        cur = []
        cur_w = 0

    for sent in sents:
        w = word_count(sent)
        # if a single sentence is gigantic, hard-cut by words
        if w > max_words:
            flush()
            words = _WORD_RE.findall(sent)
            # rebuild chunks of words
            for i in range(0, len(words), max_words):
                segs.append(" ".join(words[i:i + max_words]).strip())
            continue

        if not cur or cur_w + w <= max_words:
            cur.append(sent)
            cur_w += w
        else:
            flush()
            cur.append(sent)
            cur_w = w

    flush()
    return [x for x in segs if x.strip()]


# =========================
# Packing paragraphs into chunks
# =========================
def pack_paragraph_chunks(
    units: List[str],
    target_words: int,
    min_words: int,
    max_words: int,
    overlap_words: int,
) -> List[Tuple[str, int, int]]:
    """
    Pack paragraph units into chunks:
    - never cross paragraph boundary unless needed (oversized paragraph -> split by sentences)
    - if adding next unit exceeds target_words:
        * if current >= min_words -> flush
        * else try to split next unit by sentences to fill up to target (soft)
    - overlap by keeping last units up to overlap_words
    Returns list of (chunk_text, unit_start_idx, unit_end_idx_exclusive)
    """
    chunks: List[Tuple[str, int, int]] = []

    # First, ensure no unit exceeds max_words (split if necessary)
    expanded: List[str] = []
    index_map: List[int] = []  # map expanded unit -> original unit index
    for i, u in enumerate(units):
        if word_count(u) > max_words:
            parts = split_long_unit_by_sentences(u, max_words=max_words)
            for p in parts:
                expanded.append(p)
                index_map.append(i)
        else:
            expanded.append(u)
            index_map.append(i)

    units = expanded

    cur_units: List[str] = []
    cur_w = 0
    cur_start = 0

    def flush(end_idx: int):
        nonlocal cur_units, cur_w, cur_start
        if not cur_units:
            return
        chunk_text = "\n\n".join(cur_units).strip()
        chunks.append((chunk_text, cur_start, end_idx))

        # build overlap
        if overlap_words > 0:
            kept: List[str] = []
            kept_w = 0
            for u in reversed(cur_units):
                w = word_count(u)
                if kept_w + w > overlap_words:
                    break
                kept.append(u)
                kept_w += w
            cur_units = list(reversed(kept))
            cur_w = sum(word_count(x) for x in cur_units)
            cur_start = max(0, end_idx - len(cur_units))
        else:
            cur_units = []
            cur_w = 0
            cur_start = end_idx

    i = 0
    while i < len(units):
        u = units[i].strip()
        if not u:
            i += 1
            continue

        w = word_count(u)

        if not cur_units:
            cur_start = i

        # fits into current chunk
        if cur_w + w <= target_words:
            cur_units.append(u)
            cur_w += w
            i += 1
            continue

        # would exceed target_words
        if cur_w >= min_words:
            flush(i)
            continue

        # cur is too short, try to "partially take" from this unit by sentence split (soft fill)
        # only do this if unit itself is somewhat splittable and not tiny
        if w > 30:
            parts = split_long_unit_by_sentences(u, max_words=max(50, target_words - cur_w))
            if parts:
                take = parts[0].strip()
                rest = " ".join(parts[1:]).strip() if len(parts) > 1 else ""
                if take and word_count(take) > 0:
                    cur_units.append(take)
                    cur_w += word_count(take)
                    flush(i + 1)  # we consumed (part of) unit i
                    if rest:
                        # replace current unit with rest and continue packing
                        units[i] = rest
                    else:
                        i += 1
                    continue

        # otherwise flush and start new chunk
        flush(i)

    # flush last
    flush(len(units))

    # remove empties
    chunks = [(t, a, b) for (t, a, b) in chunks if t.strip()]
    return chunks


# =========================
# Public API (drop-in for your pipeline)
# =========================
def chunk_text(
    text: str,
    doc_meta: dict,
    window_tokens: int = 450,
    overlap_tokens: int = 90,
) -> List[Dict[str, Any]]:
    """
    Paragraph-based chunking (no Điều/Khoản/Mục/Chương).
    Uses word-based targets derived from window_tokens for backward compatibility.

    Suggested starting point:
      window_tokens=450  -> target_words≈390
      overlap_tokens=90  -> overlap_words≈78
    """
    text = normalize_text(text)
    if not text:
        return []

    # Convert old token knobs -> word knobs
    target_words = approx_words_from_tokens(window_tokens)
    overlap_words = approx_words_from_tokens(overlap_tokens)

    # Practical bounds (you can tune)
    min_words = max(120, int(target_words * 0.7))
    max_words = max(target_words + 80, int(target_words * 1.4))

    units = split_paragraph_units(text)
    packed = pack_paragraph_chunks(
        units=units,
        target_words=target_words,
        min_words=min_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )

    out: List[Dict[str, Any]] = []
    for idx, (chunk_text, ustart, uend) in enumerate(packed, 1):
        out.append({
            "text": chunk_text,
            "meta": doc_meta,

            # keep legacy keys so other code doesn't break
            "article": None,
            "clause": None,
            "point": None,

            # helpful metadata for citations/debug
            "doc_type": "paragraph",
            "chunk_index": idx,
            "unit_start": ustart,
            "unit_end": uend,
            "words": word_count(chunk_text),
            "loc_path": f"Đoạn {idx}",
        })

    return out
