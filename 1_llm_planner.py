from __future__ import annotations
import json
import re
from typing import Optional, List
from llm import chat_complete_openai, chat_complete_ollama

PLANNER_SYSTEM = (
    "Bạn là công cụ tạo keyword truy vấn cho web search.\n"
    "Nhiệm vụ: từ câu hỏi đầu vào, tạo ĐÚNG 2 query dạng keyword.\n"
    "- Query 1: ngắn gọn, chính xác (6-18 từ)\n"
    "- Query 2: mở rộng / biến thể (đồng nghĩa, cụm từ liên quan, hoặc bản tiếng Anh nếu hợp lý) (6-18 từ)\n"
    "KHÔNG giải thích. KHÔNG viết lại nguyên câu.\n"
    "Chỉ trả JSON thuần: {\"queries\": [\"...\", \"...\"]}"
)

_VI_HINT_RE = re.compile(r"[À-ỹđĐ]")

def strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def try_parse_json_obj(text: str) -> Optional[dict]:
    text = strip_code_fences(text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None

def _clamp_words(q: str, min_w: int = 6, max_w: int = 18) -> str:
    q = re.sub(r"\s+", " ", (q or "").strip())
    if not q:
        return ""
    words = q.split(" ")
    if len(words) > max_w:
        words = words[:max_w]
    # nếu quá ngắn thì giữ nguyên (đừng tự bịa thêm)
    return " ".join(words).strip()

def _fallback_second_query(q1: str, original_question: str) -> str:
    # tạo query2 “mở rộng” rất nhẹ để tránh bịa:
    # - nếu tiếng Việt: thêm "tổng quan"
    # - nếu tiếng Anh: thêm "overview"
    base = _clamp_words(q1, 6, 18)
    if not base:
        base = _clamp_words(original_question, 6, 18)
    if not base:
        return ""

    is_vi = bool(_VI_HINT_RE.search(original_question or "")) or bool(_VI_HINT_RE.search(base))
    suffix = "tổng quan" if is_vi else "overview"
    q2 = base
    if suffix.lower() not in base.lower():
        q2 = f"{base} {suffix}"
    return _clamp_words(q2, 6, 18)

def plan_queries_llm(question: str, base_url: str, api_key: str, model: str, api_style: str = "auto") -> List[str]:
    question = (question or "").strip()
    if not question:
        return []

    user = (
        f"Câu hỏi: {question}\n"
        "Yêu cầu: tạo đúng 2 query dạng keyword (6-18 từ mỗi query).\n"
        "Query 1: chính xác. Query 2: mở rộng/biến thể.\n"
        "Trả về JSON."
    )
    messages = [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}]

    if api_style == "ollama":
        raw = chat_complete_ollama(messages, base_url=base_url, model=model, temperature=0.0)
    else:
        raw = chat_complete_openai(messages, base_url=base_url, api_key=api_key, model=model, temperature=0.0)

    obj = try_parse_json_obj(raw) or {}
    qs = obj.get("queries") or []
    out = [_clamp_words(q) for q in qs if isinstance(q, str) and q.strip()]
    out = [q for q in out if q]

    # đảm bảo đúng 2 query
    if len(out) == 0:
        q1 = _clamp_words(question)
        q2 = _fallback_second_query(q1, question)
        return [q1, q2] if q2 else [q1, q1]

    if len(out) == 1:
        q1 = out[0]
        q2 = _fallback_second_query(q1, question)
        return [q1, q2] if q2 else [q1, q1]

    return out[:2]
