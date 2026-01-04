from __future__ import annotations
import requests

def chat_complete_openai(messages, base_url, api_key, model, temperature=0.2) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {"model": model, "messages": messages, "temperature": temperature}
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI-compatible HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()

def chat_complete_ollama(messages, base_url, model, temperature=0.2) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = base + "/api/chat"

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    resp = requests.post(url, json=payload, timeout=90)
    if resp.status_code >= 400:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    return data["message"]["content"].strip()

# ---------- Backward-compatible wrapper ----------
def chat_complete(messages, base_url, api_key, model, temperature=0.2, api_style: str = "openai") -> str:
    """
    Wrapper để code cũ vẫn chạy.
    - api_style='openai' => gọi /v1/chat/completions
    - api_style='ollama' => gọi /api/chat
    """
    api_style = (api_style or "openai").lower()
    if api_style == "ollama":
        return chat_complete_ollama(messages, base_url=base_url, model=model, temperature=temperature)
    return chat_complete_openai(messages, base_url=base_url, api_key=api_key, model=model, temperature=temperature)
