"""Small client for a local Ollama server."""
import json
import re

import requests

from backend.config import OLLAMA_MODEL, OLLAMA_URL


class LLMError(RuntimeError):
    pass


def chat(prompt: str, system: str = "", json_mode: bool = False, temperature: float = 0.2) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=180)
        r.raise_for_status()
    except requests.RequestException as e:
        raise LLMError(f"Ollama not reachable at {OLLAMA_URL} ({e}). Is `ollama serve` running?")
    return r.json()["message"]["content"]


def parse_json(text: str):
    """Models sometimes wrap JSON in ``` fences or add a sentence before it."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if not m:
            raise LLMError("Model did not return valid JSON")
        return json.loads(m.group(1))


def is_up() -> bool:
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False
