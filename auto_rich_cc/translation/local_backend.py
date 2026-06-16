from __future__ import annotations
import re
from typing import List

import httpx

from .backend import TranslationBackend, build_system_prompt
from ..utils import get_logger

logger = get_logger(__name__)


class LocalBackend(TranslationBackend):
    """
    Calls a local LLM server (vLLM / Ollama / llama.cpp) via OpenAI-compatible
    /v1/chat/completions endpoint.
    """

    def __init__(self, model: str, server: str, server_url: str) -> None:
        self.model = model
        self.server = server
        self.server_url = server_url.rstrip("/")

    def _call(self, system: str, user: str, temperature: float) -> str:
        url = f"{self.server_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": 512,
        }
        try:
            resp = httpx.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error("Local LLM call failed: %s", e)
            return user

    def translate_one(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        glossary_block: str = "",
        context: str = "",
        temperature: float = 0.2,
    ) -> str:
        system = build_system_prompt(source_lang, target_lang, glossary_block)
        parts = []
        if context:
            parts.append(f"[Previous context]\n{context}\n")
        parts.append(f"Translate this {source_lang} text to {target_lang}:\n{text}")
        return self._call(system, "\n".join(parts), temperature)

    def translate(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        glossary_block: str = "",
        context: str = "",
        temperature: float = 0.2,
    ) -> List[str]:
        if not texts:
            return []
        if len(texts) == 1:
            return [self.translate_one(texts[0], source_lang, target_lang, glossary_block, context, temperature)]

        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
        system = build_system_prompt(source_lang, target_lang, glossary_block)
        user = (
            f"Translate each numbered item from {source_lang} to {target_lang}. "
            f"Return ONLY numbered lines in the same format.\n\n{numbered}"
        )
        raw = self._call(system, user, temperature)
        lines = [l.strip() for l in raw.strip().split("\n") if l.strip()]
        results = []
        for line in lines:
            m = re.match(r"^\d+\.\s+", line)
            results.append(line[m.end():] if m else line)
        while len(results) < len(texts):
            results.append(texts[len(results)])
        return results[: len(texts)]
