from __future__ import annotations
from typing import List

from .backend import TranslationBackend, build_system_prompt
from ..utils import get_logger

logger = get_logger(__name__)


class AnthropicBackend(TranslationBackend):
    """Fallback translation backend using the Anthropic API."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001") -> None:
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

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
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=512,
                system=system,
                messages=[{"role": "user", "content": "\n".join(parts)}],
                temperature=temperature,
            )
            return msg.content[0].text.strip()
        except Exception as e:
            logger.error("Anthropic API call failed: %s", e)
            return text

    def translate(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        glossary_block: str = "",
        context: str = "",
        temperature: float = 0.2,
    ) -> List[str]:
        return [
            self.translate_one(t, source_lang, target_lang, glossary_block, context, temperature)
            for t in texts
        ]
