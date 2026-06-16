from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import Config


class TranslationBackend(ABC):
    @abstractmethod
    def translate(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        glossary_block: str = "",
        context: str = "",
        temperature: float = 0.2,
    ) -> List[str]: ...

    @abstractmethod
    def translate_one(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        glossary_block: str = "",
        context: str = "",
        temperature: float = 0.2,
    ) -> str: ...


def build_system_prompt(source_lang: str, target_lang: str, glossary_block: str) -> str:
    lang_names = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese"}
    src = lang_names.get(source_lang, source_lang)
    tgt = lang_names.get(target_lang, target_lang)
    parts = [
        f"You are a professional subtitle translator from {src} to {tgt}.",
        "Translate accurately and naturally for subtitles.",
        "Preserve register (formal/informal), tone, and intent.",
        "Output ONLY the translated text, no explanations.",
        "Keep timing-sensitive content concise.",
    ]
    if glossary_block:
        parts.append(glossary_block)
        parts.append("Enforce the glossary exactly — do NOT deviate from listed translations.")
    return "\n".join(parts)


def get_backend(cfg: "Config") -> TranslationBackend:
    if cfg.translation_backend == "api":
        from .api_backend import AnthropicBackend
        return AnthropicBackend()
    from .local_backend import LocalBackend
    return LocalBackend(
        model=cfg.translation_model,
        server=cfg.translation_server,
        server_url=cfg.translation_server_url,
    )
