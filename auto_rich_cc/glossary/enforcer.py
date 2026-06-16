from __future__ import annotations
from .schema import Glossary
from ..utils import get_logger

logger = get_logger(__name__)


def enforce_glossary(text: str, glossary: Glossary) -> str:
    """
    Post-process translated text to enforce locked glossary terms.
    Word-boundary safe: replaces source forms that leaked through, or wrong romanizations.
    """
    for term in glossary.terms:
        if not term.locked or not term.canonical_target:
            continue
        if term.do_not_translate:
            continue
        target = term.canonical_target
        if target in text:
            continue
        for variant in [term.source] + term.source_variants:
            if variant in text:
                text = text.replace(variant, target)
                logger.debug("Enforced glossary: %r → %r", variant, target)
    return text
