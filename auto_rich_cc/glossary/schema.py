from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional


@dataclass
class GlossaryTerm:
    id: str
    source: str
    source_variants: List[str] = field(default_factory=list)
    type: str = "term"                  # person | place | org | term
    canonical_target: str = ""
    wikidata_qid: Optional[str] = None
    resolution_source: str = "llm"     # wikidata | llm | human
    do_not_translate: bool = False
    notes: str = ""
    locked: bool = False


@dataclass
class Glossary:
    show_id: str
    source_lang: str = "ko"
    target_lang: str = "en"
    terms: List[GlossaryTerm] = field(default_factory=list)

    def find_by_source(self, source: str) -> Optional[GlossaryTerm]:
        for t in self.terms:
            if t.source == source or source in t.source_variants:
                return t
        return None

    def add_or_update(self, term: GlossaryTerm) -> None:
        existing = next(
            (t for t in self.terms if t.id == term.id or t.source == term.source),
            None,
        )
        if existing:
            for k, v in asdict(term).items():
                setattr(existing, k, v)
        else:
            self.terms.append(term)

    def to_prompt_block(self) -> str:
        if not self.terms:
            return ""
        lines = ["=== TRANSLATION GLOSSARY (enforce exactly) ==="]
        for t in self.terms:
            if t.do_not_translate:
                lines.append(f"  {t.source} → (keep as-is: {t.source})")
            else:
                lines.append(f"  {t.source} → {t.canonical_target}")
        lines.append("=== END GLOSSARY ===")
        return "\n".join(lines)


def load_glossary(path: Path) -> Glossary:
    if not path.exists():
        raise FileNotFoundError(f"Glossary not found: {path}")
    with open(path) as f:
        data = json.load(f)
    terms = [GlossaryTerm(**t) for t in data.get("terms", [])]
    return Glossary(
        show_id=data["show_id"],
        source_lang=data.get("source_lang", "ko"),
        target_lang=data.get("target_lang", "en"),
        terms=terms,
    )


def save_glossary(glossary: Glossary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "show_id": glossary.show_id,
        "source_lang": glossary.source_lang,
        "target_lang": glossary.target_lang,
        "terms": [asdict(t) for t in glossary.terms],
    }
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def init_glossary(show_id: str, path: Path) -> Glossary:
    g = Glossary(show_id=show_id)
    save_glossary(g, path)
    return g
