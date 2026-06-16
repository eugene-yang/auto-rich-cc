from __future__ import annotations
from pathlib import Path
from typing import List

from .config import Config
from .glossary.schema import Glossary, GlossaryTerm, load_glossary, save_glossary, init_glossary
from .glossary.ner import extract_entities_gliner, cluster_variants
from .glossary import wikidata as wd
from .translation.backend import get_backend
from .utils import get_logger, cache_path, load_cache, content_hash

logger = get_logger(__name__)

_TERM_ID_FMT = "term_{:04d}"


def _next_id(glossary: Glossary) -> str:
    return _TERM_ID_FMT.format(len(glossary.terms) + 1)


def build_glossary(
    texts: List[str],
    show_id: str,
    cfg: Config,
    cache_dir: str,
) -> Glossary:
    """
    Full glossary bootstrap:
      1. NER on texts
      2. Cluster variants
      3. Wikidata lookup (if enabled)
      4. LLM fallback for unresolved
      5. Persist
    """
    glossary_path = cfg.resolve_glossary_path(show_id)

    if glossary_path.exists():
        glossary = load_glossary(glossary_path)
        logger.info("Loaded existing glossary (%d terms)", len(glossary.terms))
    else:
        glossary = init_glossary(show_id, glossary_path)
        logger.info("Initialized new glossary for show %r", show_id)

    logger.info("Running NER on %d text segments", len(texts))
    raw_entities = extract_entities_gliner(texts)
    clusters = cluster_variants(raw_entities)
    logger.info("Found %d entity clusters", len(clusters))

    if cfg.use_wikidata:
        wd_cache_path = Path(cache_dir) / "wikidata_cache.json"
        wd.set_cache_file(wd_cache_path)

    backend = get_backend(cfg)
    new_terms = 0

    for canonical_ko, etype, variants in clusters:
        if glossary.find_by_source(canonical_ko):
            continue

        en_label = None
        qid = None
        resolution_source = "llm"

        if cfg.use_wikidata:
            en_label, qid, conf = wd.lookup(canonical_ko, etype, cfg.wikidata_user_agent)
            if en_label and conf >= 0.6:
                resolution_source = "wikidata"
            else:
                en_label = None

        if not en_label:
            en_label = backend.translate_one(
                canonical_ko,
                "ko",
                "en",
                context=f"Entity type: {etype}. Give ONLY the standard English name.",
            )
            resolution_source = "llm"

        term = GlossaryTerm(
            id=_next_id(glossary),
            source=canonical_ko,
            source_variants=variants,
            type=etype,
            canonical_target=en_label or canonical_ko,
            wikidata_qid=qid,
            resolution_source=resolution_source,
            locked=resolution_source == "wikidata",
        )
        glossary.add_or_update(term)
        new_terms += 1

    if new_terms:
        save_glossary(glossary, glossary_path)
        logger.info("Added %d new terms to glossary → %s", new_terms, glossary_path)

    return glossary


def run_stage1(
    transcript_texts: List[str],
    show_id: str,
    cfg: Config,
    cache_dir: str,
) -> Glossary:
    return build_glossary(transcript_texts, show_id, cfg, cache_dir)
