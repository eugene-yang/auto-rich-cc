from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Optional, Tuple

import requests

from ..utils import get_logger

logger = get_logger(__name__)

_WIKIDATA_API = "https://www.wikidata.org/w/api.php"
_CACHE: dict = {}
_cache_file: Optional[Path] = None


def set_cache_file(path: Path) -> None:
    global _CACHE, _cache_file
    _cache_file = path
    if path.exists():
        with open(path) as f:
            _CACHE = json.load(f)


def _persist_cache() -> None:
    if _cache_file:
        _cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(_cache_file, "w") as f:
            json.dump(_CACHE, f, ensure_ascii=False, indent=2)


def _search_entities(query: str, user_agent: str) -> list:
    params = {
        "action": "wbsearchentities",
        "search": query,
        "language": "ko",
        "type": "item",
        "format": "json",
        "limit": 5,
    }
    resp = requests.get(_WIKIDATA_API, params=params, headers={"User-Agent": user_agent}, timeout=10)
    resp.raise_for_status()
    return resp.json().get("search", [])


def _get_entity_en_label(qid: str, user_agent: str) -> Optional[str]:
    params = {
        "action": "wbgetentities",
        "ids": qid,
        "props": "labels|aliases",
        "languages": "en",
        "format": "json",
    }
    resp = requests.get(_WIKIDATA_API, params=params, headers={"User-Agent": user_agent}, timeout=10)
    resp.raise_for_status()
    entity = resp.json().get("entities", {}).get(qid, {})
    return entity.get("labels", {}).get("en", {}).get("value")


def lookup(
    korean_term: str,
    entity_type: str,
    user_agent: str,
    context: str = "",
) -> Tuple[Optional[str], Optional[str], float]:
    """
    Look up canonical English name for a Korean term via Wikidata.
    Returns (canonical_en, qid, confidence).
    """
    cache_key = f"{korean_term}::{entity_type}"
    if cache_key in _CACHE:
        cached = _CACHE[cache_key]
        return cached.get("label"), cached.get("qid"), cached.get("confidence", 0.0)

    try:
        time.sleep(0.1)
        results = _search_entities(korean_term, user_agent)
        if not results:
            _CACHE[cache_key] = {"label": None, "qid": None, "confidence": 0.0}
            _persist_cache()
            return None, None, 0.0

        best = results[0]
        qid = best["id"]
        desc = best.get("description", "").lower()

        confidence = 0.5
        if entity_type == "person" and any(
            w in desc for w in ["person", "human", "actor", "politician", "athlete", "singer", "director"]
        ):
            confidence = 0.85
        elif entity_type == "place" and any(
            w in desc for w in ["city", "town", "country", "district", "province", "municipality"]
        ):
            confidence = 0.85
        elif entity_type == "org" and any(
            w in desc for w in ["company", "organization", "group", "agency", "corporation"]
        ):
            confidence = 0.80

        if confidence < 0.6:
            logger.info("Wikidata: low confidence for %r (%s)", korean_term, desc)
            _CACHE[cache_key] = {"label": None, "qid": None, "confidence": 0.0}
            _persist_cache()
            return None, None, 0.0

        label = _get_entity_en_label(qid, user_agent)
        entry = {"label": label, "qid": qid, "confidence": confidence if label else 0.0}
        _CACHE[cache_key] = entry
        _persist_cache()

        if label:
            logger.info("Wikidata: %r → %r (QID=%s, conf=%.2f)", korean_term, label, qid, confidence)
        return label, qid, confidence if label else 0.0

    except Exception as e:
        logger.warning("Wikidata lookup failed for %r: %s", korean_term, e)
        return None, None, 0.0
