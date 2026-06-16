from __future__ import annotations
import re
from typing import List, Tuple

from ..utils import get_logger

logger = get_logger(__name__)

# Korean josa (particles) and common honorifics to strip when matching names
JOSA = re.compile(
    r"(이가|이는|이를|이와|이랑|이며|이든|이나|이라도|"
    r"께서|에서|에게|한테|으로|부터|까지|마다|"
    r"이|가|은|는|을|를|의|에|로|씩|"
    r"씨|님)$"
)


def strip_particles(word: str) -> str:
    """Iteratively strip trailing josa/honorifics from a Korean word."""
    prev = None
    while prev != word:
        prev = word
        word = JOSA.sub("", word)
    return word


def normalize_korean(text: str) -> str:
    return " ".join(text.split())


def extract_entities_gliner(texts: List[str]) -> List[Tuple[str, str]]:
    """
    Run GLiNER multilingual NER on Korean texts.
    Returns list of (surface_form, entity_type).
    """
    try:
        from gliner import GLiNER

        model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
        labels = ["person", "place", "organization", "event", "product"]
        type_map = {
            "person": "person",
            "place": "place",
            "location": "place",
            "organization": "org",
            "org": "org",
            "event": "term",
            "product": "term",
        }
        entities: List[Tuple[str, str]] = []
        for text in texts:
            if not text.strip():
                continue
            preds = model.predict_entities(text, labels, threshold=0.4)
            for p in preds:
                etype = type_map.get(p["label"].lower(), "term")
                stripped = strip_particles(p["text"])
                if stripped:
                    entities.append((stripped, etype))
        return entities
    except ImportError:
        logger.warning("GLiNER not available; returning empty NER results")
        return []
    except Exception as e:
        logger.error("GLiNER NER failed: %s", e)
        return []


def cluster_variants(raw_entities: List[Tuple[str, str]]) -> List[Tuple[str, str, List[str]]]:
    """
    Cluster surface variants by stripping particles and grouping identical canonical forms.
    Returns list of (canonical_source, entity_type, [variants]).
    """
    clusters: dict[str, dict] = {}
    for surface, etype in raw_entities:
        canonical = strip_particles(surface)
        if not canonical:
            continue
        if canonical not in clusters:
            clusters[canonical] = {"type": etype, "variants": set()}
        clusters[canonical]["variants"].add(surface)
    return [(k, v["type"], sorted(v["variants"])) for k, v in clusters.items()]
