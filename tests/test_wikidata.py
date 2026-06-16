from unittest.mock import patch, MagicMock
import auto_rich_cc.glossary.wikidata as wd


def setup_function():
    wd._CACHE.clear()
    wd._cache_file = None


def test_lookup_from_cache():
    wd._CACHE["서울::place"] = {"label": "Seoul", "qid": "Q884", "confidence": 0.85}
    label, qid, conf = wd.lookup("서울", "place", "test-agent")
    assert label == "Seoul"
    assert qid == "Q884"
    assert conf == 0.85


def test_lookup_no_results():
    with patch("requests.get") as mock_get:
        resp = MagicMock()
        resp.json.return_value = {"search": []}
        resp.raise_for_status = MagicMock()
        mock_get.return_value = resp
        label, qid, conf = wd.lookup("가나다", "term", "test-agent")
    assert label is None
    assert conf == 0.0


def test_lookup_low_confidence_entity():
    wd._CACHE.clear()
    with patch("requests.get") as mock_get:
        resp = MagicMock()
        resp.json.return_value = {
            "search": [{"id": "Q999", "description": "fictional character"}]
        }
        resp.raise_for_status = MagicMock()
        mock_get.return_value = resp
        # person type but "fictional character" desc won't match boosted keywords
        label, qid, conf = wd.lookup("홍길동", "person", "test-agent")
    assert conf < 0.6 or label is None


def test_lookup_request_exception():
    wd._CACHE.clear()
    with patch("requests.get", side_effect=Exception("network error")):
        label, qid, conf = wd.lookup("테스트", "place", "test-agent")
    assert label is None
    assert conf == 0.0
