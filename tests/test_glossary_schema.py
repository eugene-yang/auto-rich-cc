import pytest
from pathlib import Path
from auto_rich_cc.glossary.schema import (
    Glossary, GlossaryTerm, load_glossary, save_glossary, init_glossary,
)


def test_roundtrip(tmp_path):
    g = Glossary(show_id="test_show")
    t = GlossaryTerm(
        id="term_0001",
        source="서울",
        canonical_target="Seoul",
        type="place",
        resolution_source="wikidata",
        locked=True,
    )
    g.terms.append(t)
    p = tmp_path / "glossary.json"
    save_glossary(g, p)
    g2 = load_glossary(p)
    assert g2.show_id == "test_show"
    assert len(g2.terms) == 1
    assert g2.terms[0].canonical_target == "Seoul"
    assert g2.terms[0].locked is True


def test_find_by_source():
    g = Glossary(show_id="s")
    t = GlossaryTerm(
        id="t1",
        source="김철수",
        source_variants=["김철수가", "김철수를"],
        canonical_target="Kim Cheolsu",
    )
    g.terms.append(t)
    assert g.find_by_source("김철수") is not None
    assert g.find_by_source("김철수가") is not None
    assert g.find_by_source("박영희") is None


def test_to_prompt_block_contains_terms():
    g = Glossary(show_id="s")
    g.terms.append(GlossaryTerm(id="t1", source="서울", canonical_target="Seoul"))
    block = g.to_prompt_block()
    assert "서울" in block
    assert "Seoul" in block
    assert "GLOSSARY" in block


def test_to_prompt_block_empty():
    g = Glossary(show_id="s")
    assert g.to_prompt_block() == ""


def test_init_glossary_creates_file(tmp_path):
    p = tmp_path / "shows" / "myshow" / "glossary.json"
    g = init_glossary("myshow", p)
    assert p.exists()
    assert g.show_id == "myshow"
    assert g.terms == []


def test_add_or_update_new(tmp_path):
    g = Glossary(show_id="s")
    t = GlossaryTerm(id="t1", source="foo", canonical_target="bar")
    g.add_or_update(t)
    assert len(g.terms) == 1


def test_add_or_update_existing():
    g = Glossary(show_id="s")
    t = GlossaryTerm(id="t1", source="foo", canonical_target="bar")
    g.add_or_update(t)
    t2 = GlossaryTerm(id="t1", source="foo", canonical_target="baz")
    g.add_or_update(t2)
    assert len(g.terms) == 1
    assert g.terms[0].canonical_target == "baz"


def test_load_glossary_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_glossary(tmp_path / "nonexistent.json")
