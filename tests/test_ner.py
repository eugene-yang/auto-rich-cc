from auto_rich_cc.glossary.ner import strip_particles, normalize_korean, cluster_variants


def test_strip_josa_i():
    assert strip_particles("존이") == "존"


def test_strip_josa_neun():
    assert strip_particles("김철수는") == "김철수"


def test_strip_place_suffix():
    assert strip_particles("서울에서") == "서울"


def test_strip_no_josa():
    assert strip_particles("사랑") == "사랑"


def test_strip_honorific_nim():
    assert strip_particles("선생님") == "선생"


def test_normalize_korean():
    assert normalize_korean("  안녕  세계  ") == "안녕 세계"


def test_cluster_variants_groups():
    # Two surface forms that strip to the same canonical
    entities = [
        ("김철수는", "person"),
        ("김철수가", "person"),
    ]
    clusters = cluster_variants(entities)
    # Both strip to 김철수
    assert any(c[0] == "김철수" for c in clusters)


def test_cluster_variants_empty():
    assert cluster_variants([]) == []
