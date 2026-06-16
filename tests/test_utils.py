from auto_rich_cc.utils import seconds_to_ass, content_hash


def test_seconds_to_ass_zero():
    assert seconds_to_ass(0.0) == "0:00:00.00"


def test_seconds_to_ass_complex():
    assert seconds_to_ass(3661.5) == "1:01:01.50"


def test_seconds_to_ass_minutes():
    assert seconds_to_ass(90.25) == "0:01:30.25"


def test_seconds_to_ass_negative_clamps():
    assert seconds_to_ass(-1.0) == "0:00:00.00"


def test_content_hash_deterministic():
    h1 = content_hash("foo", 123, {"a": 1})
    h2 = content_hash("foo", 123, {"a": 1})
    assert h1 == h2


def test_content_hash_different():
    assert content_hash("a") != content_hash("b")


def test_content_hash_length():
    assert len(content_hash("x")) == 16
