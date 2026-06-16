from auto_rich_cc.stage2_speech import split_to_cues, MIN_CUE_DURATION

_SEGMENTS = [
    {
        "start": 0.0,
        "end": 4.0,
        "text": "안녕하세요",
        "speaker": "SPEAKER_01",
        "words": [{"word": "안녕하세요", "start": 0.0, "end": 4.0}],
    },
    {
        "start": 5.0,
        "end": 6.0,
        "text": "반갑습니다",
        "speaker": "SPEAKER_02",
        "words": [{"word": "반갑습니다", "start": 5.0, "end": 6.0}],
    },
]


def test_split_basic_count():
    cues = split_to_cues(_SEGMENTS)
    assert len(cues) == 2


def test_split_preserves_text():
    cues = split_to_cues(_SEGMENTS)
    assert cues[0].source_text == "안녕하세요"
    assert cues[1].source_text == "반갑습니다"


def test_split_preserves_speaker():
    cues = split_to_cues(_SEGMENTS)
    assert cues[0].speaker == "SPEAKER_01"
    assert cues[1].speaker == "SPEAKER_02"


def test_split_min_duration():
    segs = [{"start": 0.0, "end": 0.1, "text": "짧다", "speaker": None, "words": []}]
    cues = split_to_cues(segs)
    assert len(cues) == 1
    assert cues[0].end >= cues[0].start + MIN_CUE_DURATION


def test_split_empty():
    assert split_to_cues([]) == []


def test_split_skips_empty_text():
    segs = [{"start": 0.0, "end": 1.0, "text": "   ", "speaker": None, "words": []}]
    assert split_to_cues(segs) == []


def test_split_long_segment_splits():
    """A segment > MAX_CUE_DURATION with multiple words should be split."""
    segs = [
        {
            "start": 0.0,
            "end": 15.0,
            "text": "첫 번째 두 번째 세 번째",
            "speaker": None,
            "words": [
                {"word": "첫", "start": 0.0, "end": 2.5},
                {"word": "번째", "start": 2.5, "end": 5.0},
                {"word": "두", "start": 5.0, "end": 7.5},
                {"word": "번째", "start": 7.5, "end": 10.0},
                {"word": "세", "start": 10.0, "end": 12.5},
                {"word": "번째", "start": 12.5, "end": 15.0},
            ],
        }
    ]
    cues = split_to_cues(segs)
    assert len(cues) == 2
