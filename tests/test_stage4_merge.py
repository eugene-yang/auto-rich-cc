from pathlib import Path
from auto_rich_cc.stage2_speech import SpeechSegment
from auto_rich_cc.stage3_overlay import OverlayEvent
from auto_rich_cc.stage4_merge import merge_and_write
from auto_rich_cc.utils import seconds_to_ass


def test_seconds_to_ass():
    assert seconds_to_ass(3661.5) == "1:01:01.50"


def test_merge_creates_file(tmp_path):
    speech = [
        SpeechSegment(
            id="seg_00001", start=1.0, end=3.0,
            speaker="SPEAKER_01", source_text="안녕", target_text="Hello",
        )
    ]
    overlay = [
        OverlayEvent(
            id="ov_0001", t_start=5.0, t_end=8.0,
            source_text="제1화", target_text="Episode 1",
            bbox_full={"x": 760, "y": 880, "w": 400, "h": 60},
            anchor="center",
            style={"font_px": 54, "fill": "FFFFFF", "outline": "000000", "confidence": 0.94},
        )
    ]
    out = tmp_path / "test.ass"
    merge_and_write(speech, overlay, out, play_res_x=1920, play_res_y=1080)
    assert out.exists()


def test_merge_contains_playres(tmp_path):
    out = tmp_path / "test.ass"
    merge_and_write([], [], out, play_res_x=1920, play_res_y=1080)
    content = out.read_text(encoding="utf-8-sig")
    assert "PlayResX: 1920" in content
    assert "PlayResY: 1080" in content


def test_merge_contains_translated_text(tmp_path):
    speech = [
        SpeechSegment(
            id="seg_00001", start=1.0, end=3.0,
            speaker=None, source_text="안녕", target_text="Hello",
        )
    ]
    out = tmp_path / "test.ass"
    merge_and_write(speech, [], out, play_res_x=1920, play_res_y=1080)
    content = out.read_text(encoding="utf-8-sig")
    assert "Hello" in content


def test_merge_overlay_pos(tmp_path):
    overlay = [
        OverlayEvent(
            id="ov_0001", t_start=5.0, t_end=8.0,
            source_text="제1화", target_text="Episode 1",
            bbox_full={"x": 760, "y": 880, "w": 400, "h": 60},
            anchor="center",
            style={"font_px": 54, "fill": "FFFFFF", "outline": "000000", "confidence": 0.94},
        )
    ]
    out = tmp_path / "test.ass"
    merge_and_write([], overlay, out, play_res_x=1920, play_res_y=1080)
    content = out.read_text(encoding="utf-8-sig")
    # center of bbox: x=760+200=960, y=880+30=910
    assert r"\pos(960,910)" in content
    assert "Episode 1" in content


def test_merge_skips_empty_target(tmp_path):
    speech = [
        SpeechSegment(id="s1", start=0.0, end=1.0, speaker=None, source_text="foo", target_text=""),
        SpeechSegment(id="s2", start=1.0, end=2.0, speaker=None, source_text="bar", target_text="Hello"),
    ]
    out = tmp_path / "test.ass"
    merge_and_write(speech, [], out, play_res_x=1920, play_res_y=1080)
    content = out.read_text(encoding="utf-8-sig")
    assert "Hello" in content
    # Empty target_text should not appear as a Dialogue line with empty text
    lines = [l for l in content.split("\n") if l.startswith("Dialogue:")]
    assert len(lines) == 1
