from unittest.mock import patch
from auto_rich_cc.stage0_ingest import get_video_info
from auto_rich_cc.config import Config

_FAKE_PROBE = {
    "streams": [
        {
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "30/1",
        }
    ],
    "format": {"duration": "3600.0"},
}


def test_get_video_info_dimensions():
    cfg = Config(onset_width=640, ocr_width=1280)
    with patch("auto_rich_cc.stage0_ingest.probe_video", return_value=_FAKE_PROBE):
        info = get_video_info("fake.mp4", cfg)
    assert info.width == 1920
    assert info.height == 1080


def test_get_video_info_fps():
    cfg = Config(onset_width=640, ocr_width=1280)
    with patch("auto_rich_cc.stage0_ingest.probe_video", return_value=_FAKE_PROBE):
        info = get_video_info("fake.mp4", cfg)
    assert info.fps == 30.0


def test_get_video_info_duration():
    cfg = Config(onset_width=640, ocr_width=1280)
    with patch("auto_rich_cc.stage0_ingest.probe_video", return_value=_FAKE_PROBE):
        info = get_video_info("fake.mp4", cfg)
    assert info.duration == 3600.0


def test_get_video_info_scale_factors():
    cfg = Config(onset_width=640, ocr_width=1280)
    with patch("auto_rich_cc.stage0_ingest.probe_video", return_value=_FAKE_PROBE):
        info = get_video_info("fake.mp4", cfg)
    assert abs(info.scale_factor_onset - 3.0) < 0.01   # 1920 / 640
    assert abs(info.scale_factor_ocr - 1.5) < 0.01     # 1920 / 1280
