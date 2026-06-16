from __future__ import annotations
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from .config import Config
from .utils import get_logger, content_hash, cache_path, load_cache, save_cache

logger = get_logger(__name__)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    scale_factor_onset: float
    scale_factor_ocr: float


def probe_video(video_path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def get_video_info(video_path: str, cfg: Config) -> VideoInfo:
    info = probe_video(video_path)
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    width = int(vstream["width"])
    height = int(vstream["height"])
    fps_parts = vstream["r_frame_rate"].split("/")
    fps = float(fps_parts[0]) / float(fps_parts[1])
    duration = float(info["format"]["duration"])
    scale_onset = width / cfg.onset_width
    scale_ocr = width / cfg.ocr_width
    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        scale_factor_onset=scale_onset,
        scale_factor_ocr=scale_ocr,
    )


def demux_audio(video_path: str, out_wav: Path) -> None:
    """Extract audio as 16 kHz mono WAV for ASR."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists():
        logger.info("Audio already extracted: %s", out_wav)
        return
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", "16000", "-vn",
        str(out_wav),
    ]
    logger.info("Extracting audio → %s", out_wav)
    subprocess.run(cmd, check=True, capture_output=True)


def extract_frames(
    video_path: str,
    frames_dir: Path,
    target_width: int,
    sample_fps: float,
    video_info: VideoInfo,
) -> List[Tuple[float, Path]]:
    """
    Extract frames at sample_fps, scaled to target_width.
    Returns list of (timestamp_seconds, frame_path).
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%08d.jpg")
    scale_h = int(video_info.height * (target_width / video_info.width))
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={target_width}:{scale_h}",
        "-q:v", "2",
        pattern,
    ]
    logger.info("Extracting frames at %s fps, width=%s → %s", sample_fps, target_width, frames_dir)
    subprocess.run(cmd, check=True, capture_output=True)

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    interval = 1.0 / sample_fps
    return [(i * interval, fp) for i, fp in enumerate(frame_files)]


def detect_scene_cuts(video_path: str, threshold: float = 30.0) -> List[float]:
    """Detect scene cuts via PySceneDetect. Returns cut timestamps in seconds."""
    try:
        from scenedetect import VideoManager, SceneManager
        from scenedetect.detectors import ContentDetector

        vm = VideoManager([video_path])
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=threshold))
        vm.set_downscale_factor()
        vm.start()
        sm.detect_scenes(frame_source=vm)
        scenes = sm.get_scene_list()
        vm.release()
        cuts = [s[0].get_seconds() for s in scenes[1:]]
        logger.info("Detected %d scene cuts", len(cuts))
        return cuts
    except Exception as e:
        logger.warning("Scene detection failed (%s); returning empty list", e)
        return []


def run_stage0(
    video_path: str,
    cfg: Config,
    work_dir: Path,
    cache_dir: str,
) -> dict:
    key = content_hash(video_path, cfg.sample_fps, cfg.onset_width, cfg.ocr_width)
    cp = cache_path(cache_dir, "stage0", key)
    cached = load_cache(cp)
    if cached:
        logger.info("Stage 0: cache hit (%s)", key)
        return cached

    video_info = get_video_info(video_path, cfg)
    logger.info(
        "Video: %dx%d @ %.2f fps, %.1f s",
        video_info.width, video_info.height, video_info.fps, video_info.duration,
    )

    audio_wav = work_dir / "audio.wav"
    demux_audio(video_path, audio_wav)

    onset_frames_dir = work_dir / "frames_onset"
    extract_frames(
        video_path, onset_frames_dir,
        target_width=cfg.onset_width,
        sample_fps=cfg.sample_fps,
        video_info=video_info,
    )

    scene_cuts = detect_scene_cuts(video_path)

    result = {
        "video_info": {
            "path": video_info.path,
            "width": video_info.width,
            "height": video_info.height,
            "fps": video_info.fps,
            "duration": video_info.duration,
            "scale_factor_onset": video_info.scale_factor_onset,
            "scale_factor_ocr": video_info.scale_factor_ocr,
        },
        "audio_wav": str(audio_wav),
        "onset_frames_dir": str(onset_frames_dir),
        "scene_cuts": scene_cuts,
    }
    save_cache(cp, result)
    return result
