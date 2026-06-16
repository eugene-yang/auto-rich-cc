from __future__ import annotations
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .config import Config
from .glossary.schema import Glossary
from .glossary.enforcer import enforce_glossary
from .translation.backend import get_backend
from .utils import get_logger, content_hash, cache_path, load_cache, save_cache

logger = get_logger(__name__)


@dataclass
class OverlayEvent:
    id: str
    t_start: float
    t_end: float
    source_text: str
    target_text: str = ""
    bbox_full: Optional[dict] = None    # x, y, w, h in full resolution
    anchor: str = "center"
    style: dict = field(default_factory=dict)


def compute_textness_edge(frame_gray: np.ndarray) -> float:
    import cv2
    edges = cv2.Canny(frame_gray, 50, 150)
    return float(edges.mean())


def compute_textness_mser(frame_gray: np.ndarray) -> float:
    import cv2
    mser = cv2.MSER_create()
    regions, _ = mser.detectRegions(frame_gray)
    return float(len(regions))


def detect_text_onsets(
    frames: List[Tuple[float, Path]],
    scene_cuts: List[float],
    onset_signal: str,
    roi_fractions: Optional[List[Tuple[float, float, float, float]]] = None,
    baseline_window: int = 10,
    threshold_multiplier: float = 1.5,
    stability_frames: int = 2,
) -> List[float]:
    """
    Flag frames where overlay text appears (rising edge of textness score).
    Returns onset timestamps.
    """
    import cv2

    if roi_fractions is None:
        roi_fractions = [
            (0.0, 0.7, 1.0, 1.0),   # lower third
            (0.0, 0.0, 1.0, 0.15),  # top band
            (0.2, 0.3, 0.8, 0.7),   # center
        ]

    score_fn = compute_textness_mser if onset_signal == "mser" else compute_textness_edge

    timestamps = []
    scores = []

    for t, fp in frames:
        if not fp.exists():
            continue
        img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        roi_scores = []
        for x0f, y0f, x1f, y1f in roi_fractions:
            roi = img[int(y0f * h):int(y1f * h), int(x0f * w):int(x1f * w)]
            if roi.size > 0:
                roi_scores.append(score_fn(roi))
        score = max(roi_scores) if roi_scores else 0.0
        timestamps.append(t)
        scores.append(score)

    if not scores:
        return sorted(set(scene_cuts))

    scores_arr = np.array(scores)
    onsets = list(scene_cuts)

    for i in range(baseline_window, len(scores)):
        baseline = float(np.median(scores_arr[i - baseline_window : i]))
        threshold = baseline * threshold_multiplier + 1.0
        if scores[i] > threshold and scores[i - 1] <= threshold:
            if i + stability_frames < len(scores) and all(
                scores[j] > threshold for j in range(i, i + stability_frames)
            ):
                onsets.append(timestamps[i])

    return sorted(set(onsets))


def run_paddleocr(frame_path: Path, lang: str = "korean") -> List[dict]:
    """Run PaddleOCR on a frame. Returns list of detections."""
    try:
        from paddleocr import PaddleOCR

        ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        result = ocr.ocr(str(frame_path), cls=True)
        detections = []
        if not result or not result[0]:
            return detections
        for line in result[0]:
            if not line:
                continue
            quad, (text, confidence) = line[0], line[1]
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            detections.append({
                "text": text,
                "confidence": float(confidence),
                "bbox": {
                    "x": int(min(xs)),
                    "y": int(min(ys)),
                    "w": int(max(xs) - min(xs)),
                    "h": int(max(ys) - min(ys)),
                },
            })
        return detections
    except Exception as e:
        logger.error("PaddleOCR failed on %s: %s", frame_path, e)
        return []


def get_ocr_frame(video_path: str, timestamp: float, ocr_width: int, work_dir: Path) -> Path:
    """Extract a single frame at timestamp scaled to ocr_width for OCR."""
    frame_path = work_dir / f"ocr_{timestamp:.3f}.jpg"
    if frame_path.exists():
        return frame_path
    cmd = [
        "ffmpeg", "-y", "-ss", str(timestamp), "-i", video_path,
        "-vf", f"scale={ocr_width}:-1",
        "-vframes", "1", "-q:v", "2", str(frame_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return frame_path


def iou(a: dict, b: dict) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def text_similarity(a: str, b: str) -> float:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.normalized_similarity(a, b)
    except ImportError:
        return 1.0 if a == b else 0.0


def temporal_group(
    frame_detections: List[Tuple[float, List[dict]]],
    iou_threshold: float = 0.4,
    text_sim_threshold: float = 0.7,
    min_confidence: float = 0.5,
    min_duration: float = 0.3,
) -> List[dict]:
    """
    Group per-frame detections into temporal events with lifespan.
    """
    active_tracks: List[dict] = []
    finished_tracks: List[dict] = []

    for t, dets in frame_detections:
        matched_det_ids: set = set()
        newly_finished = []

        for track in active_tracks:
            best_match_idx = None
            best_score = 0.0
            for i, det in enumerate(dets):
                if i in matched_det_ids:
                    continue
                i_score = iou(track["bbox"], det["bbox"])
                t_score = text_similarity(track["text"], det["text"])
                score = 0.5 * i_score + 0.5 * t_score
                if score > best_score and i_score > 0.2 and t_score > 0.3:
                    best_score = score
                    best_match_idx = i
            if best_match_idx is not None:
                matched_det_ids.add(best_match_idx)
                det = dets[best_match_idx]
                track["t_end"] = t
                track["frames"].append({
                    "t": t, "bbox": det["bbox"],
                    "text": det["text"], "conf": det["confidence"],
                })
            else:
                newly_finished.append(track)

        for tr in newly_finished:
            active_tracks.remove(tr)
        finished_tracks.extend(newly_finished)

        for i, det in enumerate(dets):
            if i not in matched_det_ids and det["confidence"] >= min_confidence:
                active_tracks.append({
                    "t_start": t,
                    "t_end": t,
                    "text": det["text"],
                    "bbox": det["bbox"],
                    "frames": [{"t": t, "bbox": det["bbox"], "text": det["text"], "conf": det["confidence"]}],
                })

    finished_tracks.extend(active_tracks)

    events = []
    for track in finished_tracks:
        duration = track["t_end"] - track["t_start"]
        if duration < min_duration:
            continue
        xs = [f["bbox"]["x"] for f in track["frames"]]
        ys = [f["bbox"]["y"] for f in track["frames"]]
        ws = [f["bbox"]["w"] for f in track["frames"]]
        hs = [f["bbox"]["h"] for f in track["frames"]]
        bbox = {
            "x": int(np.median(xs)),
            "y": int(np.median(ys)),
            "w": int(np.median(ws)),
            "h": int(np.median(hs)),
        }
        best = max(track["frames"], key=lambda f: f["conf"])
        events.append({
            "t_start": track["t_start"],
            "t_end": track["t_end"],
            "text": best["text"],
            "confidence": best["conf"],
            "bbox": bbox,
        })

    return events


def scale_bbox_to_full(bbox: dict, scale_factor: float) -> dict:
    return {
        "x": int(bbox["x"] * scale_factor),
        "y": int(bbox["y"] * scale_factor),
        "w": int(bbox["w"] * scale_factor),
        "h": int(bbox["h"] * scale_factor),
    }


def translate_overlay_events(events: List[dict], glossary: Glossary, cfg: Config) -> List[dict]:
    backend = get_backend(cfg)
    glossary_block = glossary.to_prompt_block()
    texts = [e["text"] for e in events]
    if not texts:
        return events
    translations = backend.translate(
        texts,
        source_lang=cfg.source_lang,
        target_lang=cfg.target_lang,
        glossary_block=glossary_block,
        temperature=0.2,
    )
    for event, trans in zip(events, translations):
        event["target_text"] = enforce_glossary(trans, glossary)
    return events


def run_stage3(
    video_path: str,
    onset_frames: List[Tuple[float, Path]],
    scene_cuts: List[float],
    video_info: dict,
    glossary: Glossary,
    cfg: Config,
    work_dir: Path,
    cache_dir: str,
) -> List[OverlayEvent]:
    key = content_hash(video_path, cfg.onset_signal, cfg.ocr_engine, cfg.sample_fps, cfg.translation_model)
    cp = cache_path(cache_dir, "stage3", key)
    cached = load_cache(cp)
    if cached:
        logger.info("Stage 3: cache hit")
        return [OverlayEvent(**e) for e in cached["events"]]

    logger.info("Stage 3a: onset detection on %d frames", len(onset_frames))
    onset_times = detect_text_onsets(onset_frames, scene_cuts, cfg.onset_signal)
    logger.info("Detected %d onset candidates", len(onset_times))

    ocr_frames_dir = work_dir / "frames_ocr"
    ocr_frames_dir.mkdir(parents=True, exist_ok=True)
    scale_factor_ocr = video_info["scale_factor_ocr"]

    frame_detections: List[Tuple[float, List[dict]]] = []
    for t in onset_times:
        frame_path = get_ocr_frame(video_path, t, cfg.ocr_width, ocr_frames_dir)
        dets = run_paddleocr(frame_path, lang="korean")

        # Auto-retry at higher resolution if confidence broadly low
        if dets and all(d["confidence"] < cfg.ocr_confidence_threshold for d in dets):
            logger.info("Low OCR confidence at t=%.2f; retrying at full res", t)
            frame_path_full = get_ocr_frame(
                video_path, t, video_info["width"], ocr_frames_dir
            )
            dets = run_paddleocr(frame_path_full, lang="korean")
            scale_used = 1.0
        else:
            scale_used = scale_factor_ocr

        for d in dets:
            d["bbox"] = scale_bbox_to_full(d["bbox"], scale_used)
        frame_detections.append((t, dets))

    logger.info("Stage 3c: temporal grouping")
    raw_events = temporal_group(
        frame_detections,
        min_confidence=cfg.ocr_confidence_threshold,
        min_duration=cfg.min_overlay_duration,
    )
    logger.info("Grouped into %d overlay events", len(raw_events))

    raw_events = translate_overlay_events(raw_events, glossary, cfg)

    events = []
    for i, ev in enumerate(raw_events):
        bbox_full = ev["bbox"]
        font_px = max(16, int(bbox_full["h"] * 0.8))
        events.append(OverlayEvent(
            id=f"ov_{i+1:04d}",
            t_start=ev["t_start"],
            t_end=ev["t_end"],
            source_text=ev["text"],
            target_text=ev.get("target_text", ev["text"]),
            bbox_full=bbox_full,
            anchor="center",
            style={
                "font_px": font_px,
                "fill": "FFFFFF",
                "outline": "000000",
                "confidence": ev["confidence"],
            },
        ))

    save_cache(cp, {"events": [asdict(e) for e in events]})
    return events
