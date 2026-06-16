from __future__ import annotations
from pathlib import Path
from typing import List

from .stage2_speech import SpeechSegment
from .stage3_overlay import OverlayEvent
from .utils import get_logger, seconds_to_ass

logger = get_logger(__name__)

_ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
Collisions: Normal
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Dialogue,Arial,42,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,10,10,20,1
Style: Overlay,Arial,40,&H00FFFFFF,&H000000FF,&H00000000,&H60000000,-1,0,0,0,100,100,0,0,3,2,0,5,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

_SPEAKER_COLORS = [
    "&H00FFFFFF",
    "&H0000FFFF",
    "&H00FF80FF",
    "&H0080FF80",
    "&H00FFB060",
]


def _speaker_color(speaker: str, color_map: dict) -> str:
    if speaker not in color_map:
        color_map[speaker] = _SPEAKER_COLORS[len(color_map) % len(_SPEAKER_COLORS)]
    return color_map[speaker]


def _hex_to_ass(hex_str: str) -> str:
    """Convert 'RRGGBB' hex to ASS '&H00BBGGRR&'."""
    if len(hex_str) == 6:
        r, g, b = hex_str[:2], hex_str[2:4], hex_str[4:]
        return f"&H00{b}{g}{r}&"
    return "&H00FFFFFF&"


def _format_dialogue(seg: SpeechSegment, color_map: dict) -> str:
    start = seconds_to_ass(seg.start)
    end = seconds_to_ass(seg.end)
    text = seg.target_text.replace("\n", "\\N")
    tags = "{\\an2"
    if seg.speaker:
        tags += f"\\1c{_speaker_color(seg.speaker, color_map)}"
    tags += "}"
    return f"Dialogue: 0,{start},{end},Dialogue,,0,0,0,,{tags}{text}"


def _format_overlay(ev: OverlayEvent, play_res_x: int, play_res_y: int) -> str:
    start = seconds_to_ass(ev.t_start)
    end = seconds_to_ass(ev.t_end)
    text = ev.target_text.replace("\n", "\\N")

    bbox = ev.bbox_full or {"x": play_res_x // 2, "y": play_res_y // 2, "w": 200, "h": 50}
    anchor = ev.anchor or "center"

    if anchor == "top-left":
        x, y, an = bbox["x"], bbox["y"], 7
    else:  # center
        x = bbox["x"] + bbox["w"] // 2
        y = bbox["y"] + bbox["h"] // 2
        an = 5

    style = ev.style or {}
    font_px = style.get("font_px", 40)
    fill = _hex_to_ass(style.get("fill", "FFFFFF"))
    outline = _hex_to_ass(style.get("outline", "000000"))

    tags = f"{{\\an{an}\\pos({x},{y})\\fs{font_px}\\1c{fill}\\3c{outline}\\bord2\\shad1}}"
    return f"Dialogue: 1,{start},{end},Overlay,,0,0,0,,{tags}{text}"


def merge_and_write(
    speech_segments: List[SpeechSegment],
    overlay_events: List[OverlayEvent],
    output_path: Path,
    play_res_x: int,
    play_res_y: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    color_map: dict = {}

    all_events: List[tuple] = []
    for seg in speech_segments:
        if seg.target_text.strip():
            all_events.append((seg.start, _format_dialogue(seg, color_map)))
    for ev in overlay_events:
        if ev.target_text.strip():
            all_events.append((ev.t_start, _format_overlay(ev, play_res_x, play_res_y)))

    all_events.sort(key=lambda x: x[0])

    header = _ASS_HEADER.format(play_res_x=play_res_x, play_res_y=play_res_y)
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(header)
        for _, line in all_events:
            f.write(line + "\n")

    n_dialogue = sum(1 for seg in speech_segments if seg.target_text.strip())
    n_overlay = sum(1 for ev in overlay_events if ev.target_text.strip())
    logger.info("Wrote %s (%d dialogue + %d overlay events)", output_path, n_dialogue, n_overlay)


def run_stage4(
    speech_segments: List[SpeechSegment],
    overlay_events: List[OverlayEvent],
    output_path: Path,
    play_res_x: int,
    play_res_y: int,
) -> Path:
    merge_and_write(speech_segments, overlay_events, output_path, play_res_x, play_res_y)
    return output_path
