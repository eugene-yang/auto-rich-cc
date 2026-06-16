from __future__ import annotations
from pathlib import Path
from typing import Optional
import concurrent.futures

import click

from .config import load_config, Config
from .utils import get_logger, ensure_dir

logger = get_logger("auto-rich-cc")


@click.command()
@click.argument("video", type=click.Path(exists=True))
@click.option("--show-id", required=True, help="Show identifier (for glossary grouping)")
@click.option("--episode-id", default=None, help="Episode identifier (default: video filename stem)")
@click.option("--config", "config_path", default=None, help="Path to config.yaml")
@click.option("--dry-run", is_flag=True, default=False, help="Report estimates without processing")
@click.option("--skip-glossary", is_flag=True, default=False, help="Skip glossary bootstrap (use existing)")
@click.option("--skip-speech", is_flag=True, default=False, help="Skip speech track")
@click.option("--skip-overlay", is_flag=True, default=False, help="Skip overlay-text track")
@click.option("--output", default=None, help="Override output .ass path")
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
)
def main(
    video: str,
    show_id: str,
    episode_id: Optional[str],
    config_path: Optional[str],
    dry_run: bool,
    skip_glossary: bool,
    skip_speech: bool,
    skip_overlay: bool,
    output: Optional[str],
    log_level: str,
) -> None:
    """
    auto-rich-cc: Korean→English video subtitle generator.

    Produces an ASS subtitle file from an input video.
    Render externally: mpv <video> --sub-file=<output.ass>
    """
    import logging
    logging.getLogger().setLevel(getattr(logging, log_level))

    cfg = load_config(config_path)
    if episode_id is None:
        episode_id = Path(video).stem

    work_dir = ensure_dir(Path(cfg.cache_dir) / show_id / episode_id)
    output_path = Path(output) if output else cfg.resolve_output_path(show_id, episode_id)
    ensure_dir(output_path.parent)

    if dry_run:
        _dry_run_report(video, show_id, episode_id, cfg)
        return

    # Stage 0: Ingest
    logger.info("=== Stage 0: Ingest ===")
    from .stage0_ingest import run_stage0
    stage0 = run_stage0(video, cfg, work_dir, cfg.cache_dir)
    video_info = stage0["video_info"]

    # Stage 1: Glossary
    from .glossary.schema import load_glossary, init_glossary
    glossary_path = cfg.resolve_glossary_path(show_id)

    if not skip_glossary:
        logger.info("=== Stage 1: Glossary bootstrap ===")
        bootstrap_texts: list = []
        try:
            from .stage2_speech import run_asr
            asr_result = run_asr(stage0["audio_wav"], cfg.asr_model, cfg.source_lang)
            bootstrap_texts = [s["text"] for s in asr_result.get("segments", [])]
        except Exception as e:
            logger.warning("First-pass ASR for glossary bootstrap failed: %s", e)
        from .stage1_glossary import run_stage1
        glossary = run_stage1(bootstrap_texts, show_id, cfg, cfg.cache_dir)
    else:
        glossary = load_glossary(glossary_path) if glossary_path.exists() else init_glossary(show_id, glossary_path)

    # Stages 2 & 3 in parallel
    speech_segments = []
    overlay_events = []

    def do_speech():
        if skip_speech:
            return []
        logger.info("=== Stage 2: Speech Track ===")
        from .stage2_speech import run_stage2
        return run_stage2(stage0["audio_wav"], glossary, cfg, work_dir, cfg.cache_dir)

    def do_overlay():
        if skip_overlay:
            return []
        logger.info("=== Stage 3: Overlay Track ===")
        onset_dir = Path(stage0["onset_frames_dir"])
        frame_files = sorted(onset_dir.glob("frame_*.jpg"))
        interval = 1.0 / cfg.sample_fps
        onset_frames = [(i * interval, fp) for i, fp in enumerate(frame_files)]
        from .stage3_overlay import run_stage3
        return run_stage3(
            video, onset_frames, stage0["scene_cuts"],
            video_info, glossary, cfg, work_dir, cfg.cache_dir,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        fs = executor.submit(do_speech)
        fo = executor.submit(do_overlay)
        speech_segments = fs.result()
        overlay_events = fo.result()

    # Stage 4: Merge
    logger.info("=== Stage 4: Merge → ASS ===")
    from .stage4_merge import run_stage4
    run_stage4(
        speech_segments, overlay_events, output_path,
        play_res_x=video_info["width"],
        play_res_y=video_info["height"],
    )

    logger.info("Done. Output: %s", output_path)
    click.echo(f"Output: {output_path}")
    click.echo(f"Preview: mpv {video!r} --sub-file={str(output_path)!r}")


def _dry_run_report(video: str, show_id: str, episode_id: str, cfg: Config) -> None:
    import subprocess, json

    try:
        cmd = [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", video,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(out.stdout)
        vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
        duration = float(info["format"]["duration"])
        width, height = int(vstream["width"]), int(vstream["height"])
    except Exception:
        duration, width, height = 0.0, 0, 0

    dur_min = duration / 60
    click.echo(f"=== DRY RUN: {video} ===")
    click.echo(f"  Show:      {show_id} / {episode_id}")
    click.echo(f"  Video:     {width}x{height}, {dur_min:.1f} min")
    click.echo(
        f"  Config:    {cfg.source_lang}→{cfg.target_lang}, "
        f"ASR={cfg.asr_model}, LLM={cfg.translation_model} ({cfg.translation_backend})"
    )
    click.echo(f"  Estimated: {dur_min*0.6:.0f}–{dur_min*1.0:.0f} min wall-clock")
    click.echo(f"  Output:    {cfg.resolve_output_path(show_id, episode_id)}")
    click.echo(f"  Glossary:  {cfg.resolve_glossary_path(show_id)}")
    click.echo("\nStage estimates:")
    click.echo("  Stage 0 (ingest + downscale):       3–6 min")
    click.echo("  Stage 1 (glossary + Wikidata):      1–3 min")
    click.echo("  Stage 2 (ASR + diarize + transl):  16–48 min")
    click.echo("  Stage 3 (OCR + overlay transl):     6–23 min")
    click.echo("  Stage 4 (merge → .ass):             <1 min")
    click.echo("\nRun without --dry-run to process.")


if __name__ == "__main__":
    main()
