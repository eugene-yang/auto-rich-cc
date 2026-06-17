# auto-rich-cc

Korean→English subtitle generator for video files. Produces a single `.ass` subtitle file covering both spoken dialogue and on-screen overlay text, rendered externally via mpv or VLC.

## Overview

The pipeline has five stages:

| Stage | Name | What it does |
|-------|------|--------------|
| 0 | Ingest | Probe video metadata, demux audio, extract frames at two resolutions |
| 1 | Glossary | NER → Wikidata lookup → LLM fallback; builds a per-show term glossary |
| 2 | Speech Track | WhisperX ASR → pyannote diarization → batched LLM translation |
| 3 | Overlay Track | Edge/MSER onset detection → PaddleOCR → temporal grouping → LLM translation |
| 4 | Merge | Sort and write all events to a BOM-prefixed `.ass` file |

Stages 2 and 3 run concurrently. Each stage is content-hash cached so reruns skip completed work.

## Requirements

- Python 3.10+
- ffmpeg / ffprobe
- GPU recommended for WhisperX and PaddleOCR

### Optional ML dependencies

```
pip install "auto-rich-cc[asr]"    # WhisperX + pyannote
pip install "auto-rich-cc[ocr]"    # PaddleOCR
pip install "auto-rich-cc[ner]"    # GLiNER (for glossary NER)
pip install "auto-rich-cc[scene]"  # PySceneDetect (for scene cuts)
```

### Translation backend

By default the tool calls a local OpenAI-compatible server (vLLM / Ollama / llama.cpp):

```
translation_backend: local
translation_model: qwen2.5-72b
translation_server_url: http://localhost:8000/v1
```

Set `translation_backend: anthropic` to use the Anthropic API (`ANTHROPIC_API_KEY` must be set). The fallback model is `claude-haiku-4-5-20251001`.

## Installation

```bash
pip install -e ".[asr,ocr,ner,scene]"
```

## Usage

```bash
auto-rich-cc <video.mkv> --show-id <show-name>
```

The output `.ass` file is written to `./out/<show-id>/<episode-id>.ass` by default.

**Preview:**
```bash
mpv video.mkv --sub-file=out/show/ep01.ass
```

### Options

```
  VIDEO                   Path to the input video file
  --show-id TEXT          Show identifier (groups glossary across episodes) [required]
  --episode-id TEXT       Episode identifier (default: video filename stem)
  --config PATH           Path to config.yaml
  --dry-run               Print time/resource estimates without processing
  --skip-glossary         Skip glossary build; use existing file if present
  --skip-speech           Skip speech track (dialogue subtitles)
  --skip-overlay          Skip overlay track (on-screen text)
  --output PATH           Override output .ass path
  --log-level [DEBUG|INFO|WARNING|ERROR]
```

### Dry run

```bash
auto-rich-cc episode01.mkv --show-id myshow --dry-run
```

Prints video dimensions, duration, config summary, and per-stage time estimates without processing anything.

## Configuration

Copy and edit `config.yaml`:

```yaml
source_lang: ko
target_lang: en

# Frame processing
sample_fps: 3
onset_width: 640      # cheap resolution for onset detection
ocr_width: 1280       # higher resolution for OCR

# Speech
asr_model: large-v3
use_diarization: true

# Translation
translation_backend: local        # or: anthropic
translation_model: qwen2.5-72b
translation_server_url: http://localhost:8000/v1

# Overlay OCR
ocr_engine: paddleocr
onset_signal: edge_density        # or: mser
ocr_confidence_threshold: 0.6
min_overlay_duration: 0.3

# Glossary
use_wikidata: true

# Paths
glossary_path: ./shows/{show_id}/glossary.json
output_path: ./out/{show_id}/{episode_id}.ass
cache_dir: ./cache
```

## Glossary

On first run the tool extracts named entities from the dialogue (people, places, organisations), looks them up on Wikidata for canonical English names, and writes a `glossary.json` under `./shows/<show-id>/`. Wikidata-resolved terms are locked and injected into every translation prompt. Subsequent episodes reuse and extend the same glossary.

## Output format

The `.ass` file uses:
- `\an2` (bottom-center) for dialogue lines, colour-coded per speaker
- `\pos(x,y)` at the original-resolution bbox centre for overlay text
- BOM-prefixed UTF-8 for maximum player compatibility

## Scope

This tool generates subtitle files only. It does **not** dub audio, inpaint video, or burn subtitles in.

## Running tests

```bash
pip install pytest
pytest tests/
```
