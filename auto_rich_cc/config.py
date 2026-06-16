from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class Config:
    source_lang: str = "ko"
    target_lang: str = "en"
    sample_fps: int = 3
    onset_width: int = 640
    ocr_width: int = 1280
    asr_model: str = "large-v3"
    use_diarization: bool = True
    translation_backend: str = "local"
    translation_model: str = "qwen2.5-72b"
    translation_server: str = "vllm"
    translation_server_url: str = "http://localhost:8000/v1"
    ocr_engine: str = "paddleocr"
    onset_signal: str = "edge_density"
    glossary_path: str = "./shows/{show_id}/glossary.json"
    use_wikidata: bool = True
    wikidata_user_agent: str = "auto-rich-cc/1.0 (contact@example.com)"
    output_path: str = "./out/{show_id}/{episode_id}.ass"
    cache_dir: str = "./cache"
    ocr_confidence_threshold: float = 0.6
    min_overlay_duration: float = 0.3

    def resolve_glossary_path(self, show_id: str) -> Path:
        return Path(self.glossary_path.format(show_id=show_id))

    def resolve_output_path(self, show_id: str, episode_id: str) -> Path:
        return Path(self.output_path.format(show_id=show_id, episode_id=episode_id))


def load_config(path: Optional[str] = None) -> Config:
    data: dict = {}
    if path and os.path.exists(path):
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    elif os.path.exists("config.yaml"):
        with open("config.yaml") as f:
            data = yaml.safe_load(f) or {}
    valid_keys = Config.__dataclass_fields__
    return Config(**{k: v for k, v in data.items() if k in valid_keys})
