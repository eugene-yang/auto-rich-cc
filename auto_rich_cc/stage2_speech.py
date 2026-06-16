from __future__ import annotations
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional

from .config import Config
from .glossary.schema import Glossary
from .glossary.enforcer import enforce_glossary
from .translation.backend import get_backend
from .utils import get_logger, content_hash, cache_path, load_cache, save_cache

logger = get_logger(__name__)

MAX_CUE_DURATION = 7.0
MIN_CUE_DURATION = 0.8


@dataclass
class SpeechSegment:
    id: str
    start: float
    end: float
    speaker: Optional[str]
    source_text: str
    target_text: str = ""
    words: List[dict] = field(default_factory=list)


def run_asr(audio_path: str, model_name: str, source_lang: str) -> dict:
    """Run WhisperX ASR with word-level timestamps."""
    import whisperx
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    logger.info("Loading WhisperX model %s on %s", model_name, device)
    model = whisperx.load_model(model_name, device, compute_type=compute_type, language=source_lang)

    logger.info("Transcribing %s ...", audio_path)
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=16, language=source_lang)

    logger.info("Running forced alignment ...")
    align_model, metadata = whisperx.load_align_model(language_code=source_lang, device=device)
    result = whisperx.align(result["segments"], align_model, metadata, audio, device)

    return result


def run_diarization(audio_path: str) -> dict:
    """Run pyannote.audio diarization. Returns speaker turn list."""
    try:
        from pyannote.audio import Pipeline
        import torch

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=True,
        )
        if torch.cuda.is_available():
            pipeline = pipeline.to(torch.device("cuda"))
        diarization = pipeline(audio_path)
        turns = [
            {"start": turn.start, "end": turn.end, "speaker": speaker}
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]
        return {"turns": turns}
    except Exception as e:
        logger.warning("Diarization failed (%s); proceeding without speaker labels", e)
        return {"turns": []}


def assign_speakers(segments: list, turns: list) -> list:
    """Assign speaker label to each segment by overlap with diarization turns."""
    for seg in segments:
        best_speaker = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg["end"], turn["end"]) - max(seg["start"], turn["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]
        seg["speaker"] = best_speaker
    return segments


def split_to_cues(segments: list) -> List[SpeechSegment]:
    """Split ASR segments into subtitle cues respecting timing constraints."""
    cues = []
    cue_idx = 0

    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        start = seg["start"]
        end = seg["end"]
        speaker = seg.get("speaker")
        duration = end - start
        words = seg.get("words", [])

        if duration > MAX_CUE_DURATION and len(words) > 2:
            mid = len(words) // 2
            halves = [words[:mid], words[mid:]]
            for hw in halves:
                if not hw:
                    continue
                cue_idx += 1
                cues.append(SpeechSegment(
                    id=f"seg_{cue_idx:05d}",
                    start=max(hw[0].get("start", start), 0),
                    end=max(hw[-1].get("end", end), hw[0].get("start", start) + MIN_CUE_DURATION),
                    speaker=speaker,
                    source_text=" ".join(w.get("word", "") for w in hw),
                    words=hw,
                ))
        else:
            cue_idx += 1
            cues.append(SpeechSegment(
                id=f"seg_{cue_idx:05d}",
                start=start,
                end=max(end, start + MIN_CUE_DURATION),
                speaker=speaker,
                source_text=text,
                words=words,
            ))

    return cues


def translate_segments(
    cues: List[SpeechSegment],
    glossary: Glossary,
    cfg: Config,
    batch_size: int = 20,
) -> List[SpeechSegment]:
    backend = get_backend(cfg)
    glossary_block = glossary.to_prompt_block()

    for i in range(0, len(cues), batch_size):
        batch = cues[i : i + batch_size]
        texts = [c.source_text for c in batch]
        context = "\n".join(c.target_text for c in cues[max(0, i - 5) : i] if c.target_text)

        translations = backend.translate(
            texts,
            source_lang=cfg.source_lang,
            target_lang=cfg.target_lang,
            glossary_block=glossary_block,
            context=context,
            temperature=0.2,
        )
        for cue, trans in zip(batch, translations):
            cue.target_text = enforce_glossary(trans, glossary)
        logger.info("Translated segments %d–%d", i + 1, min(i + batch_size, len(cues)))

    return cues


def run_stage2(
    audio_path: str,
    glossary: Glossary,
    cfg: Config,
    work_dir: Path,
    cache_dir: str,
) -> List[SpeechSegment]:
    key = content_hash(audio_path, cfg.asr_model, cfg.source_lang, cfg.translation_model)
    cp = cache_path(cache_dir, "stage2", key)
    cached = load_cache(cp)
    if cached:
        logger.info("Stage 2: cache hit")
        return [SpeechSegment(**s) for s in cached["segments"]]

    asr_result = run_asr(audio_path, cfg.asr_model, cfg.source_lang)
    raw_segments = asr_result.get("segments", [])

    if cfg.use_diarization:
        diar = run_diarization(audio_path)
        raw_segments = assign_speakers(raw_segments, diar["turns"])

    cues = split_to_cues(raw_segments)
    logger.info("Split into %d subtitle cues", len(cues))

    cues = translate_segments(cues, glossary, cfg)

    save_cache(cp, {"segments": [asdict(c) for c in cues]})
    return cues
