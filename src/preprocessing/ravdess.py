from pathlib import Path
from typing import Optional

from src.config import CLASS_TO_INDEX, EMOTION_ID_TO_NAME


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a"}


def parse_ravdess_filename(path: str | Path) -> Optional[dict]:
    """Parse a RAVDESS filename and keep only calm, happy and angry samples."""
    path = Path(path)
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None

    try:
        modality = int(parts[0])
        vocal_channel = int(parts[1])
        emotion_id = int(parts[2])
        emotional_intensity = int(parts[3])
        statement = int(parts[4])
        repetition = int(parts[5])
        actor = int(parts[6])
    except ValueError:
        return None

    if emotion_id not in EMOTION_ID_TO_NAME:
        return None

    emotion = EMOTION_ID_TO_NAME[emotion_id]
    return {
        "sample_id": path.stem,
        "path": str(path),
        "modality": modality,
        "vocal_channel": vocal_channel,
        "emotion_id": emotion_id,
        "emotion": emotion,
        "label": CLASS_TO_INDEX[emotion],
        "emotional_intensity": emotional_intensity,
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
        "suffix": path.suffix.lower(),
    }


def collect_ravdess_files(raw_dir: str | Path) -> list[dict]:
    raw_dir = Path(raw_dir)
    rows = []
    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_EXTENSIONS | AUDIO_EXTENSIONS:
            continue
        parsed = parse_ravdess_filename(path)
        if parsed is not None:
            rows.append(parsed)
    return rows
