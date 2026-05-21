import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import IMAGE_SIZE
from src.preprocessing.audio_features import save_log_mel
from src.preprocessing.face_crop import crop_face_from_image
from src.preprocessing.ravdess import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, collect_ravdess_files
from src.preprocessing.video_frames import extract_video_frames


def pair_modalities(rows: list[dict]) -> list[dict]:
    """Pair video and audio samples by RAVDESS utterance identity."""
    by_key: dict[tuple, dict] = {}
    for row in rows:
        key = (
            row["vocal_channel"],
            row["emotion_id"],
            row["emotional_intensity"],
            row["statement"],
            row["repetition"],
            row["actor"],
        )
        slot = by_key.setdefault(key, {"meta": row, "video": None, "audio": None})
        suffix = row["suffix"]
        if suffix in VIDEO_EXTENSIONS:
            slot["video"] = row["path"]
        elif suffix in AUDIO_EXTENSIONS:
            slot["audio"] = row["path"]

    paired = []
    for key, value in by_key.items():
        if value["video"] is None or value["audio"] is None:
            continue
        meta = value["meta"]
        paired.append(
            {
                "sample_id": (
                    f"{meta['vocal_channel']:02d}-{meta['emotion_id']:02d}-{meta['emotional_intensity']:02d}-"
                    f"{meta['statement']:02d}-{meta['repetition']:02d}-{meta['actor']:02d}"
                ),
                "actor": meta["actor"],
                "emotion": meta["emotion"],
                "label": meta["label"],
                "video_path": value["video"],
                "audio_path": value["audio"],
            }
        )
    return paired


def add_splits(df: pd.DataFrame, test_size: float, val_size: float, seed: int) -> pd.DataFrame:
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    relative_val_size = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val["label"],
    )

    df = df.copy()
    df["split"] = ""
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    return df


def preprocess(args: argparse.Namespace) -> Path:
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    frames_dir = output_dir / "frames"
    faces_dir = output_dir / "faces"
    mels_dir = output_dir / "mels"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_ravdess_files(raw_dir)
    paired = pair_modalities(rows)
    if not paired:
        raise RuntimeError(
            "No paired video/audio samples found. Please check --raw_dir and RAVDESS file layout."
        )

    records = []
    for item in tqdm(paired, desc="Preprocessing RAVDESS"):
        sample_id = item["sample_id"]
        try:
            frame_paths = extract_video_frames(
                item["video_path"],
                frames_dir / sample_id,
                frames_per_video=args.frames_per_video,
            )
            face_paths = []
            for idx, frame_path in enumerate(frame_paths):
                face_path = faces_dir / sample_id / f"face_{idx:02d}.jpg"
                crop_face_from_image(frame_path, face_path, image_size=IMAGE_SIZE)
                face_paths.append(face_path)

            mel_path = save_log_mel(item["audio_path"], mels_dir / f"{sample_id}.npy")
        except Exception as exc:
            print(f"[WARN] Skip {sample_id}: {exc}")
            continue

        records.append(
            {
                "sample_id": sample_id,
                "actor": item["actor"],
                "emotion": item["emotion"],
                "label": item["label"],
                "video_path": item["video_path"],
                "audio_path": item["audio_path"],
                "face_paths": "|".join(str(path) for path in face_paths),
                "mel_path": str(mel_path),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("Preprocessing finished with zero usable samples.")

    df = add_splits(df, test_size=args.test_size, val_size=args.val_size, seed=args.seed)
    metadata_path = output_dir / "metadata.csv"
    df.to_csv(metadata_path, index=False)
    print(f"Saved metadata to {metadata_path}")
    print(df.groupby(["split", "emotion"]).size())
    return metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess RAVDESS for multimodal emotion recognition.")
    parser.add_argument("--raw_dir", type=str, default="data/RAVDESS")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--frames_per_video", type=int, default=8)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    preprocess(parse_args())
