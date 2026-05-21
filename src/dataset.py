import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import IMAGE_SIZE


def get_image_transform(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class RavdessMultimodalDataset(Dataset):
    def __init__(
        self,
        metadata_path: str | Path,
        split: str,
        mode: str = "fusion",
        train: bool | None = None,
    ):
        self.metadata_path = Path(metadata_path)
        self.df = pd.read_csv(self.metadata_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise RuntimeError(f"No samples found for split={split} in {metadata_path}")
        if mode not in {"visual", "audio", "fusion"}:
            raise ValueError("mode must be one of: visual, audio, fusion")
        self.mode = mode
        self.train = split == "train" if train is None else train
        self.image_transform = get_image_transform(self.train)

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, face_paths: str) -> torch.Tensor:
        paths = [Path(p) for p in face_paths.split("|") if p]
        if not paths:
            raise RuntimeError("Empty face_paths field in metadata.")
        image_path = random.choice(paths) if self.train else paths[len(paths) // 2]
        image = Image.open(image_path).convert("RGB")
        return self.image_transform(image)

    def _load_audio(self, mel_path: str) -> torch.Tensor:
        mel = np.load(mel_path).astype(np.float32)
        return torch.from_numpy(mel).unsqueeze(0)

    def __getitem__(self, index: int) -> dict:
        row = self.df.iloc[index]
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        item = {
            "label": label,
            "sample_id": row["sample_id"],
            "emotion": row["emotion"],
        }
        if self.mode in {"visual", "fusion"}:
            item["image"] = self._load_image(row["face_paths"])
        if self.mode in {"audio", "fusion"}:
            item["audio"] = self._load_audio(row["mel_path"])
        return item
