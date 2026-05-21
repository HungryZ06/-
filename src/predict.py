import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import CLASS_NAMES, EMOTION_NAME_TO_CN, IMAGE_SIZE
from src.dataset import get_image_transform
from src.models.fusion_model import FusionEmotionModel
from src.preprocessing.audio_features import extract_log_mel
from src.utils.train_utils import get_device, load_model_state


def crop_face_array(image_path: str | Path) -> Image.Image:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(cascade_path))
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    h, w = image.shape[:2]
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda rect: rect[2] * rect[3])
        pad = int(0.25 * max(fw, fh))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + fw + pad)
        y2 = min(h, y + fh + pad)
        crop = image[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = image[y1 : y1 + side, x1 : x1 + side]

    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop)


def build_model_from_checkpoint(checkpoint_path: str | Path, device: torch.device) -> FusionEmotionModel:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    model = FusionEmotionModel(
        visual_backbone=args.get("backbone", "resnet18"),
        feature_dim=int(args.get("feature_dim", 256)),
        fusion_dim=int(args.get("fusion_dim", 256)),
        num_classes=3,
        pretrained_visual=False,
    ).to(device)
    load_model_state(model, checkpoint_path, device)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict emotion from one face image and one speech audio.")
    parser.add_argument("--image", type=str, required=True, help="Path to face image.")
    parser.add_argument("--audio", type=str, required=True, help="Path to speech audio.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/fusion_best.pt")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device()
    model = build_model_from_checkpoint(args.checkpoint, device)

    image = crop_face_array(args.image)
    image_tensor = get_image_transform(train=False)(image).unsqueeze(0).to(device)

    mel = extract_log_mel(args.audio).astype(np.float32)
    audio_tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)

    logits = model(image_tensor, audio_tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = CLASS_NAMES[pred_idx]

    print(f"Predicted emotion: {pred_name} ({EMOTION_NAME_TO_CN[pred_name]})")
    print("Probabilities:")
    for name, prob in zip(CLASS_NAMES, probs):
        print(f"  {name:<5} ({EMOTION_NAME_TO_CN[name]}): {prob:.4f}")


if __name__ == "__main__":
    main()
