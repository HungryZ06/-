import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import (
    AUDIO_DURATION,
    CLASS_NAMES,
    EMOTION_NAME_TO_CN,
    IMAGE_SIZE,
    SAMPLE_RATE,
)
from src.dataset import get_image_transform
from src.models.audio_model import AudioCNN
from src.models.fusion_model import FusionEmotionModel
from src.models.visual_model import build_visual_model
from src.preprocessing.audio_features import waveform_to_log_mel
from src.utils.train_utils import get_device, load_model_state


class RollingAudioBuffer:
    def __init__(self, sample_rate: int = SAMPLE_RATE, duration: float = AUDIO_DURATION):
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ImportError("Fusion realtime mode requires sounddevice. Run: pip install sounddevice") from exc

        self.sd = sd
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * duration)
        self.buffer = np.zeros(self.max_samples, dtype=np.float32)
        self.lock = threading.Lock()
        self.stream = None

    def _callback(self, indata, frames, time_info, status):
        del frames, time_info
        if status:
            print(status)
        chunk = indata[:, 0].astype(np.float32)
        if len(chunk) >= self.max_samples:
            chunk = chunk[-self.max_samples :]
        with self.lock:
            keep = self.max_samples - len(chunk)
            self.buffer[:keep] = self.buffer[-keep:]
            self.buffer[keep:] = chunk

    def start(self):
        self.stream = self.sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

    def get_audio(self) -> np.ndarray:
        with self.lock:
            return self.buffer.copy()


def crop_face_from_frame(frame: np.ndarray) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(cascade_path))
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    h, w = frame.shape[:2]
    face_box = None
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda rect: rect[2] * rect[3])
        face_box = (x, y, fw, fh)
        pad = int(0.25 * max(fw, fh))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + fw + pad)
        y2 = min(h, y + fh + pad)
        crop = frame[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = frame[y1 : y1 + side, x1 : x1 + side]

    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop), face_box


def build_model(model_type: str, checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {})
    feature_dim = int(args.get("feature_dim", 256))
    backbone = args.get("backbone", "resnet18")

    if model_type == "visual":
        model = build_visual_model(
            backbone=backbone,
            feature_dim=feature_dim,
            num_classes=3,
            pretrained=False,
        )
    elif model_type == "audio":
        model = AudioCNN(feature_dim=feature_dim, num_classes=3)
    elif model_type == "fusion":
        model = FusionEmotionModel(
            visual_backbone=backbone,
            feature_dim=feature_dim,
            fusion_dim=int(args.get("fusion_dim", 256)),
            num_classes=3,
            pretrained_visual=False,
        )
    else:
        raise ValueError("model_type must be one of: visual, audio, fusion")

    model = model.to(device)
    load_model_state(model, checkpoint_path, device)
    model.eval()
    return model


def draw_result(frame: np.ndarray, face_box, emotion: str, probs: np.ndarray | None) -> np.ndarray:
    if face_box is not None:
        x, y, w, h = face_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 200, 80), 2)

    label = emotion
    if emotion in EMOTION_NAME_TO_CN:
        label = f"{emotion} / {EMOTION_NAME_TO_CN[emotion]}"
    cv2.putText(frame, label, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 200, 80), 2)

    if probs is not None:
        y = 70
        for name, prob in zip(CLASS_NAMES, probs):
            text = f"{name}: {prob:.2f}"
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
            y += 26
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime emotion recognition with webcam and optional microphone.")
    parser.add_argument("--model_type", type=str, default="visual", choices=["visual", "fusion"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.5, help="Prediction interval in seconds.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device()
    model = build_model(args.model_type, args.checkpoint, device)
    transform = get_image_transform(train=False)

    audio_buffer = None
    if args.model_type == "fusion":
        audio_buffer = RollingAudioBuffer()
        audio_buffer.start()
        print("Microphone audio buffer started.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        if audio_buffer is not None:
            audio_buffer.stop()
        raise RuntimeError(f"Cannot open camera index: {args.camera}")

    last_predict_time = 0.0
    last_emotion = "waiting"
    last_probs = None

    print("Press q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            face_image, face_box = crop_face_from_frame(frame)
            now = time.time()
            if now - last_predict_time >= args.interval:
                image_tensor = transform(face_image).unsqueeze(0).to(device)
                if args.model_type == "visual":
                    logits = model(image_tensor)
                else:
                    waveform = audio_buffer.get_audio()
                    mel = waveform_to_log_mel(waveform).astype(np.float32)
                    audio_tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(image_tensor, audio_tensor)

                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                pred_idx = int(probs.argmax())
                last_emotion = CLASS_NAMES[pred_idx]
                last_probs = probs
                last_predict_time = now

            frame = draw_result(frame, face_box, last_emotion, last_probs)
            cv2.imshow("Realtime Emotion Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if audio_buffer is not None:
            audio_buffer.stop()


if __name__ == "__main__":
    main()
