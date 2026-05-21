from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

EMOTION_ID_TO_NAME = {
    1: "calm",
    3: "happy",
    5: "angry",
}

EMOTION_NAME_TO_CN = {
    "calm": "平静",
    "happy": "开心",
    "angry": "生气",
}

CLASS_NAMES = ["calm", "happy", "angry"]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for name, idx in CLASS_TO_INDEX.items()}

IMAGE_SIZE = 224
SAMPLE_RATE = 16000
N_MELS = 64
AUDIO_DURATION = 3.0
MAX_MEL_FRAMES = 300
