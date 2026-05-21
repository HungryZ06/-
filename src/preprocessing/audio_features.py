from pathlib import Path

import librosa
import numpy as np

from src.config import AUDIO_DURATION, MAX_MEL_FRAMES, N_MELS, SAMPLE_RATE


def load_audio_fixed(
    audio_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    duration: float = AUDIO_DURATION,
) -> np.ndarray:
    waveform, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    target_len = int(sample_rate * duration)
    if len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)))
    else:
        waveform = waveform[:target_len]
    return waveform.astype(np.float32)


def extract_log_mel(
    audio_path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    duration: float = AUDIO_DURATION,
    max_frames: int = MAX_MEL_FRAMES,
) -> np.ndarray:
    waveform = load_audio_fixed(audio_path, sample_rate=sample_rate, duration=duration)
    return waveform_to_log_mel(
        waveform,
        sample_rate=sample_rate,
        n_mels=n_mels,
        max_frames=max_frames,
    )


def waveform_to_log_mel(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    max_frames: int = MAX_MEL_FRAMES,
) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=1024,
        hop_length=160,
        win_length=400,
        n_mels=n_mels,
        fmin=20,
        fmax=sample_rate // 2,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    if log_mel.shape[1] < max_frames:
        pad = max_frames - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode="constant", constant_values=log_mel.min())
    else:
        log_mel = log_mel[:, :max_frames]

    mean = log_mel.mean()
    std = log_mel.std() + 1e-6
    return (log_mel - mean) / std


def save_log_mel(audio_path: str | Path, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature = extract_log_mel(audio_path)
    np.save(output_path, feature)
    return output_path
