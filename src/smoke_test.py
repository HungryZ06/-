import torch

from src.config import MAX_MEL_FRAMES, N_MELS
from src.models.audio_model import AudioCNN
from src.models.fusion_model import FusionEmotionModel
from src.models.visual_model import build_visual_model


def main() -> None:
    image = torch.randn(2, 3, 224, 224)
    audio = torch.randn(2, 1, N_MELS, MAX_MEL_FRAMES)

    visual_model = build_visual_model(backbone="simple_cnn", pretrained=False)
    audio_model = AudioCNN()
    fusion_model = FusionEmotionModel(visual_backbone="simple_cnn", pretrained_visual=False)

    visual_logits = visual_model(image)
    audio_logits = audio_model(audio)
    fusion_logits = fusion_model(image, audio)

    assert visual_logits.shape == (2, 3), visual_logits.shape
    assert audio_logits.shape == (2, 3), audio_logits.shape
    assert fusion_logits.shape == (2, 3), fusion_logits.shape
    print("Smoke test passed.")
    print(f"visual logits shape: {tuple(visual_logits.shape)}")
    print(f"audio logits shape : {tuple(audio_logits.shape)}")
    print(f"fusion logits shape: {tuple(fusion_logits.shape)}")


if __name__ == "__main__":
    main()
