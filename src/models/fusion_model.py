import torch
from torch import nn

from src.models.audio_model import AudioCNN
from src.models.visual_model import build_visual_model


class FusionEmotionModel(nn.Module):
    def __init__(
        self,
        visual_backbone: str = "resnet18",
        feature_dim: int = 256,
        fusion_dim: int = 256,
        num_classes: int = 3,
        pretrained_visual: bool = False,
    ):
        super().__init__()
        self.visual_branch = build_visual_model(
            backbone=visual_backbone,
            feature_dim=feature_dim,
            num_classes=num_classes,
            pretrained=pretrained_visual,
        )
        self.audio_branch = AudioCNN(feature_dim=feature_dim, num_classes=num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, image: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        visual_features = self.visual_branch.extract_features(image)
        audio_features = self.audio_branch.extract_features(audio)
        fused = torch.cat([visual_features, audio_features], dim=1)
        return self.classifier(fused)
