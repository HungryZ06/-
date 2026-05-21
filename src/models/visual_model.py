import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SimpleVisualCNN(nn.Module):
    def __init__(self, feature_dim: int = 256, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.embedding(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)


class VisualResNet18(nn.Module):
    def __init__(
        self,
        feature_dim: int = 256,
        num_classes: int = 3,
        pretrained: bool = False,
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding = nn.Sequential(
            nn.Linear(in_features, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.embedding(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)


def build_visual_model(
    backbone: str = "resnet18",
    feature_dim: int = 256,
    num_classes: int = 3,
    pretrained: bool = False,
) -> nn.Module:
    if backbone == "resnet18":
        return VisualResNet18(feature_dim=feature_dim, num_classes=num_classes, pretrained=pretrained)
    if backbone == "simple_cnn":
        return SimpleVisualCNN(feature_dim=feature_dim, num_classes=num_classes)
    raise ValueError("backbone must be 'resnet18' or 'simple_cnn'")
