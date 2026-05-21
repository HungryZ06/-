import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import OUTPUT_DIR
from src.dataset import RavdessMultimodalDataset
from src.models.audio_model import AudioCNN
from src.models.fusion_model import FusionEmotionModel
from src.models.visual_model import build_visual_model
from src.utils.metrics import compute_metrics, print_metrics, save_confusion_matrix
from src.utils.train_utils import batch_forward, get_device, load_model_state, move_batch_to_device


def build_model(model_type: str, checkpoint_args: dict | None):
    checkpoint_args = checkpoint_args or {}
    feature_dim = int(checkpoint_args.get("feature_dim", 256))
    backbone = checkpoint_args.get("backbone", "resnet18")
    fusion_dim = int(checkpoint_args.get("fusion_dim", 256))

    if model_type == "visual":
        return build_visual_model(backbone=backbone, feature_dim=feature_dim, num_classes=3, pretrained=False)
    if model_type == "audio":
        return AudioCNN(feature_dim=feature_dim, num_classes=3)
    if model_type == "fusion":
        return FusionEmotionModel(
            visual_backbone=backbone,
            feature_dim=feature_dim,
            fusion_dim=fusion_dim,
            num_classes=3,
            pretrained_visual=False,
        )
    raise ValueError("model_type must be one of: visual, audio, fusion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate emotion recognition model.")
    parser.add_argument("--metadata", type=str, default="data/processed/metadata.csv")
    parser.add_argument("--model_type", type=str, default="fusion", choices=["visual", "audio", "fusion"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR))
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    raw_checkpoint = torch.load(args.checkpoint, map_location=device)
    model = build_model(args.model_type, raw_checkpoint.get("args", {})).to(device)
    load_model_state(model, args.checkpoint, device)
    model.eval()

    dataset = RavdessMultimodalDataset(args.metadata, split=args.split, mode=args.model_type, train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    y_true = []
    y_pred = []
    for batch in tqdm(loader, desc=f"Evaluate {args.split}"):
        batch = move_batch_to_device(batch, device)
        logits = batch_forward(model, batch, args.model_type)
        preds = logits.argmax(dim=1)
        y_true.extend(batch["label"].cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    metrics = compute_metrics(y_true, y_pred)
    print_metrics(metrics)
    cm_path = f"{args.output_dir}/confusion_matrix_{args.model_type}_{args.split}.png"
    save_confusion_matrix(metrics["confusion_matrix"], cm_path)
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
