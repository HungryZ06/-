import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import CHECKPOINT_DIR
from src.dataset import RavdessMultimodalDataset
from src.models.fusion_model import FusionEmotionModel
from src.utils.seed import seed_everything
from src.utils.train_utils import get_device, save_checkpoint, train_one_epoch, validate_one_epoch


def load_branch_checkpoint(model: FusionEmotionModel, visual_ckpt: str | None, audio_ckpt: str | None, device) -> None:
    if visual_ckpt:
        checkpoint = torch.load(visual_ckpt, map_location=device)
        model.visual_branch.load_state_dict(checkpoint["model_state"], strict=False)
        print(f"Loaded visual branch from {visual_ckpt}")
    if audio_ckpt:
        checkpoint = torch.load(audio_ckpt, map_location=device)
        model.audio_branch.load_state_dict(checkpoint["model_state"], strict=False)
        print(f"Loaded audio branch from {audio_ckpt}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multimodal fusion emotion recognition model.")
    parser.add_argument("--metadata", type=str, default="data/processed/metadata.csv")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_DIR / "fusion_best.pt"))
    parser.add_argument("--last_checkpoint", type=str, default=str(CHECKPOINT_DIR / "fusion_last.pt"))
    parser.add_argument("--visual_checkpoint", type=str, default="")
    parser.add_argument("--audio_checkpoint", type=str, default="")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "simple_cnn"])
    parser.add_argument("--pretrained_visual", action="store_true")
    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--fusion_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    train_set = RavdessMultimodalDataset(args.metadata, split="train", mode="fusion")
    val_set = RavdessMultimodalDataset(args.metadata, split="val", mode="fusion", train=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = FusionEmotionModel(
        visual_backbone=args.backbone,
        feature_dim=args.feature_dim,
        fusion_dim=args.fusion_dim,
        num_classes=3,
        pretrained_visual=args.pretrained_visual,
    ).to(device)
    load_branch_checkpoint(
        model,
        args.visual_checkpoint or None,
        args.audio_checkpoint or None,
        device,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, "fusion")
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device, "fusion")
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        save_checkpoint(args.last_checkpoint, model, optimizer, epoch, val_acc, vars(args))
        print(f"Saved latest fusion checkpoint to {args.last_checkpoint}")
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(args.checkpoint, model, optimizer, epoch, best_acc, vars(args))
            print(f"Saved best fusion checkpoint to {args.checkpoint}")


if __name__ == "__main__":
    main()
