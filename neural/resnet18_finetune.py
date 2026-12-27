"""
CS446 Member 3 Gate 4: ResNet-18 fine-tuning for M-8.

WHAT:
    Pretrained ResNet-18 adapted to 5 KL grades (0-4).

WHY:
    Gate 3 custom CNN learns from zero. ResNet-18 starts with ImageNet
    image knowledge, so fine-tuning usually gives stronger results on
    limited medical data.

FINE-TUNING PLAN:
    Phase 1: freeze backbone, train only new classifier head.
    Phase 2: unfreeze layer4 + classifier with smaller learning rate.
    Why: first learn the new grade head without destroying pretrained
    features, then gently adapt deeper features to knee X-rays.

RUN MODES:
    Practice smoke test on PC CPU, no weight download:
        python neural/resnet18_finetune.py --epochs 6

    Real training on Colab GPU later:
        python neural/resnet18_finetune.py --pretrained \
            --manifest split_manifest.csv --image-root /content/knee_data \
            --epochs 35 \
            --save-predictions evaluation/predictions/resnet18_test.csv \
            --save-checkpoint resnet18_best.pt

IMPORTANT:
    Final training waits for Member 1 frozen split/patient audit.
    Never train/tune on K3 test or K4.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from custom_cnn import (
    NUM_CLASSES,
    ManifestImageDataset,
    PracticeImageDataset,
    class_weights,
    evaluate,
    labels_from_dataset,
    load_manifest,
    save_predictions,
    set_seed,
)


class ResNet18KL(nn.Module):
    """ResNet-18 wrapper: grayscale X-ray -> 3 channels -> 5 grades."""

    def __init__(self, pretrained=False, dropout=0.30):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, NUM_CLASSES),
        )

    def forward(self, x):
        # X-rays are grayscale (1 channel). ResNet expects 3 channels.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)

    def set_trainable(self, phase):
        """Phase 1: head only. Phase 2: layer4 + head."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.fc.parameters():
            parameter.requires_grad = True
        if phase >= 2:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    for X_batch, y_batch, _ in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=".")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet pretrained weights")
    parser.add_argument("--save-predictions", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CS446 Member 3 Gate 4 - ResNet-18 fine-tuning")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Pretrained weights: {args.pretrained}")

    if args.manifest:
        image_size = args.image_size or 224
        splits = load_manifest(args.manifest)
        train_ds = ManifestImageDataset(
            splits["train"], args.image_root, image_size, augment=True)
        val_ds = ManifestImageDataset(
            splits["val"], args.image_root, image_size, augment=False)
        test_ds = ManifestImageDataset(
            splits["test"], args.image_root, image_size, augment=False)
        dataset_name = "k3_test"
        print(f"Loaded manifest: {args.manifest}")
    else:
        image_size = args.image_size or 64
        train_ds = PracticeImageDataset("train", 60, image_size)
        val_ds = PracticeImageDataset("val", 20, image_size)
        test_ds = PracticeImageDataset("test", 20, image_size)
        dataset_name = "practice"
        print("Using synthetic practice images. This is NOT a knee result.")
        if not args.pretrained:
            print("Smoke test uses random ResNet weights, no download.")

    print(f"Image size: {image_size}x{image_size}")
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples:   {len(val_ds)}")
    print(f"Test samples:  {len(test_ds)}")

    train_labels = labels_from_dataset(train_ds)
    print("Train class counts: " +
          str(np.bincount(train_labels, minlength=NUM_CLASSES).tolist()))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = ResNet18KL(pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_labels, device), label_smoothing=0.05)

    best_val_loss, best_state = float("inf"), None
    bad_epochs, patience = 0, 8
    start = time.time()
    optimizer = None
    scheduler = None
    current_phase = 0

    for epoch in range(1, args.epochs + 1):
        phase = 1 if epoch <= args.head_epochs else 2
        if phase != current_phase:
            current_phase = phase
            model.set_trainable(phase)
            trainable = [p for p in model.parameters() if p.requires_grad]
            learning_rate = 1e-3 if phase == 1 else 1e-4
            optimizer = torch.optim.AdamW(
                trainable, lr=learning_rate, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=4)
            count = sum(p.numel() for p in trainable)
            print(f"Phase {phase}: trainable parameters = {count:,}")

        train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["loss"])

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"Epoch {epoch} (phase {phase}): val_loss={val['loss']:.4f}, "
            f"val_acc={val['accuracy']:.4f}, "
            f"val_balanced_acc={val['balanced_accuracy']:.4f}"
        )

        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test = evaluate(model, test_loader, criterion, device)
    parameters = sum(p.numel() for p in model.parameters())

    print("\nGate 4 result")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Test loss: {test['loss']:.4f}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test['balanced_accuracy']:.4f}")
    print("Per-grade recall: " + ", ".join(
        f"KL{g}={test['recalls'][g]:.4f}" for g in range(NUM_CLASSES)))
    print(f"Parameters: {parameters:,}")
    print(f"Training time seconds: {time.time() - start:.2f}")

    if args.save_predictions:
        save_predictions(args.save_predictions, test, dataset_name)

    if args.save_checkpoint:
        checkpoint_path = Path(args.save_checkpoint)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "image_size": image_size,
            "num_classes": NUM_CLASSES,
            "pretrained": args.pretrained,
            "best_val_loss": best_val_loss,
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    print("\nGate 4 success means ResNet-18 head training and layer4")
    print("fine-tuning ran, with honest validation/test reporting.")


if __name__ == "__main__":
    main()